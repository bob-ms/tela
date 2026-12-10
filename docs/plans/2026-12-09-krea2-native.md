# Native Krea 2 in tela

Status: revision 2, 2026-12-09, after plan review by Opus and Sol (findings folded in; see "Review log" at
the end). Owner: the bob-ms/tela fork. Consumer: bob-ms/gen's video agent (`docs/plans/2026-12-09-video-agent.md`
in bob-ms/gen, section A4).

## Why

gen makes every keyframe of a video with Krea 2 on ComfyUI: the scene (`generate` on `sickollie`), a regional
render that puts the characters into the scene (`regional`), and a face pass that re-renders each face against
its reference (`facepass`). Rob's rule: ComfyUI is for prototyping, and a workflow that is understood moves to
native code. This plan moves Krea 2 into tela as a second model family, `krea`, stage by stage, with ComfyUI as
the oracle at every stage, and moves gen's Krea steps onto a `tela serve` tenant on vert's 4070 Ti SUPER.

The gain is what made tela win the video engine (bob-ms/book
`knowledge/concepts/bob-ms/tela-or-comfyui-video-engine-decision-2026-12-07.md`): a light container instead of a
node-pack zoo, no workflow drift between repo and host, and code agents can read.

## Scope

In scope, as gen runs them today (bob-ms/gen `api/server/pipeline.ts`, `scenes/renderers.ts`,
`scenes/keyframes.ts`):

- the scene: `sickollie` generate at 2816x1584 (and the 1632x1264 and 1264x1632 defaults), with ReDiverse on
  step 1 and up to one concept LoRA (`Krea2-realism-V2` at 0.8);
- `regional`: `Krea2RegionalMultiLoRAV12` with the scene as reference, two character LoRAs, 2048x1152, crop 16;
- `facepass`: lbouaraba `comfyui-krea2edit` edit patch and grounded encode, colour match, masked composite;
- `BobmsFaceMasks` (bob-ms/gen-comfy `custom_nodes/face_masks.py`).

Not in scope, and staying on ComfyUI: the `krea2` generate path (cielbleu fp8, `er_sde`, whose per-step noise
comes from the CUDA RNG), Sick Ollie's optional eye pass and Steppe upscale, the regional detailer, the inert
`ref_*` photo-mold inputs of V12 (refused if set), `tela quantize` for Krea, and the `refpack`/`tela refmod`
question (H3 work, owned by gen's spec). gen's A4 claim "the keyframe chain no longer needs ComfyUI" therefore
holds for the default chain only; gen narrows A4 when it flips its defaults.

Upstreaming needs Rob's word. The work is written to upstream cleanly (CODING_STYLE, gates, no bob-ms paths in
code).

## The oracle: Krea 2 as ComfyUI runs it

References are into `/comfyui/` inside the `bobms-comfyui` and `bobms-comfyui-4070` images and the custom
nodes under `/data/fast/comfyui/custom_nodes/` on vert, read on 2026-12-09 and spot-checked by both reviewers.
A stage that finds one of these wrong corrects this section in the same commit.

### DiT (`comfy/ldm/krea2/model.py`, `SingleStreamDiT`)

- Detected by `txtfusion.projector.weight` (`comfy/model_detection.py:1077-1088`).
- Single stream: 28 blocks over `[text ; image ; refs]`. Width 6144, 48 query heads and 12 KV heads of 128 (GQA
  4:1), SwiGLU hidden 16384, patch 2, 16 latent channels (`first` is Linear 64 -> 6144).
- Block (`model.py:169-218`): `tvec = tproj(tmlp(t))` (6 x 6144) plus a per-block `mod.lin`, chunked into
  prescale, preshift, pregate, postscale, postshift, postgate.
  `x += pregate * Attn((1+prescale) RMSNorm(x) + preshift)`; `x += postgate * MLP((1+postscale) RMSNorm(x) +
  postshift)`. Gates are raw. All Krea RMSNorms (`model.py:20-31`) use eps 1e-5, apply `1 + scale` in fp32,
  then round to the activation dtype.
- Attention (`model.py:62-106`): bias-free wq, wk, wv, wo and a per-token `gate` linear; per-head RMSNorm on q
  and k (eps 1e-5, weight `1 + scale` computed in fp32) before RoPE; output `wo(attn * sigmoid(gate(x)))`; scale
  `128^-0.5`.
- RoPE (`model.py:249-252`, `comfy/ldm/flux/math.py:20-33`): axes 32, 48, 48 channels, theta 1000, rotation on
  **adjacent** channel pairs (tela's flash rotates split halves, `flash.cu:88-98`). Text at (0,0,0); image at (0,
  row, col) of the patch grid; reference i at axis-0 index i+1.
- Timestep (`comfy/ldm/flux/layers.py:42-56`): 256-dim `[cos, sin]` of `1000 sigma exp(-ln(10000) k / 128)`;
  `tmlp` Linear 256->6144 (+bias), GELU-tanh, Linear; `tproj` GELU-tanh, Linear 6144->36864.
- Text fusion (`model.py:130-166`): unpack `[B, tokens, 12 * 2560]` to `[B, tokens, 12, 2560]`. The 12 tapped
  states for each token form an independent sequence through 2 layerwise blocks (20 heads of 128, SwiGLU 6912,
  no RoPE), then a Linear 12->1 across layers. Two refiner blocks attend over the text tokens, followed by
  RMSNorm(2560) -> Linear 2560->6144 -> GELU-tanh -> Linear.
- Head (`model.py:221-231`): `(scale, shift)` from the raw `tmlp` output plus `last.modulation.lin`;
  `Linear 6144->64((1+scale) RMSNorm(x) + shift)`. Patchification circular-pads the right and bottom edges
  to a multiple of 2 and the
  unpatchified velocity is cropped back to the original latent size.
- Output is the velocity: `x0 = x - sigma v` (CONST, `comfy/model_sampling.py:90-92`).

### Sampling

- Flux model sampling, constant `mu = 1.15` (`comfy/supported_models.py:2033-2036`,
  `comfy/model_sampling.py:413-443`), over a 10000-entry table. The DiT receives sigma unchanged as its timestep.
- Euler uses the float32 `x0 = x - sigma v`, then `d = (x - x0) / sigma`, then `x + d * (sigma_next - sigma)`
  (`comfy/k_diffusion/sampling.py:63-65,190-212`). Replacing `d` with `v` loses ComfyUI's intermediate rounding.
- `sickollie` (`renderers.ts:231-272`): euler, `beta` (alpha = beta = 0.6), 9 steps, cfg 1, split after step 1:
  step 1 on model + ReDiverse with RandomNoise, steps 2-9 on the model with DisableNoise. The seam is not a no-op:
  CONST applies inverse noise scaling on the first sampler's exit and zero-noise scaling plus a Wan latent
  out/in round trip on re-entry (`model_sampling.py:90-101`, `samplers.py:1220-1239`).
- Regional and face pass: KSampler euler, `simple`, 12 steps, cfg 1.
- Partial denoise (face pass, 0.75): KSampler builds `int(steps / denoise)` sigmas and keeps the last `steps + 1`
  (`samplers.py:1432-1442`), so 12 at 0.75 is the tail of a 16-step `simple` schedule. The initial latent is
  `sigma0 noise + (1 - sigma0) process_latent_in(enc)` (`model_sampling.py:94`). H3's `inpaint::denoise_sigmas`
  uses another rule and is not reused.
- Initial noise (`comfy/sample.py:9-59`): `torch.manual_seed(seed); torch.randn(latent.shape, float32, cpu)`, where
  the latent may carry a frame axis (`sample.py:45-59`); the harness records the actual rank.
- cfg 1 drops the negative: one forward per step.

### Text encoder (`comfy/text_encoders/krea2.py`, `qwen3vl.py`, `llama.py`)

- Qwen3-VL 4B (hidden 2560, 36 layers, ffn 9728, rope theta 5e6). **Two weight files are in use:**
  `Huihui-Qwen3-VL-4B-Instruct-abliterated-fp8_scaled` for the `sickollie` scene (`renderers.ts:15-38`) and
  `qwen3vl_4b_fp8_scaled` for regional and face pass (`pipeline.ts:57-60`). Their language prefixes are
  `model.language_model.` and `model.` respectively. The stage-0 ComfyUI conditioning path loads nonquantized
  parameters as fp16, but uses fp32 activations and fp32 linear compute with dequantized fp8 weights
  (`sd1_clip.py`, `full_precision_mm=True`); native fp8 matmul is not the conditioning oracle.
- Template: `<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text,
  spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n
  <|im_start|>assistant\n`. Encode the whole template, then strip through the user opener (the second
  `<|im_start|>`), keeping the assistant suffix (`krea2.py:43-57`). K1 has 132 input tokens and 98 conditioning
  rows. No BOS, padding or truncation.
- Taps: the hidden state entering blocks 2, 5, ..., 35 (12 taps, HF `hidden_states[i]`), no final norm, stacked
  layer-major (`krea2.py:17, 59-61`; `llama.py:1058-1113`).
- Grounded encode (lbouaraba `comfyui-krea2edit/__init__.py:428-513`): a system text, one
  `<|vision_start|><|image_pad|><|vision_end|>` per image before the prompt; each image capped at `grounding_px`
  on its long side by area downscale, then Qwen `smart_resize` bilinear (`qwen_vl.py:30-65`). Regional 1024, face
  pass 768.

### VAE

`qwen_image_vae` is the Wan 2.1 VAE (`comfy/ldm/wan/vae.py:432`): a flat module tree
(`decoder.upsamples.N.{residual,resample,time_conv}`, top-level `conv1`), dim 96, z 16, `dim_mult [1,2,4,4]`, x8
spatial, one frame. Pixels `2x - 1` in, `clamp((x + 1) / 2)` out (`sd.py:525-526`). Encode returns the posterior
mean. The 16 Wan 2.1 mean/std (`comfy/latent_formats.py:729-775`) apply between VAE and DiT, not inside the VAE
(tela's Wan 2.2 code normalises inside, `wan_vae_encode.cpp:225`).

### Weights and LoRAs

- Sick Ollie (`diffusion_models/Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors`, 13.15 GB, prefix
  `model.diffusion_model.`): 256 linears int8 with F32 `weight_scale [rows,1]`, declared once in
  `__metadata__._quantization_metadata` (format_version 1.0, every entry `int8_tensorwise`, convrot, group 256),
  with no per-layer `.comfy_quant`. comfy_kitchen's Hadamard (`tensor/int8_utils.py:11-37`) is H4^⊗4/16, the same
  matrix as tela's `convrot.cuh`. Both quantise activations per token, but Comfy's CUDA quantiser rounds the
  rotated value, divisor and quotient to BF16 before rounding to INT8 (`int8_linear.cu`,
  `quant_div_float_to_float`). It keeps the GEMM's row scale in FP32. Krea uses this rounding in tela's plain
  activation quantiser; H3 keeps its FP32 rounding.
- In ComfyUI every LoRA'd int8 linear is dequantised, folded, and requantised with `scale='recalculate'` and
  stochastic rounding seeded by `string_to_seed(key)` (`comfy/ops.py:365-368, 1683`; `model_patcher.py:2037`).
  D7 never requantises the int8 base; bit parity of LoRA'd linears is unreachable by construction.
- LoRA spellings on vert (fixtures for the KeyPolicy): ReDiverse and Mercy are native
  `diffusion_model.blocks.N.*.lora_A/B` (Mercy and identity edit also target all 4 txtfusion blocks).
  Krea2-realism-V2 and b3rt0 v10_000002500 are direct LoKr (`lokr_w1/w2`) with a per-module `.alpha`.
  ComfyUI ignores alpha for direct LoKr because it has no decomposed rank, so the scale is the requested strength
  (0.8 and 1.0). In decomposed LoKr, alpha divides by the inner rank. The folder also holds Kohya `lora_down`
  with alpha and `lora_unet_` names, and Diffusers `transformer_blocks`/`text_fusion` with decomposed LoKr
  (`lokr_w2_a`). CliffNodes' aliases are in `krea2_regional_multilora.py:203-228`, including the top-level aliases.
  For ordinary LoRA, ComfyUI scales by `strength * alpha / rank` and uses alpha = rank when the per-module
  tensor is absent (`comfy/weight_adapter/lora.py:249-283`). Safetensors training metadata is not a module alpha.
- Identity-edit LoRA `krea2_identity_edit_v1_2` (1.8 GB) at 0.68 in both regional and face pass.

### Regional (`Krea2RegionalMultiLoRAV12`, CliffNodes)

Chain: `Ideogram4PromptBuilderKJ` -> `Krea2RegionalMultiLoRAV12` -> KSampler. With gen's values
(`pipeline.ts:57-80`):

- **Edit mode with the scene as reference.** Sequence `[text | scene | target]` (krea2edit `__init__.py:253-255`);
  the scene is cover-resized to the canvas with torch bilinear, align_corners false (`v7.py:190-203`), encoded, and
  placed at axis-0 index 1. The edit forward runs with defaults (no fit mode, no boost). Identity-edit LoRA at
  0.68 on the whole model.
- **One caption** (`v12.py:215-356`): camera by the tallest active box, description, `Scene background: ...`, one
  clause per active region, and a no-duplicates sentence for two. The builder emits compact JSON with quantised
  0–1000 yxyx endpoints for the caption, but its separate BBOX output rounds x, y, width and height independently
  to canvas pixels; only the latter feeds masks and routing. V12 softens explicit counts, rewrites selfie and
  close-up wording for short boxes, uses each box's centre and height for its clause, and adds the couch action
  when named. It skips zero-strength slots and absent LoRAs (`None`), preserving the original box-to-slot association.
  Native `regional::compile` uses the request's existing `Edits`. Ground the unified caption once with the
  cover-resized scene (1024). Prefix spans are half-open and count only the Qwen user lanes. Shift them by the
  caption's offset within the **trimmed** encoder output (vision patches plus both vision delimiters, not the
  stripped system/user wrapper). K2/K3 start at row 578 of 837/850. V9 appends independent regional encodings
  and extends the optional attention mask; V12 slices both back to the original grounded length and uses the
  first appended offset to find that length (`v12.py:342-348, 778-856`). Native skips the discarded encodes.
- **LoRA by mask** (`krea2_regional_multilora.py:367-471, 512-617`; `v12.py:404-468`): every linear a region LoRA
  names, txtfusion included, gets `out += mask_r * delta_r(x) * strength_r * base_strength` (LoRA or LoKr). The box
  is padded by `max(0.35 w, 0.06)` in x and the y equivalent. The half-gap clamp applies only when the boxes are
  disjoint on that axis but overlap on the perpendicular axis. The two inward smoothsteps multiply on the
  integer token lattice, not at cell centres. Feather is capped at `0.30 min(padded w, h)` and floored at `1e-3`
  in token units. The node casts to bf16 **before** exclusive argmax (first slot wins ties). On a sequence strictly
  shorter than the target grid it broadcasts the **bf16 mean of the exclusive bf16 mask**, including txtfusion's
  length-12 for canonical grids. Otherwise, even at equality, it uses the trailing target rows. gen: Mercy
  1.4 x 1.1, b3rt0 1.0 x 1.1. Every block, every step.
- **Attention routing** (`v12.py:562-728`), two separate descriptors:
  - blocking owner: the first region whose box core (inset 25% x, 8% y) holds a target token, or whose clause span
    holds a text token. Rasterisation floors the low edge and uses `int(high + 0.999999)` on the high edge in
    grid units. Owner-0 **keys** are visible to all; owner-0 **queries** differ from every positive owner. A text
    key owned by r is hidden from text and target queries whose owner differs. A target key owned by r is hidden
    from text queries whose owner differs. This applies only to unmasked joint self-attention, not txtfusion;
  - attraction membership: full box (not core) and clause span, overlaps allowed. A pre-softmax bias of 2.494
    (2.5 carried as bf16 q/k channels with alpha `sqrt(2.5 / scale)`, `v12.py:48, 660-720`) between region r's box
    and its span, both directions.

### Face pass (`facepass.py`; gen `keyframes.ts:129-200`)

Per character with denoise > 0, left to right, each paste onto the previous composite, with the original slot
deciding seed and reference; no render when every denoise is 0:

1. Box, `up_w/up_h` and soft head mask from `BobmsFaceMasks`: crop widened 0.60 w each side, 0.50 h above, 0.30 h
   below, floored to 16; scale `max(1, target / min(w,h))` capped at `sqrt(max_mp 1e6 / (w h))`, sides floored to 16
   (gen: 4096, 2).
2. Crop, PIL Lanczos upscale on uint8 (`comfy/utils.py:1130-1138`), VAE encode; that latent is the KSampler input.
3. Model: identity edit at 0.68, character LoRA at `strength * 0.7`, `Krea2EditModelPatch` with the crop as
   source (`aligned`, fit mode: centre-crop within 8% aspect tolerance, torch bicubic antialias to the /16 grid,
   stride-1 positions with a fractional centred offset, `__init__.py:38-50, 107-160`) and the reference as
   `image_b` `beside (right of target)` after the same pixel-space fit, `ref_boost` 0.5 as `log(boost)` on
   target->last-ref logits (`__init__.py:170-199`).
4. Grounded encode of the prompt with crop and reference at 768.
5. KSampler euler/simple, 12 steps, seed `7 + slot`, denoise per character (Mercy 0.75).
6. Decode, Lanczos back to crop size, Reinhard colour match to the crop (KJNodes `ColorMatch`, color-matcher 0.6.0
   lαβ global mean/std), composite through the soft mask.

Face masks (`face_masks.py:20-225`): YOLOv8m face (`face_yolov8m.pt`, conf 0.4), sorted by centre x; YOLOv8m-seg
persons (conf 0.3, retina masks); Segformer face parsing (head = labels 1-13 and 15); `parse` (gen's default) or
`ellipse` mask; count mismatch raises `ValueError` with both numbers and the boxes, which gen shows as the step's
error.

## Design decisions

- **D1. A `krea` family beside `h3`.** `native/src/models/krea/`: `config.h`, `dit.{h,cpp}` (load, prepare,
  evaluate, render), `text.{h,cpp}`, `options.{h,cpp}`, `lora_policy.{h,cpp}`, `regional.{h,cpp}`, `edit.{h,cpp}`,
  `pipeline.{h,cpp}`, `kernels/`. Registered in `engine/registry.cpp`; the probe requires
  `txtfusion.projector.weight` and the block shapes, and the h3 probe gains a negative check for it, so order does
  not decide. Its own `krea::Codecs` (text encoder, VAE); `engine::Codecs` is H3-shaped. Explicit CMake targets.
- **D2. Text encoder: tela's qwen3vl, taught to tap.** `qwen3vl::encode` takes a list of tap indices with the
  final norm off; the 4B `Config` is passed explicitly everywhere (32B defaults leak, `qwen3vl.h:239-253,
  334-336, 399-401`). `tools/convert_comfy_te.py` converts both ComfyUI fp8_scaled files (each prefix) to bf16 and
  to tela int8 convrot, with a per-tensor checksum log. Gates in order: token ids, bf16 taps against the fp8
  oracle, then int8 taps. Production weights are the converted Huihui file for the scene and the converted stock
  file for regional and face pass. BF16 is the Krea default; INT8 ConvRot is opt-in. The converter defaults to
  language-only output, keeping embeddings and norms in BF16 in both formats. For grounded encode, use
  `tools/convert_comfy_te.py --vision --precision bf16 --output-dir /data/rocket/models/krea <stock-fp8-file>`.
  This adds the unmodified BF16 tower (24 blocks, deepstack at 5, 11, 17) to the stock language weights in
  `qwen3vl_4b_grounded_bf16.safetensors` and checksums both. The existing qwen3vl vision forward and language
  DeepStack injection use the checkpoint's 4B config. Grounded encode matches stock ComfyUI's BF16 vision position
  interpolation and uses FP16 flash attention to preserve accuracy in the single-image DeepStack outputs. H3 retains
  FP32 position interpolation and BF16 attention. The layout returns the caption offset relative to the retained
  conditioning, including both delimiters for each image before the caption.
  `tools/capture_krea_grounded.py` imports ComfyUI and Krea2EditGroundedEncode to capture the K2 caption with K1
  at 1024 and with the canonical Mercy reference added at 768. The captures and FP32 perturbations for
  `ctest -V -R '^krea_te_grounded$'` live under `$H3_DATA/goldens/krea/stage2/te/`.
  With PyTorch and safetensors installed, run
  `python3 -m unittest discover -s tools -p test_convert_comfy_te.py` to check the converter fixtures.
  Run `H3_DATA=/data/rocket/models ctest --test-dir
  <build> -V -R '^krea_te_taps$'` under the GPU lease to measure the 2816x1584 K1 taps for both Huihui outputs.
- **D3. VAE: a Wan 2.1 graph.** Not a generalisation of the Wan 2.2 code: a 2.1 weight walker and forward
  (flat upsample blocks that halve channels, `comfy/ldm/wan/vae.py:339`), encode and decode, tiled for 2816x1584
  and 2 MP crops, beside the 2.2 code in `models/wan_vae/`, sharing conv kernels. Stats are a table selected by
  the detected layout and an unknown `z_dim` throws (today it silently becomes 0/1, `wan_vae_weights.cpp:207-208`).
  Normalisation happens in exactly one place, the krea pipeline's VAE boundary, and every golden is labelled raw
  or normalised. Before any shared code moves, stage 0 captures Wan 2.2 encode and decode goldens and adds a
  bit-exact L1 guard (the existing test asserts only PSNR > 18 dB and skips without paths).
- **D4. DiT on existing kernels, with named gaps.**
  - Linears: tela's int8 W8A8 convrot path. A new strict reader parses `_quantization_metadata` 1.0 and requires
    every I8 weight to have an entry equal to `{int8_tensorwise, convrot, 256}` and an F32 `[rows,1]` scale;
    the turbo/raw files' per-layer U8 `comfy_quant` form is refused until handled. The MLP's 16384-column input
    goes through the plain activation quantiser, not the 14336-column fused norm quantiser (`int8.cu:882`); an L0
    test covers every Krea shape.
  - Attention: `kernels/flash` with GQA and qk-norm, plus an adjacent-pair RoPE variant (a kernel flag, not a
    load-time row permutation, which would ripple into q/k norms, scales and every LoRA's B rows); the qk-norm
    weight is pre-added `1 + scale` in fp32. The sigmoid output gate is fused into the attention epilogue or the
    `wo` input quantiser, whichever profiles better.
  - Norms, modulation, SwiGLU from `kernels/norm` and `nn/`. New in `models/krea/kernels`: the 3-axis theta-1000
    RoPE table and the sinusoidal timestep (Rule of Two before moving them to common).
- **D5. Host sampler.** [`models/common/schedule`](../../native/src/models/common/schedule.h) builds the float32
  Flux table and selects `simple` and `beta` entries (beta quantiles in double). For Flux, PyTorch evaluates the
  scalar-over-tensor expression as a float32 reciprocal followed by multiplication, not a direct division.
  [`krea::sampler`](../../native/src/models/krea/sampler.h) owns partial denoise, CONST Euler and the two ReDiverse
  passes. It takes a VAE-space latent in contiguous `[B,C,...]` order and leaves it in model space after the
  final inverse noise scaling. The DiT callback supplies velocity for each sigma; an empty noise span means
  DisableNoise. Regenerate the CPU fixtures on vert from the repository root:

  ```bash
  docker exec -i -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 bobms-comfyui /opt/venv/bin/python - --cpu \
    < native/tests/cpu/dump_krea_sampler.py > native/tests/cpu/krea_sampler_fixtures.inc
  ```

  The weights-free replay feeds each recorded BF16 DiT velocity to the host sampler. It checks the float32
  callback `x`, the BF16 DiT input and timestep at each step, and each pass's `sampler.safetensors` output
  (after inverse noise scaling, before `process_latent_out`). All four stage-0 scenes match bit for bit, with
  max absolute difference 0 at every step, the seam, and the final saved latent. Run with
  `H3_DATA=/data/rocket/models ctest --test-dir build -R '^krea_sampler_replay$' -V`.
- **D6. Torch-identical noise.** [`torch_randn::fill`](../../native/src/models/common/torch_randn.h) fills a
  contiguous float32 host buffer as one freshly seeded CPU `torch.randn` call. It uses mt19937 seeded with the
  low 32 bits, double-precision Box–Muller below 16 elements, and the AVX2 build's 16-element layout and fused
  polynomial math otherwise. The AVX2 arithmetic is reproduced in portable C++ with explicit FMA rounding;
  a remainder consumes its uniforms before the overlapping last 16 elements are redrawn. Acceptance reached:
  bitwise against vert's AVX2 torch 2.14.1+cu130, with full-tensor SHA-256 and edge bits checked across all five
  seeds and seven shapes. To regenerate the fixtures on vert from the repository root:

  ```bash
  docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 bobms-comfyui /opt/venv/bin/python \
    -c "$(<native/tests/cpu/dump_torch_randn.py)" > native/tests/cpu/torch_randn_fixtures.inc
  ```

  Every parity test also accepts `noise=<file.safetensors>`, so none depends on D6. Seed 0 is a seed: the CLI and
  serve distinguish an explicitly supplied 0 from an absent seed, with a regression test.
- **D7. LoRAs are branches on one base.** Linears table: 28 blocks x 8 and 4 txtfusion blocks x 8
  as int8 linears, plus the bf16 top-level linears and `txtfusion.projector` as shadow-fold targets; a KeyPolicy
  with the fixtures above.
  Every LoRA, the identity edit included, runs as a branch on the one int8 base: the stage-0 budget leaves no
  room for a second, folded 11.3 GiB copy on the 4070, and refolding or re-uploading it when a chain moves between
  the scene and regional costs at least 4.4 s each way over that card's link. The identity edit's r256 factors
  (1.70 GiB) cost about 7% more linear FLOPs at 19k tokens. Its stochastic-rounding gap to ComfyUI's fold is
  measured against the P2 bar in stage 2. `Dit::prepare` takes `LoraSets {shared, first_only}` and budgets both
  sets once. The sampler selects `LoraPass::first` before the seam and `LoraPass::rest` after it; the timestep index
  is global across the two passes. ReDiverse belongs only in `first_only`.
- **D8. Region LoRAs are masked branches.** `regional::masks` yields one `RegionMask` per active slot; bind
  the adapter by its original slot. `scales(rows)` is strength-free: zeros before the trailing exclusive
  target mask, or the repeated mask mean for short sequences including canonical txtfusion. Upload it to
  `lora::Factors::row_scale`, an optional device float vector indexed by activation row. Include effective
  region strength in `Factors::scale` once, alongside adapter alpha; Comfy folds it into the LoRA up factor
  or LoKr w1. Two regions are two factors on one base. The up epilogue applies the scale before its BF16
  store and before residual gating or SwiGLU. Size scratch with the same row-scale presence used at launch:
  the non-tensor-core LoRA and W1-first LoKr paths reserve a strip of FP32 products. Measure and execute with
  the same factors and dimensions. Unmasked factors keep their scalar paths.
  The L0 FP64 cases cover exclusive accumulation, gated residual, short-sequence mean, wide fallback and the
  W1-first, batched and fused SwiGLU LoKr paths. H3 CFG 1 and 2 remain bit-exact in INT8, BF16 and W4A8 on sm_120.
- **D9. Regional attention: two descriptors and a bias.** `regional::route` supplies shifted clause spans
  and host owner and membership arrays for `[text | scene | target]`, with zeros on scene rows. The two
  `Sequence` segment boundaries give the token kind; owners are one-based and membership bit 0 is the first
  active clause. Pack those into the device `TokenRoute` arrays in `flash::Args::routing` (one entry per row;
  self-attention can share the query and key array). Owner 0 is globally visible as a **key**, but owner-0
  text/target queries still differ from nonzero owners on blocked pairs. Reference queries are unblocked.
  Attraction applies once per visible box/span pair, not once per overlapping box, before softmax; a fully
  blocked row returns zero. The 128-wide BF16 kernel adds the unscaled dot product of
  CliffNodes' appended channels: `bf16(sqrt(2.5 / (1/sqrt(128)))) = 5.3125` on either side, so the added logit
  after scaling is `5.3125²/sqrt(128) = 2.494554`. This needs neither wider Q/K buffers nor a dense mask.
  Routing uses a separate tile specialization for full BF16 attention and composes with ranged per-key bias
  (`ref_boost`). The dense L0 oracle covers owner 0, overlapping memberships with first-owner ties, masking
  before softmax, fully blocked rows and tiles, and same-address descriptor updates on CUDA graph replay.
  On sm_89 and sm_120 the dense oracle reached `rel_l2=0.001516` (max absolute error `9.562e-5`). Unmasked Krea Flash
  at 19,509 rows, 48 Q / 12 KV heads, D=128 BF16 with sigmoid gate took 39.206 ms before and 39.188 ms after
  on the RTX 5090 (median of three interleaved 30-launch CUDA event means per binary after five warmups).
  Both regional kernel suites passed synccheck and racecheck on sm_89 and sm_120 with no new hot spills.
- **D10. Face masks native, last.** `models/facemask/`: YOLOv8m detect and seg (letterbox, NMS, retina-mask
  restore) and Segformer (its processor config), converted from the pinned `.pt` and Transformers checkpoints by
  `tools/convert_facemask.py`, plus `face_masks.py`'s post-processing for both modes and its error text.
- **D11. Resampling primitives.** PIL Lanczos on uint8, torch bilinear (align_corners false), torch bicubic with
  antialias, area downscale and Qwen smart_resize, each a host or GPU primitive with CPU tests against PIL and torch
  values. Grounded encode caps the long side with torch-style area bins, then reuses Qwen smart_resize and
  host bilinear (align_corners false). It sends packed RGB float pixels to patchification without a second
  uint8 round trip. Before grounding, the regional caller applies `regional::cover` as V9 does: round the
  scaled size, use the shared torch-bilinear primitive, and take a floor-centred crop to the canvas. The
  standalone K1 encoder oracle instead takes the raw image. `krea_grounding` pins both grounding resize
  stages and the two-image token layout against values captured in ComfyUI on CPU. After decode,
  `regional::crop` removes the request's `crop` columns from each side.
- **D12. Requests and jobs.** Submit Krea as an async image job: `POST /v1/images/generations` and
  `/v1/images/edits` accept `"async": true` and return `202` and a job id. `background` remains the ignored
  OpenAI style string. Poll `GET /v1/images/{id}`, fetch `/content` when complete, and `DELETE` to remove or
  cancel a job. Images share the video job store and lease-drain counts; a cancelled render counts until it exits.
  Typed bindings:
  - `model`/`checkpoint` IDs are relative to `diffusion_models/`; `lora` (including `regions` and `characters`
    LoRAs) is relative to `loras/`. `HttpPolicy::asset_id` allows subfolders like `Krea 2/character/x.safetensors`,
    rejects `..` and absolute IDs, and checks existence. Keep the existing absolute top-level/option `lora` path
    with `--allow-local-paths` for gen.
  - `image[0]` is the scene or keyframe. Use contiguous `image[1..]` inputs, bound by explicit `ref` and `mask`
    indices, not by upload order. Accept multipart uploads, base64 data URIs or server paths under
    `--allow-local-paths`.
  - On Krea `/v1/images/edits`, `regions` and `characters` are top-level arrays of one or two objects (JSON array
    text in multipart), in slot order. Both use gen's `lora`, `strength`, and `prompt`. `regions` also has a
    normalized `box` with `desc` and requires a non-empty `description`; `crop` is a non-negative integer, defaults
    to zero and requires explicit width if nonzero (`2*crop < width`). Characters carry `denoise`, a required
    `ref`, and optional `mask` and integer pixel `box` together, with no reused image indices. Refuse unknown
    fields and report the failing field path, with CPU coverage of the contract.

## Parity harness (stage 0, used by every stage)

- **Two graphs per case.** The exact scene graph, frozen as JSON with its gen commit, already uses
  `SamplerCustomAdvanced` with BasicScheduler, CFGGuider, KSamplerSelect and SplitSigmas. The twin changes only
  RandomNoise to `TelaNoise` in save mode, leaving the second pass's DisableNoise unchanged. A separate dump run
  adds the probes. Stage 0 gates on both variants matching independent runs of the exact graph pixel for pixel.
- **Nodes, added to bob-ms/gen-comfy `custom_nodes/`** (deployed like the rest of the pack, with its type and
  fixture regeneration): `TelaNoise` (a NOISE object with `seed` and `generate_noise(latent)` that saves or loads
  the exact tensor, rank and dtype checked) and `TelaDump`, a model patch adding the outermost DIFFUSION_MODEL
  wrapper so it sees the krea2edit and V12 wrappers, recording x, sigma, conditioning and output for every call,
  and sampler-callback latents per step.
- **Fixture extractor.** Node-internal state (caption, clause spans, LoRA masks, owners, attraction flags, colour
  match statistics) is computed by importing the node modules inside the container (`docker exec`, no prompt
  queued) and written as CPU-test fixtures. The [regional extractor](../../native/tests/cpu/dump_krea_regional.py)
  runs Ideogram's builder, V12's caption compiler, V9 append/V12 trim and span shift, V12's runtime masks and
  descriptors, V7's cover and ComfyUI's ImageCrop. It uses the stock Krea tokenizer and Qwen image preprocessing
  to count vision rows, and captures the owner callback and q/k flags without running attention or loading model
  weights. K2/K3 at 2048x1152 and single, overlapping, adjacent and tied boxes are covered. Regenerate from
  the tela root on vert with the frozen scene PNG:

  ```bash
  tela-build-slot docker exec -i -e CUDA_VISIBLE_DEVICES= bobms-comfyui \
    /opt/venv/bin/python -c "$(<native/tests/cpu/dump_krea_regional.py)" --cpu \
    "$(<docs/calibration/canonical_scenes.md)" \
    < /data/rocket/models/goldens/krea/canonical/scene-2816x1584-s7.png \
    > native/tests/cpu/krea_regional.inc
  ```
- **Goldens.** Run on `bobms-comfyui-4070` under the lease, every run forced to recompute; stored on vert under
  `$TELA_MODELS/goldens/krea/<stage>/<case>/` with a manifest: inputs and dependency hashes, ComfyUI and node-pack
  commits, and the attention backend, quantisation, offload and VAE tiling modes actually used.
  Both sampler dumps store `sampler.safetensors:output` in **model space**, after inverse noise scaling and
  before ComfyUI's `process_latent_out`. Apply `Wan21.process_out` once in FP32 to the captured first-pass exit
  before re-entering the second sampler, or to the captured final exit before decoding (`raw_decode_input`).
  The 16-channel result of VAE encode is the **raw** posterior mean. The scene graph does not encode.
  The separate encode oracle uses the 1632x1264 base case's `exact-1/render.png` divided by 255. The [VAE oracle script](../../native/tests/l1/krea_vae_oracle.py) captures
  these tensors in `stage0/vae/` on the leased 5090, independently of the four scene-generation runs. The same
  script with `--dtype float32` writes the reference (TF32 disabled) in `stage0/vae/fp32/`; the L1 test compares both
  native paths to FP32 and requires neither to exceed ComfyUI BF16's error against the same reference.
  `ImageVae` takes and returns planar RGB in `[0,1]` and raw CHW latents. A tile size of zero measures or runs
  untiled. Tiled decode keeps the full bottleneck attention and discards overlapping convolution halos, so it
  does not change the context seen by attention or blend a tile's padded edge into the picture. The 112-pixel
  halo covers the 104-pixel receptive radius of the three upsamplers, their residual blocks and the RGB head.
- **Bars from perturbing the oracle**, never from two identical runs: comfy_kitchen eager vs cuda backend, a
  different stochastic-rounding seed, fp8 compute off for the TE, and an fp32 reference of each component. tela
  must sit within the oracle's own spread at each component and end to end. Component bars (TE taps, one DiT
  forward, LoRA'd single forward, VAE raw encode and decode) and image bars (PSNR over the frame and over each
  face crop and mask boundary, mask IoU and soft-mask L1, box IoU) are fixed separately from measured oracle
  evidence, not loosened to hide a native regression (CODING_STYLE §6). Rob's eye on the stage's renders is
  the last gate before a gen default flips.
- **Measured bars (frozen).** [`bars.py`](https://github.com/bob-ms/gen-comfy/blob/fe6d2c605398bbccc05e296850de22c1991aeb75/harness/krea-stage0/bars.py)
  at gen-comfy fe6d2c6 ran on the leased 5090 and wrote `$TELA_MODELS/goldens/krea/stage0/bars/bars.json`
  (SHA256 `182d53dc…b5ab46`) with per-case and per-layer rows; tests read the exact limits from it, not the
  rounded figures here. Perturbations: P1 comfy_kitchen eager (8,960 eager INT8 linears), P2 stochastic-rounding
  seed +1, P4 an FP32 reference (outside the spread), P5 5090 vs the 4070 goldens. P3 (TE fp8 compute off) does
  not apply: stock conditioning already dequantises the FP8 weights and computes in FP32. Cells are max relative
  L2 / min cosine / max abs.

  | Component | Bar | Source |
  |---|---|---|
  | TE taps | 0.038824 / 0.999256 / 13.51611 | P4, the upstream BF16 encoder file vs the FP8 file ComfyUI runs (see below) |
  | Plain DiT rest forward, 1632×1264 | 0.05868654717538847 / 0.9982767228953848 / report only | P1 and P5 over all eight fixed-input rest forwards |
  | Plain DiT rest forward, 2816×1584 | 0.07456582938083309 / 0.9972165324042925 / report only | P1 and P5 over all eight fixed-input rest forwards |
  | LoRA'd DiT forward | 0.074232 / 0.997248 / 1.37305 | P2 spread |
  | VAE encode, decode | no tela path further from FP32 than ComfyUI BF16 | P4; raw 5090 outputs kept in `bars/raw-vae/` |
  | RGB8 frame | 15.8 dB / SSIM 0.664 | P1 spread |

  The TE oracle is deterministic (P5 spread 1.2e-6). The TE taps test uses the upstream-BF16-file distance in
  `metrics.P4.te_bf16_original.scene`, not `observed_spread.te` (P5), as a numerical regression check. It is too
  loose as a proxy for composition: D2 measured 0.0059 (BF16) and 0.0302 (INT8 ConvRot), both below 0.0388,
  but the INT8 taps shifted K1's framing. BF16 converted from the Comfy encoder is the default. INT8 ConvRot
  remains an explicit lower-memory option, not the scene fidelity baseline. The frozen RGB floor catches a
  broken pipeline but not every composition change; Rob's visual review is the last gate.

  The per-case plain-DiT bars supersede the original single-sigma first-forward bar (0.058687 / 0.998277 /
  1.35156). The original measurement did not cover later sigmas: at 2816×1584 rest step 2, P5 alone reached
  0.074566 / 0.997217 / 2.421875 with unmodified ComfyUI. The tests derive each case's maximum relative L2 and
  minimum cosine from all eight P1 and P5 rows in `bars/rest-forward-spread.json` (SHA256 `9ed84d82…2e63`).
  P1 compares eager and CUDA ConvRot on the leased 5090; P5 compares that CUDA run to the original 4070 capture.
  Gate every teacher-forced forward on those two metrics; report max abs without gating it because the oracle's
  own per-step peaks vary from about 0.15 to 2.42. These fixed-input measurements are not a bound on accumulated
  trajectory drift. `bars.json` remains unchanged for the other gates, including `dit_lora` and the RGB8 floor.
  The stock encoder taps for the 98-row K1 prompt are `bars/stock-te.safetensors` (F32 `[1,12,98,2560]`).
- **Tests.** L1 goldens (`tests/l1/krea_*.cpp`) run on vert's acceptance runner with `H3_DATA` populated; a skip
  (77) is not a pass. CPU tests for host logic, L0 with FP64 oracles for kernels. Every stage also runs the repo
  gates: `style_scan --strict`, `perf_lint --strict`, `check_spills --strict-hot`, `racecheck.sh`,
  `profile_mem.py`, `ctest -L cpu` and `-L l0`, and H3's `test_model_cuda_graph` (bit-exact, CFG 1 and 2) for any
  shared kernel change. Krea canonical scenes K1-K4 (the scene at 2816x1584 seed 7, LF1 and LF2b at seeds 7 and
  23, the face-pass inputs) are registered fork-locally in `docs/calibration/canonical_scenes.md`. slate's RTX
  3080 (sm_86) joins vert's sm_89 and sm_120 acceptance runs; see Q1 for its Stage 0 and Stage 1 results.

## Stages

Each stage lands on the fork's main when its gates pass. gen flips a default only for a whole chain segment
that can stay on one engine (below), after Rob has looked at the renders.

### Stage 0. Harness, contract and budget

- `TelaNoise`, `TelaDump`, the twin graphs, the fixture extractor, the bars; first goldens: the scene at
  2816x1584 and 1632x1264, seed 7, with ReDiverse and with Krea2-realism-V2 at 0.8; TE taps for both encoders;
  one LoRA'd forward.
- Wan 2.2 bit-exact guard (D3). Seed-0 fix (D6). D6 noise with its CPU test.
- `krea` family registered: probe, options, a pipeline that refuses to render; registry test with positive and
  negative fixtures. D12 request schema, asset ids and job routes with CPU tests.
- **VRAM budget and probe on the 4070.** Done: [`tools/krea_budget.py`](../../tools/krea_budget.py) reads the
  weight headers and [`tools/krea_probe.sh`](../../tools/krea_probe.sh) measures the card under its lease. See
  [Stage-0 budget](#stage-0-budget-4070) below. Every shape fits, and none stays on ComfyUI. Stage 1's gate
  replaces the probe's cuBLASLt timings with tela's own forward and VAE decode, cold and warm in one process.

#### Stage-0 budget (4070)

Measured on vert's RTX 4070 Ti SUPER on 2026-12-09 under its lease, with its idle tenants present
(ComfyUI-4070, llama-server and the display: 14289 MiB free after the CUDA context). The plan keeps 512 MiB for
tela's own scratch, which leaves 13.45 GiB. The card's link runs at **PCIe 3.0 x4** (`LnkSta` x4, downgraded
from x16): pinned uploads reach 2.79 GB/s, 156 ms per 414 MiB DiT block. cuBLASLt measured INT8 at 343 TOPS and
FP8 at 338 TFLOP/s. Reproduce with `tools/krea_probe.sh 4070` and `tools/krea_budget.py`.

Placement:

- **DiT blocks** (11.33 GiB int8): a resident prefix and a streamed tail through `Heap::set_resident`, with a
  two-block ring (0.81 GiB). A cold load of all 28 blocks takes 4.4 s.
- **tmlp, tproj and txtmlp** (0.59 GiB bf16): evaluated once per request for every sigma and for the prompt, then
  dropped (0.2 s of upload).
- **Text encoder** (7.27 GB / 6.77 GiB of BF16 scene weights): uploaded layer by layer before the DiT on each
  request, into space reused by DiT activations. Allow about 2.6 s of transfer alone at the 4070's measured
  2.79 GB/s pinned rate; encode telemetry includes compute and any cold staging. Only one layer slot (192.5 MB)
  is needed for streamed weights; embeddings are gathered on the host. The stage-2 vision tower (0.77 GiB) is
  separate from the scene upload.
- **VAE** (0.24 GiB) is resident. Decode is tiled whenever the untiled working set exceeds the room left beside
  the resident blocks, which applies to K1 at 2816x1584.
- **LoRAs** are all branches (D7), and their factors stay resident while in use.
- **Host RAM** for tela-4070: budget 12.2 GiB for DiT staging, 6.77 GiB for BF16 scene encoder weights and up to
  3.4 GiB for LoRAs (about 22.4 GiB before transient overhead). Verify the 24 GiB tenant limit with the
  changing-LoRA profile; the host pin budget can use mapped weights rather than pinning every copy.

Worst-case LoRA sets: the scene with ReDiverse, realism V2 and b3rt0 v10; regional with identity edit, b3rt0 and
Mercy; the face pass with identity edit and b3rt0. The forward time is an estimate: measured INT8 linears plus
dense attention at half the FP8 ceiling.

| Shape | Tokens | Activations GiB | Branches GiB | Resident blocks | Forward s | Stream stall s/request | VAE decode untiled / room GiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K1 scene 2816x1584 | 17522 | 1.92 | 3.10 | 17 / 28 | 3.2 | 6.6 | 3.19 / 2.11 |
| K1 scene 1632x1264 | 8156 | 1.06 | 3.10 | 19 / 28 | 2.0 | 10.1 | 1.48 / 1.30 |
| regional 2048x1152 | 19509 | 2.10 | 3.37 | 16 / 28 | 3.5 | 7.3 | 1.69 / 2.24 |
| face pass, 2 MP crop | 25104 | 2.61 | 3.16 | 15 / 28 | 4.4 | 0.0 | 1.43 / 2.86 |

At 156 ms per block, every streamed block stalls a forward unless the block's compute takes as long, which only
the face pass reaches. With a typical set (ReDiverse or the identity edit plus a 0.2 GiB character LoRA), about
seven more blocks stay resident and the stall shrinks in proportion. At an estimated 28-37 s per scene request,
the native path still undercuts ComfyUI-4070's 65 s and 86 s whole-prompt times for K1 (stage-0 goldens).
Moving the card to an x16 slot would cut every stall and cold load by about four times.

### Stage 1. The scene (gen `generate` on `sickollie`)

D2 (scene encoder), D3 decode, D4, D5 with the ReDiverse seam, D7 branches (ReDiverse, realism, Mercy, b3rt0).
Gate: parity on the stage-0 goldens plus `stage1/b3rt0` (1.0) and `stage1/mercy` (1.4) forwards on the same K1
2816x1584 seed-7 input, one character adapter at a time without ReDiverse, captured on the leased 5090 under
stage 0's arithmetic flags and compared to the same frozen `dit_lora` bar. Dumps on both sides of the seam;
warm and cold timings on the 4070 beside ComfyUI-4070's for the same graph; memory bounded across ten
requests with changing LoRAs.
For each base size, `krea_scene_rest` checks every fixed-input forward with the captured DiT input, timestep and
conditioning against its case's plain-DiT L2/cosine bar and reports the same comparison with native BF16 text.
The free-running rest pass starts from the captured first-pass exit and reports per-step drift and final-latent
difference. Both the rest-render check and full K1 use the frozen `observed_spread.image` floor (15.8 dB /
SSIM 0.664), not per-case RGB limits. Rob's eye is the final gate.

4070 INT8 text comparison (ReDiverse, saved seed-7 noise): cold/warm **23.54/15.71 s** at
1632x1264 and **44.07/37.08 s** at 2816x1584. A ten-request profile at 2816x1584 alternating base with Realism V2
at 0.8 finished with 13,924 MiB sampled peak PID VRAM, 12,565 MB peak host RSS, no writes and no post-exit VRAM
leak. The text encoder used the mmap fallback for its host RAM budget. The nine K1 forwards matched the saved
sigma schedule and the first input was bit-identical. The first velocity had relative L2 0.00947, but the second
rest velocity reached 0.388 as the path drifted. Large full-frame RGB remains below the bar: 16.36 dB / 0.63322
against the frozen RGB floor (15.8 dB / 0.664). These timings and memory results describe INT8 text, not the
BF16 default.

A scratch D4 implementation of Torch's FP32 RMS reduction tree passes all small fixed-input forwards on both
cards (4070 step 3 max error 3.17969 → 0.47656). At 2816x1584 rest step 2 the 4070 still exceeds the measured oracle
spread (relative L2 0.08801 and max 2.51953 vs 0.07457 and 2.42188), and its full-frame RGB remains red
(16.30 dB / 0.63610). That implementation and any change to the parity bar are not adopted on this evidence.

With unchanged D4 and the same 2816x1584 K1 inputs, BF16 text improves RGB on both cards: **18.01 dB / 0.7030**
on the 4070 (52.67 s with step dumps) and **19.65 dB / 0.7644** on the 5090. INT8 text on the 5090 also fails
(**16.66 dB / 0.6360**). BF16 clears the frozen RGB floor on both cards; INT8 misses the SSIM floor on both.
Using the saved Comfy context at both passes with the unchanged native DiT, sampler, ReDiverse and VAE gives
**19.27 dB / 0.7628** on the 4070. This control isolates text conditioning's contribution to the RGB failure; it
does not pass a native-encoder or fixed-input DiT gate.

On identical post-RoPE Q/K/V on the 4070, Comfy's outputs match PyTorch Flash SDPA bit-for-bit in the
layerwise, refiner and first image attentions. Native attention's relative L2 is 0.000026, 0.001026 and 0.000937
respectively. A scratch 32-key reverse traversal (PyTorch's SM89 layout) reduces the refiner and image errors
to 0.000020 and 0.000373, but does not pass the fixed-input full DiT. Matching PyTorch's unfused softmax scale
and sum order also leaves failures, with or without the RMS control. RoPE table coefficients for the 1632x1264
case match the 5090 oracle exactly; the isolated rotation is below 0.00000036 relative L2. Neither attention
prototype is a production change.

The combined softmax and RMS prototype passes large 4070 RGB with BF16 text (19.22 dB / 0.75063), but not INT8
text (16.45 dB / 0.64467) or fixed-input D4 (small step 3 max 2.60547, large step 2 max 2.9375).

The prototype trials above used the original single-forward DiT bar and the provisional per-case RGB limits.
Neither prototype changes the production arithmetic.

Stage 1 default on the 4070: BF16 text, ReDiverse and the saved K1 noise. Cold/warm **30.92/16.92 s** at
1632×1264 and **50.03/38.03 s** at 2816×1584 with pinned host text weights, versus the stage-0 ComfyUI whole-graph
measurements of 65 s and 86 s. The 2816×1584 CLI run auto-selected BF16, finished in 50.78 s and scored
**18.01 dB / 0.70299** against the stage-0 frame. The measured warm encode is 2.54–2.57 s; cold encode
including host weight load is 7.54–7.73 s. All 16 oracle-conditioned DiT forwards pass on each card: the worst
relative L2 for small/large is 0.051436/0.073510 on the 4070 and 0.040771/0.074562 on the 5090.

Under a 24 GiB RAM cap on the 4070, BF16 text uses mapped host weights and a pinned staging window. Ten
2816×1584 requests alternated base with Realism V2 at 0.8 in one process. `profile_mem.py` measured 13,924 MiB
peak PID VRAM, 12,751 MB peak RSS, 62,397 MB reads, zero writes and zero post-exit VRAM leak. The first base
request took 48.02 s; subsequent base requests took 39.37–39.50 s and Realism took about 50 s.

The BF16 rest-render test passes both sizes on both cards. The native-conditioning diagnostic is outside the
plain-DiT bar on 4070 small step 1 (0.06114 relative L2 / 0.998140 cosine); that component bar gates the same
saved oracle conditioning, and the native small RGB rest render passes at 22.40 dB / 0.87375.

Stage 1 added no GPU kernels. Krea L0 and its synccheck/racecheck pass, as do the 5090 H3 CUDA graph check and
60 CPU tests (the existing concurrency and overlayfs exclusions). The 5090 full L0 run passed 41 of 43: the
unchanged `heap_fold_spill_under_cgroup` page-cache assertion and `kernels_gqa_flash` sm_120 FP4 oracle fail
identically on the base binaries. The full spill scan is also byte-identical to base: 23 pre-existing hot
records, none in Krea.

Then: the 4070 tenant goes live (below); gen moves the scene step (one segment: it reads nothing else).

### Stage 2. Regional keyframe (gen `regional`)

D3 encode, edit-mode sequence, the 4B vision tower and grounded encode, identity edit as a branch, builder and V12
caption as host code, D8, D9, D11's bilinear cover-resize, gen's in-graph crop. Gate: goldens for LF1 and LF2b at
seeds 7 and 23 at 2048x1152, an ablation with routing off, H3 graph and canonical gates.

The deployed V12 `_get_topts` reads `args[4]`, but ComfyUI passes transformer options at `args[5]`.
The exact and routing-off captures are pixel-identical in all four cases. The deployed parity gate uses
native routing **off** with region LoRA masks still active. Native routing **on** is opt-in. Its diagnostic
oracle patches the argument index for the harness only; it is not the deployment baseline.

`krea_regional_keyframe` first supplies the saved reference latent, text, per-step BF16 input and timestep
and scores each velocity against the all-case P1/P5 limits in `stage2/bars/regional-forward-spread.json`
(0.064885995 relative L2, 0.997893065 cosine, 2.562067 max absolute error). It then renders from the saved
noise with native VAE and grounded conditioning and scores the cropped RGB8 against the D-frame floor
(15.8155024 dB, 0.663795766 SSIM). The LF1 seed-7 step-0 comparison to the 5090 folded oracle is diagnostic:
it includes backend differences as well as branch rounding, unlike the same-card ComfyUI P2 rounding-only
measurement (0.02974798 / 0.99955750 / 0.7421875).

`KREA_REGIONAL_MODE=routed` selects the two patched seed-7 oracles. `KREA_COMPARE_OUT` saves side-by-side
frames, golden on the left. `KREA_REGIONAL_CASE=k2-lf1-s7` with `KREA_REGIONAL_MODE=profile` (routing off)
or `profile-routed` (routing on) runs a cold and a warm request in one process without image writes,
suitable for two outer repetitions of `profile_mem.py`.

With routing **off**, the 4070 Ti SUPER passed all four deployed oracles (12 teacher-forced steps each):

| Case | Worst relative L2 / min cosine / max abs | Final RGB PSNR / SSIM | ComfyUI exact execution |
| --- | --- | --- | --- |
| LF1 s7 | 0.04561444 / 0.99895953 / 1.0234375 | 20.96 dB / 0.79022 | 139.45 s |
| LF2b s7 | 0.04070737 / 0.99917384 / 0.671875 | 25.90 dB / 0.90274 | 141.89 s |
| LF1 s23 | 0.04706589 / 0.99889398 / 0.90112305 | 23.62 dB / 0.86528 | 141.19 s |
| LF2b s23 | 0.03932294 / 0.99922669 / 0.78320312 | 23.87 dB / 0.82397 | 127.10 s |

ComfyUI times are `execution_start` to `execution_success` from the four exact histories, not paired warm
measurements. The native LF1 s7 step 0 vs the 5090 folded velocity measured 0.03216274 / 0.99948265 / 0.71875
on the 4070 and 0.03333814 / 0.99944451 / 0.640625 on the 5090.

With routing **off**, the 5090 also passed all four deployed oracles:

| Case | Worst relative L2 / min cosine / max abs | Final RGB PSNR / SSIM |
| --- | --- | --- |
| LF1 s7 | 0.04712597 / 0.99888986 / 1.015625 | 24.01 dB / 0.83647 |
| LF2b s7 | 0.04465698 / 0.99901016 / 0.66796875 | 26.80 dB / 0.91107 |
| LF1 s23 | 0.04333720 / 0.99906160 / 0.796875 | 24.53 dB / 0.88869 |
| LF2b s23 | 0.03770407 / 0.99928990 / 0.853515625 | 26.50 dB / 0.87782 |

The side-by-sides (`/data/fast/tela/krea-compare/stage2/{4070,5090}/parity/`) retain the framing, pose, and
lighting direction; small differences remain in faces and background detail.

With routing **on**, the 5090 passed both patched oracles:

| Case | Worst relative L2 / min cosine / max abs | Final RGB PSNR / SSIM |
| --- | --- | --- |
| LF1 s7 | 0.06029266 / 0.99818106 / 1.40625 | 20.63 dB / 0.78038 |
| LF2b s7 | 0.04191071 / 0.99912485 / 1.4921875 | 29.09 dB / 0.94307 |

The 5090 H3 CUDA-graph check was bit-exact at CFG 1 and 2 for INT8, BF16 and W4A8. The INT8/INT8 canonical
Cara Bed Whisper smoke rendered 736×1312, 73 frames and audio before and after the change, with cold prompt
caches on both sides. It is not a bit-exact end-to-end oracle: decoded video and audio hashes also differ
between cold runs of the same baseline binary. Decoded video SSIM was 0.8874 before/after vs 0.8542 between
those two baseline runs; the one-second comparison retained the same framing and lighting.

The final CLI and isolated async `/v1/images/edits` returned byte-identical 2016×1152 PNGs for LF1 seed 7.
Full K1 on the 5090 was byte-identical to the Stage 1 BF16-text PNG, and both K1 rest-pass oracle sizes passed.

Under the 24 GiB host cap, the final 4070 LF1 seed-7 profile took 117.83/94.08 s and 101.40/93.54 s cold/warm.
Peak PID VRAM was 13,934 MiB; peak RSS was 18,417 MiB. Cold and warm RGB8 matched exactly in each process,
with zero writes and no orphans. The strict whole-card VRAM check did not pass: +0.4 MiB in repetition 1 and
0.0 MiB in repetition 2. Two earlier profiles also had one zero and one +0.5 MiB reading on this display-attached
card. A control using the same leased 4070, container, RAM cap and unmodified profiler, but only a 45 s host wait
and no CUDA workload, measured +0.5 and +0.1 MiB in two of five repetitions with 0 MiB peak PID VRAM. The control
reproduces the sensor variation without tela; the 0.0 MiB whole-card threshold was not changed. ComfyUI's LF1
seed-7 exact history is 139.45 s, without a controlled warm repeat.

The same 24 GiB LF1 seed-7 profile passed the strict zero-write, zero-residual gate in both repetitions on the
non-display 5090, at 18,794 MiB peak PID VRAM and 18,514 MiB peak RSS. This corroborates the leak check without
replacing the 4070 timings or changing its nonzero whole-card readings.

A separate routing-on profile used the same 4070, LF1 seed 7 and 24 GiB cap. Each process returned exactly
matching cold/warm RGB8. Both repeats had zero disk writes and zero orphans.

| Repeat | Cold / warm | Peak PID VRAM | Peak RSS | Whole-card residual |
| --- | --- | --- | --- | --- |
| 1 (PID 2317409) | 120.826 / 111.288 s | 13,934 MiB | 18,419.73 MB | 0.00 MiB |
| 2 (PID 2342717) | 118.753 / 111.344 s | 13,934 MiB | 18,426.19 MB | +0.10 MiB |

The before/after NVML process lists were identical in both repeats: PID 4058 `herdr-app` 157 MiB, PID 10720
`sunshine` 215 MiB, and PID 2312097 `python` 210 MiB. Neither tela PID remained. Against routing off, peak
PID VRAM was unchanged, peak RSS rose by about 9 MB, and both warm renders were slower. The strict whole-card
check still failed in repeat 2; the +0.10 MiB reading also occurred in the no-CUDA control above. The limit
remains 0.0 MiB. The profile checks resource usage and repeatability, not routed-oracle parity on this card.

The regional RoPE L0 test passed synccheck and racecheck, and the changed CUDA object's hot-spill report was
unchanged at zero. The full sanitizer run timed out in `test_kernels_attn_reblock_large` racecheck, after the Krea
check passed. CPU and L0 runs each had the two known failures (CPU O_DIRECT page cache; L0 heap O_DIRECT and
sm_120 FP4). Strict style/perf lint and the final CLI/Krea CPU selection passed.

Not flipped in gen yet: regional and face pass flip together (lease cost, below).

### Stage 3. Face pass, masks supplied

Crop and resamplers (D11), the edit patch with fit and `beside`, `ref_boost`, grounded encode with two images,
partial denoise and initial latent (D5), colour match, sequential composite. Inputs: the keyframe, and per
character box, `up_w/up_h`, soft mask, reference, LoRA, denoise, slot. gen-comfy gains an export graph that saves
`BobmsFaceMasks`' boxes and soft masks losslessly (float safetensors), as golden input only: gen flips the face
pass after stage 4 and never passes masks to tela. Gate: per-crop and mask-boundary parity on the stage-2 keyframes, both mask
modes, zero-denoise slots, whole-frame PSNR.

#### Host and image components

The crop, fit, position layout, colour transfer, paste, and slot plan are host-only. They run once per active
character on the original 2016×1152 RGB8 keyframe and on crop images (up to 2 MP at the upscale cap), not per
DiT step. The APIs add no CUDA launches, scratch, or transfers. Stage 1's VAE and D5's partial sampler remain
separate, as do D11's `regional::cover` and the two grounding resizers.

- `face::geometry` takes a raw `(x0, y0, x1, y1)` detection. It clamps before snapping crop extents, retains the
  unsnapped origin, and can shrink an oversized crop to meet the cap. The rectangular `regional::crop` overload
  uses the same RGB row copy as the Stage 2 side crop.
- `media::resize_lanczos` reuses the VAE fit primitive's 22-bit Pillow weights and pass order. Upscale and
  resize-back take packed RGB8. `edit::fit` takes unit-range float RGB and returns the source crop and fitted
  pixels for VAE encode. Within the 8% band it crops to fill the target; outside it snaps the fit-inside size to
  /16 and crops the source to that snapped grid before resizing. Torch's AVX2 cubic filter fuses the polynomial,
  separately rounds products in complete groups of four taps after the first, then uses FMA for the remaining
  taps. Clipping is after both axes. `edit::layout` gives exclusive row ranges and row-major
  `(frame, y, x)` IDs for `[text | source | reference | target]`. The reference keeps its fractional vertical
  offset when placed beside the target.
- `face::reinhard` uses KJNodes' full-strength match, including the zero-channel substitution, the published LMS
  matrices, population standard deviations and the final clamp. The native math is FP32; color-matcher 0.6.0's
  NumPy internals are FP64 before KJNodes returns float32. `face::paste` accepts that float crop and a crop-local
  soft mask. It replaces the destination rectangle in place: preserve float between slots and truncate to RGB8
  only for the final image. `face::plan` walks gen's left-to-right input slots; a zero denoise does not change
  the next seed (`7 + slot`) or reference binding, and an empty plan schedules no render.

[`dump_krea_face.py`](../../native/tests/cpu/dump_krea_face.py) extracts and runs the deployed node definitions
and packages the pixel oracles. ComfyUI's resize and composite sources match the pinned `4ff9e843` checkout.
Regenerate the small checked-in CPU fixture from the repository root on vert:

```bash
tela-build-slot docker exec -i -e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/comfyui \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 bobms-comfyui /opt/venv/bin/python - \
  < native/tests/cpu/dump_krea_face.py > native/tests/cpu/krea_face.safetensors
```

For a Stage 2 keyframe oracle, use the same `docker exec` options with
`/opt/venv/bin/python -c "$(<native/tests/cpu/dump_krea_face.py)" --golden - < path/to/exact/render.png`.
Pass the resulting safetensors paths to `test_krea_face` for replay. The Stage 2 cases use crop windows and
synthetic edits/masks on the real pixels; they do not measure the face detector or the sampler. Compare the
paste against the same float matched crop to isolate compositor rounding from colour-transfer rounding.

Vert parity used Pillow 13.0.0, torch 2.14.1+cu130 on CPU and color-matcher 0.6.0. Six synthetic crops and eight
windows on LF1/LF2b Stage 2 keyframes at seeds 7 and 23 passed:

| Component | Result |
|---|---|
| Detection geometry and RGB crop | Exact crop coordinates, upscale sizes and RGB8 slice |
| Lanczos | Bit-exact RGB8 in both directions, including vertical-first reduction |
| Fit and layout | Exact crop and /16 size, FP32 fitted pixels, row ranges and fractional positions |
| Reinhard | Max absolute error `1.54972076e-6` synthetic, `1.37090683e-6` on Stage 2 windows |
| Soft composite | Exact RGB8 at each paste; overlapping masks replay in slot order |
| Slot plan | Original slot, reference and `7 + slot` seed preserved; all-zero plans are empty |

#### Native positioned render and replay

The face patch encodes the upscaled crop and original character reference together at 768. The crop's first
raw VAE encode initializes the 12-step partial Euler sampler. Fit separately prepares both images in pixel
space, then VAE-encodes each on its own grid for the two DiT references. DiT projects both grids separately,
then uses a single joint sequence. It uploads an explicit fractional RoPE table once per crop and applies
BF16-rounded `log(0.5)` only to last-reference keys for target queries. Scene and regional renders retain their
integer RoPE preparation and do not allocate a key-bias buffer.

The supplied-mask path takes a completed keyframe. Each active crop reads the original keyframe as its
palette and source; only the paste destination is cumulative. The float-mask test seam preserves the oracle
weights without conversion to an eight-bit mask. Detection is still Stage 4 work. The face pass uses fixed
K4 seeds (`7 + slot`) and character LoRA scale `0.7`; keyframe seeds are independent.

[`test_krea_face_render`](../../native/tests/l1/krea_face_render.cpp) reads the frozen Stage 3 manifests and
both mask modes. Its replay compares the two reference position grids exactly, then fixes the DiT inputs,
context, and normalized references and gates each velocity on the per-step relative L2 and cosine envelope in
`bars/face-forward-envelope.json`. It reports max absolute error and misses against
`bars/face-forward-spread.json` without gating on either. A replay at fixed target inputs verifies that changing
the sampler's initial latent does not affect the aligned reference.
Free-running checks cover the whole frame, crop, and fractional mask boundary against the SHA-256-pinned
`bars/face-image-v2.json`, with untouched pixels required to match the input exactly. The test reports each
v2 floor and its `set_by`, and reports misses against `bars/face-image.json` (v1) without gating on it.
`KREA_FACE_MODE=measure` and `replay-measure` report metrics without a bar; neither is acceptance. The
`krea_face` CPU test goes through the edit dispatch and requires unchanged RGB8 and no model load or sampler
steps when both slots are disabled; `--zero-frame` replays that check on a supplied keyframe.

The host checks above do not establish Stage 3 parity. End-to-end acceptance requires both mask modes on
both GPUs against the frozen forward and image bars.

#### Acceptance status

Accepted: all 16 fixed-input forward runs and all 16 free-running v2 image runs passed. All 16 preserved
unmasked RGB8 exactly. The v1 diagnostic still misses on two runs. The forward envelope and image v1 are
from [gen-comfy `c71587f`](https://github.com/bob-ms/gen-comfy/commit/c71587fbb0dd099e0d03a24b303141d7e41e825a).

| Bar | SHA-256 |
|---|---|
| `face-forward-envelope.json` | `7990f2dbe0724e0d2bf7130db368ea19f1ca9f4e3e1595f7b323613ff8f77d6d` |
| `face-image.json` | `50c914b0205dfbe1357688b16424c9efe53b409b79c15901a5b945837f9a5093` |
| `face-image-v2.json` | `c35a5c9c14b99566a125f43e9dc4b136067e4e73be8603f7e52bf99068984133` |

PSNR and v2 `set_by` are listed in frame / crop / fractional mask boundary order. The face-pass times are
crop to paste after fixed-input replay in the same process; the VRAM figures are sampled peak process usage
across the complete parity run. The fresh-process timings below are a separate measurement.

| Case | Mask | 4070 PSNR (dB) | 5090 PSNR (dB) | Image v2 `set_by` | Face wall s (4070 / 5090) | Peak VRAM MiB (4070 / 5090) |
|---|---|---|---|---|---:|---:|
| LF1 s7 | parse | 65.50 / 49.10 / 50.64 | 65.13 / 48.73 / 51.23 | P1xP5 / P1xP5 / P2 | 80.50 / 49.10 | 13822 / 17434 |
| LF1 s7 | ellipse | 67.10 / 50.71 / 49.27 | 66.44 / 50.05 / 48.60 | P1xP5 / P1xP5 / P1xP5 | 79.53 / 48.84 | 13870 / 17434 |
| LF1 s23 | parse | 63.57 / 47.76 / 50.85 | 65.74 / 49.92 / 51.36 | P1xP5 / P1xP5 / P2 | 80.91 / 49.45 | 13894 / 17458 |
| LF1 s23 | ellipse | 65.55 / 49.74 / 47.66 | 67.63 / 51.82 / 50.00 | P1xP5 / P1xP5 / P1xP5 | 80.97 / 49.09 | 13846 / 17458 |
| LF2b s7 | parse | 66.42 / 53.06 / 50.98 | 66.58 / 53.21 / 50.93 | P1 / P1 / P1xP5 | 83.31 / 50.49 | 13868 / 17480 |
| LF2b s7 | ellipse | 67.65 / 54.28 / 53.60 | 67.98 / 54.61 / 54.01 | P1 / P1 / P1xP5 | 83.20 / 50.37 | 13868 / 17480 |
| LF2b s23 | parse | 65.86 / 52.50 / 52.91 | 65.44 / 52.07 / 52.52 | P1 / P1 / P1 | 83.15 / 50.78 | 13868 / 17480 |
| LF2b s23 | ellipse | 67.34 / 53.97 / 52.87 | 67.15 / 53.78 / 52.32 | P1 / P1 / P1 | 83.14 / 50.93 | 13868 / 17480 |

[gen-comfy `e513afe`](https://github.com/bob-ms/gen-comfy/commit/e513afe526dc4efe558075128a869142f03609a7)
adds the same P1xP5 oracle comparison as the forward envelope: eager 5090 vs the exact 4070 oracle. Image v2
uses the per-metric minimum across P1, P2, P5 and P1xP5. P1xP5 sets 12 of 24 PSNR floors and lowers LF1 floors
by up to 5.8 dB. The two v1 misses were frame and crop only; the boundary passed and its floor did not change.
Image v2 was introduced after the two 0.2–0.5 dB LF1 parse misses against v1 and frozen before the re-gate using
only the forward envelope's oracle runs (P1, P2, P5 and P1xP5), not fitted to native outputs.
That oracle set is the image acceptance rule from Stage 4 onward.

| Former miss | v1 floor (dB) | v2 floor (dB) | v2 `set_by` |
|---|---|---|---|
| LF1 s7 parse, 5090 | 65.34588 / 48.94948 / 48.33868 | 59.54822 / 43.15182 / 48.33868 | P1xP5 / P1xP5 / P2 |
| LF1 s23 parse, 4070 | 64.10245 / 48.29119 / 48.65989 | 62.70588 / 46.89462 / 48.65989 | P1xP5 / P1xP5 / P2 |

LF1 s7 step 2 on both cards and both masks passed only with `set_by.relative_l2 = P1xP5` and
`set_by.cosine = P1xP5` (the eager 5090 oracle vs the exact 4070 teacher). The per-step limits were
0.0181644323 and 0.999836263; the observed pairs were 0.0165464585 / 0.999863669 on the 4070 and
0.0167074935 / 0.999862738 on the 5090. P2 is diagnostic only. No block trace was needed.

All four Stage 2 keyframes passed the native zero-denoise dispatch check. The input RGB8 is unchanged and
there is no model load or sampler step. The oracle's all-zero RGB8 hashes and the exact/twin/dump RGB8
hashes agree for all four cases. Strict style and perf lint passed, as did Krea kernel synccheck and racecheck
on both cards. The changed Krea DiT object has no hot spills; the full object scan reports 23 outside
that object. CPU tests passed 63/65 in `tela-krea-d4-checks:cuda12.8.1`. The two O_DIRECT cold-page-cache
failures, `concurrency` and `spill_file_lifecycle_and_stale_sweep`, also reproduced on unchanged `main`
(`d442cb6`) in that container. They are known pre-existing failures and do not block Stage 3. Both Stage 2
scene sizes and all four regional cases passed on the 4070. LF1 seed-7 regional also passed on the 5090.

#### Baseline measurements before forward diagnosis

The forward measurements are `max relative L2 / min cosine / max absolute error` across all 12 steps.
The modes give identical teacher-forced results for each case and card; the mask affects compositing, not
these forwards.

| Case | Masks | 4070 Ti SUPER | 5090 | Original spread (diagnostic) |
|---|---|---|---|---|
| LF1 s7 | parse and ellipse | 0.01923201 / 0.99981819 / 0.621094 | 0.01823299 / 0.99983525 / 0.648438 | Fail on both |
| LF1 s23 | parse and ellipse | 0.01567374 / 0.99987716 / 0.609375 | 0.01587584 / 0.99987397 / 0.955078 | Pass |
| LF2b s7 | parse and ellipse | 0.02179790 / 0.99976244 / 0.796875 | 0.02223595 / 0.99975302 / 0.736572 | Pass |
| LF2b s23 | parse and ellipse | 0.02182128 / 0.99976245 / 0.718750 | 0.02176375 / 0.99976371 / 0.806641 | Pass |

Only LF1 seed 7, step 2 exceeded the relative-L2/cosine gate. Its bar is `0.0160386647 / 0.999872224`;
the 4070 Ti SUPER measured `0.0165464585 / 0.999863669` and the 5090 `0.0167074935 / 0.999862738`.
On the same step observed max abs was `0.3984375` and `0.43359375`, respectively, vs oracle spread `0.391601562`.

With the same fixed inputs, ComfyUI eager on the 5090 against the exact 4070 oracle measured
`0.0181644323 / 0.999836263 / 0.48046875` in both modes at step 2. This exceeds the frozen gate, which
combines eager 5090 vs CUDA 5090 (P1) and CUDA 5090 vs CUDA 4070 (P5), but does not include eager 5090 vs
CUDA 4070, the reference used for native. Across the full set, that oracle-only comparison exceeds the
relative-L2 or cosine limit in 40 of 96 rows. The native fractional RoPE, uploaded BF16-rounded log-bias
vector and step-2 BF16 timestep embedding each matched the pinned oracle calculation exactly on the 5090.
The approved acceptance envelope includes that missing oracle comparison. No threshold uses native outputs.

All 16 free-running measurements preserved unmasked RGB8 exactly. Oracle times are Mercy's exact-run
crop-to-paste times on the 4070 Ti SUPER, not whole-prompt times. Native times are crop-to-paste in fresh
processes, including lazy setup; no paired warm measurements. Peak values are NVML process VRAM and
process high-water RSS, in MiB. PSNR is `frame / crop / fractional mask boundary`, in dB.

| Case | Mask | Oracle s | Native s (4070 / 5090) | Peak VRAM (4070 / 5090) | Peak RSS (4070 / 5090) | 4070 PSNR | 5090 PSNR |
|---|---|---:|---:|---:|---:|---|---|
| LF1 s7 | parse | 139.4 | 97.50 / 55.40 | 13822 / 17434 | 23871 / 23995 | 65.50 / 49.10 / 50.64 | 65.13 / 48.73 / 51.23 |
| LF1 s7 | ellipse | 139.0 | 86.92 / 53.30 | 13870 / 17434 | 23871 / 23993 | 67.10 / 50.71 / 49.27 | 66.44 / 50.05 / 48.60 |
| LF1 s23 | parse | 112.2 | 92.60 / 58.11 | 13846 / 17458 | 23896 / 24010 | 63.57 / 47.76 / 50.85 | 65.74 / 49.92 / 51.36 |
| LF1 s23 | ellipse | 116.0 | 92.03 / 56.56 | 13846 / 17458 | 23895 / 24010 | 65.55 / 49.74 / 47.66 | 67.63 / 51.82 / 50.00 |
| LF2b s7 | parse | 132.4 | 91.24 / 55.76 | 13918 / 17480 | 23899 / 23972 | 66.42 / 53.06 / 50.98 | 66.58 / 53.21 / 50.93 |
| LF2b s7 | ellipse | 116.6 | 89.60 / 58.16 | 13868 / 17480 | 23897 / 23974 | 67.65 / 54.28 / 53.60 | 67.98 / 54.61 / 54.01 |
| LF2b s23 | parse | 114.9 | 89.42 / 54.84 | 13918 / 17480 | 23899 / 23972 | 65.86 / 52.50 / 52.91 | 65.44 / 52.07 / 52.52 |
| LF2b s23 | ellipse | 115.1 | 89.66 / 56.99 | 13868 / 17480 | 23897 / 23972 | 67.34 / 53.97 / 52.87 | 67.15 / 53.78 / 52.32 |

### Stage 4. Face masks (D10)

When an active character has no supplied mask and crop, the native face pass uses `parse`, the gen default.
The models run one at a time: detect faces, segment people, then parse the selected crops. Supplied masks
remain supported, and an all-zero denoise request does not look for faces or load weights.

Convert the pinned ComfyUI checkpoints offline with `python3 tools/convert_facemask.py <comfy-models> "$TELA_MODELS/facemask"`
using `ultralytics` 8.4.192, `torch` 2.14.1 and `safetensors` 0.8.0. The converter checks the checkpoint and
config digests before loading the `.pt` files. Tela reads only the three converted `.safetensors` files.

Acceptance uses `$H3_DATA/goldens/krea/stage4/`: the four Stage 3 keyframes, twenty library keyframes (ten
one-face and ten two-face), and gen-comfy's `two-faces` CPU fixture, in both modes. `cpu/run.json` supplies the
reference boxes, geometry, masks and exact count errors. `bars/face-masks.json` (SHA-256
`fa36545af43595e19e31647231780cc08e150213b183b3a364f4a2a8f0f803b7`) supplies the minimum box and mask IoU
and maximum soft-mask L1. The gates use the full numeric limits; crop and upscale dimensions must match
exactly. At `733d9ca`, replay the CPU intermediates with `test_krea_face_masks`; run live inference for an
individual case with `test_krea_face_masks --native <case> <parse|ellipse|mismatch>` on the leased card.

The native face pass also runs one Stage 3 case on each card (`KREA_FACE_MODE=native` with `KREA_FACE_CASE`
set). Gate its image on the unchanged `face-image-v2.json`: only the P1, P2, P5 and P1xP5 oracle runs
set image limits from Stage 4 onward.

#### Acceptance measurements

The CPU replay passed all 80 mask slots and both count errors. Three additional byte-for-byte fixtures
exercise the SegFormer processor resize (downsample, upsample and mixed-axis resize). Horizontal-then-vertical
resampling with Torchvision's per-axis coefficient precision fixes the M4KO parse miss without changing
any bar. The CPU suite passed 64/66 with only the two documented O_DIRECT cold-page-cache failures.

Strict style and performance lint passed. The face-mask CUDA object has zero spills on sm_89 and sm_120.
The full strict spill scan reports the same 23 hot-spill rows as the identical build of baseline `f0a7545`;
none is in a changed object. The face-mask kernel tests and H3 CUDA graph checks passed on both cards
(`max_abs_diff=0` for the graph checks).

| Card | Mask slots / exact count errors | Min box / mask IoU | Max soft L1 | Median ellipse / parse ms | Peak ellipse / parse MiB |
|---|---|---|---|---|---|
| 5090 | 80/80, 2/2 | 0.999997801 / 1.0 | 2.20e-8 | 532.8 / 701.7 | 810 / 1364 |
| 4070 | 80/80, 2/2 | 0.999998380 / 1.0 | 2.20e-8 | 548.6 / 855.8 | 522 / 1076 |

Mask medians span the 25 inputs in each mode, not repeated trials of one shape. Peaks are NVML process VRAM.
Mask profile residual VRAM was 0 MiB on the 5090 and at most 1 MiB on the 4070. Slate was not run.
The 5090 LF1 seed-7 native parse image passed both profile repetitions at 65.12814 / 48.73175 / 51.22601 dB
(frame / crop / fractional boundary), 66.15 / 62.64 s cold / warm and 17,434 MiB peak process VRAM.
Warm SSD writes and residual GPU VRAM were zero at the profiler's reporting precision.
The 4070 LF1 seed-7 native parse image passed both repetitions after rebasing onto `9d1d4d0`, at
65.49678 / 49.10039 / 50.63559 dB, 115.67 / 104.36 s cold / warm, and 13,822 MiB peak process VRAM.
Warm SSD writes and residual GPU VRAM were both 0. The focused face-mask, Krea LoRA and serving CPU tests
also passed after the rebase.

The full 5090 L0 run passed 42 of 44. On exact base `f0a7545`, the same container and card reproduced
`heap_fold_spill_under_cgroup` (O_DIRECT page cache) and `kernels_gqa_flash` (Blackwell FP4 oracle error
0.008221 versus the 0.008000 limit). The full 5090 sanitizer run passed 24 of 27 entries. Two failed
with the same Blackwell NVFP4 LoRA hazards as exact base (six warnings in `head_group_attn`, four in
`kernels_linear_nvfp4`); `kernels_attn_reblock_large --fast` racecheck timed out on both builds within
separate bounded leases. These five outcomes are accepted as pre-existing 5090 baseline results, not
Stage 4 regressions.

The 4070 L0 run passed 41 of 44. `heap_fold_spill_under_cgroup` hit the same cache assertion as on the
5090. Paired 4070 replays on exact base `f0a7545` and Stage 4 failed identically: `nn_primitives`
GELU/SiLU FP64 oracle relative L2 was 0.632149, and `vae_dec_attn` BF16 coherent-V at S=4096 failed
against the FP64 oracle. Both are accepted baseline failures.

Native masks match the frozen gen-comfy `ccb660b` oracle, including `fc5ab05`'s background passer-by rule.

#### Stage 4b. Native detection with character regions

The new oracle pins gen-comfy `50b4400` at `$H3_DATA/goldens/krea/stage4b/`, leaving Stage 4 untouched.
It retains the 25 source images. It adds one-face inputs called with two expected characters, a rainy
bus stop with a passer-by, three foreground faces selected in reverse region order, and the Mercy + b3rt0
production keyframe from the likeness investigation. CPU replay gates continuous box identity, exact
crop and upscale dimensions, exact absent slots and extra counts, verbatim count errors, and the full
precision mask bars from `bars/face-masks.json`. `test_krea_face_masks --native <case> <parse|ellipse> [<call>]`
runs the detector and mask models on the leased card; the omitted call defaults to `legacy`.

The 28 inputs ran 218 oracle calls across the two mask modes on both CPU and 5090: no expectation or
structural mismatches. The new bars file SHA-256 is
`2b70603ae8bcd1e64916db6d6a1d15bd428895abb3c701b08168dafe5bb706a6`. The acceptance limits are
box IoU ≥ 0.9998631614118187, mask IoU ≥ 0.999608451643778, and soft-mask L1 ≤ 0.0001945352560313499.

| Run | Filled slots / null slots / exact count errors | Minimum box / mask IoU | Maximum soft-mask L1 |
|---|---|---|---|
| CPU replay | 272/272, 40/40, 48/48 | exact / 1.0 | 7.96286235e-8 |
| RTX 5090 | 272/272, 40/40, 48/48 | 0.999997800983 / 1.0 | 7.98132236e-8 |
| RTX 4070 | 272/272, 40/40, 48/48 | 0.999998380058 / 1.0 | 7.98132236e-8 |

All crop and upscale dimensions and extra counts matched. CPU replay also refused both malformed-region
calls before detection. The production keyframe now has zero pixels claimed by both masks, down from
61,936 pixels at alpha ≥ 0.5 before exclusivity. The two-run native parse profile for that keyframe peaked
at 1,364 MiB on the 5090 and 1,076 MiB on the 4070, with zero warm SSD writes and residual VRAM on both.
The face-mask CUDA primitives passed both sanitizers on both cards. Strict style and performance lint
passed. The strict full-build spill scan found the same 23 existing hot entries and none in facemask.
The full CPU suite passed 64/66. Baseline `733d9ca` reproduced the two `O_DIRECT` failures in
`concurrency` and `spill_file_lifecycle_and_stale_sweep`.

Tela's [face-pass contract](../cli.md#face-pass-http) accepts native `face_masks` options without removing
supplied masks. The completed response reports `faceCount`, `faceSlots`, and `extraFaces` from that job's
render result. There is no Comfy node output cache to replay stale counts from (`383b37e`); absent
metadata stays absent on requests without native detection. Gen should send the existing recipe's mask
settings, regions and `allowFewer` in `face_masks` instead of calling the sidecar, and read the counts
and slots from the completed async job before fetching its content. This stage does not change gen's
backend defaults, infra pins, or the running tenants.

## Likeness investigation 2026-12-10

On the 4070, the same [production keyframe](https://gen.bob.ms/image/C9An7ulhwqu6PpsOhYA3T) gave
visually matching [native](https://gen.bob.ms/image/QdbcYqWKi4BuyQL6GjdlH) and
[ComfyUI](https://gen.bob.ms/image/0KMXF2t3hDD7y4CKNwhmC) face passes. The mean per-pixel maximum RGB
channel delta was 0.14/255 overall, 0.93 in Mercy-only mask core and 1.20 in b3rt0-only mask core.
This pair did not reproduce a native-only likeness loss. Stage 3 tested one active face with float
masks on landscape regional keyframes; it did not cover two active, overlapping paste masks at
effective strength 0.7, 1584×2816 portrait, 8-bit sidecar masks, or the live b3rt0 reference.

Native matches gen's ComfyUI face-pass recipe: 12 Euler/simple steps, CFG 1, `exp(1.15)` shift, seed
`7 + slot`, denoise 0.75, character strength `1.0 × 0.7`, identity-edit LoRA 0.68, stock Qwen3-VL 4B
(native BF16 conversion of the Comfy FP8 checkpoint), and two fitted grounded inputs at 768 px (target
aligned, identity reference on the right with boost 0.5). Both paths use Lanczos up and down and full
Reinhard colour matching. Neither uses refpacks or ReDiverse in face pass. Native's BF16 adapter
branches and ComfyUI's fold/requantise are numerically different, but the finished pair does not
implicate that difference in the likeness complaint.

Native bound all production adapter tensors: Mercy 512/512, b3rt0 v10 768/768, Realism V2 768/768,
ReDiverse 432/432 and identity-edit 512/512. Krea now rejects partial binds ([`e3c48e9`](https://github.com/bob-ms/tela/commit/e3c48e9),
tested red then green); it does not change weights or fix likeness on these checkpoints.

The pinned CPU sidecar reproduced a shared `BobmsFaceMasks` defect: one person segment covered 4.28%
of Mercy's face box and 96.68% of b3rt0's, yet both slots claimed it. With no neighbour excluded, the
b3rt0 paste covered Mercy's eye, nose and mouth; 61,936 pixels had alpha ≥ 0.5 in both masks.
[gen-comfy `50b4400`](https://github.com/bob-ms/gen-comfy/commit/50b4400) makes the masks exclusive;
infra rolls that node version into the native sidecar through its pin. The seeded Mercy prompt fix is
in [gen `4a41ea4`](https://github.com/bob-ms/gen/commit/4a41ea4); face-pass strength remains a gen S16 lever.
No backend default was changed by this investigation.

## The 4070 tenant (bob-ms/infra)

- `tela-4070` beside `tela-5090`: the same image (built from the fork's main, which both run), the `engine.py`
  wrapper with `/readyz` as its ready signal, device `GPU-e01cc64f-3b1e-c7be-2d33-559ba98c1f05`, mounts
  `/data/fast/comfyui/models:/comfyui-models:ro` (including the unconverted `vae/qwen_image_vae.safetensors`)
  and the converted TE, outputs under ComfyUI's output folder,
  `--allow-local-paths` (no Caddy route), a `mem_limit` from the stage-0 budget, and a compose healthcheck that
  probes the wrapper, with `bobms.health.window` per infra's rules.
- The image is built on vert and tagged with the fork commit (`pull_policy: never`), as `tela-5090` is today:
  an exception to infra's `ghcr.io/bob-ms/<repo>` rule, recorded in the service file, until tela gets a CI image
  build.
- gpu-lease: a `Tela` tenant for `tela-4070` registered in `gpu-lease/app.py` `build_cards` (the 4070 card,
  `app.py:53-61`), priority 40, not preemptible, stopped on eviction after its in-flight jobs; README row.
- Released with infra's `bin/deploy`, live when m3 has succeeded too.

### Tenant images, 2026-12-10

`tela-5090` runs `bobms-tela:0892fe0` (infra `5661c609`, vert 13:13Z), the Stage 3 image, promoted from
`46b420a`. `tela-4070` runs `bobms-tela:f0a7545` with `mem_limit` 28g (infra `7bf9df6a`, `114ad876`).
Gen's Krea default stays ComfyUI (infra `48f57e1a`) until Rob approves native, and `KREA_NATIVE_5090` stays off.

The 5090 H3 parity check between `46b420a` and `0892fe0` found no regression. FFmpeg video PSNR over matched
73-frame clips, given as old/old, new/new and old/new:

| Case | old/old | new/new | old/new (mean) |
|---|---|---|---|
| Gen repro, 3+3 repeats | 37.92–41.36 (39.17) | 37.75–41.38 (39.08) | 36.05–40.82 (39.12) |
| Canonical 1489 Crush | 29.39 | 29.05 | 27.98–28.91 (28.37) |
| Canonical 1490 Night Car | 34.72 | 34.62 | 34.90–35.33 (35.11) |
| Canonical 42 Cara | 31.26 | 31.51 | 31.67–32.74 (32.16) |

No `native/src/models/h3` file changed between the two commits. Crush's cross pairs fall slightly below its
two within-build points. With two runs a side that is inconclusive, and the other two scenes run higher across builds.
The clips are in gen under `lab/h3-parity`.

## gen moves (bob-ms/gen)

- **Lease cost decides the order.** A grant evicts every other resident tenant (`gpu-lease/lease.py:510-556`), tela
  is stopped only on eviction, and the 4070 also runs resize, pose, edit, upscale and still on ComfyUI. So gen flips
  the scene alone after stage 1 (it is one step at the head of the chain), and regional plus face pass together
  after stage 4, never a step that would bounce the card between engines inside one keyframe. Stage 1 measures a
  swap and records its cost.
- **Client work, per move:** an engine instance per card with its URL, card and holder (today the lease card is
  hard-coded `5090`, `lease.ts:11, 24`, the holder in `worker.ts:295`, one `TELA_URL`); an image client for the
  D12 jobs; start and read branches for picture steps (non-video steps start only on ComfyUI,
  `run-pictures.ts:188-232`); output folder and instance label (`engine.ts:194-200`); LoRA-name mapping (gen's
  names have no extension, `rest.ts:361`); `instance` values allowed by the DB constraint
  (`023_video_agent_s1.ts:11`), migrated before a new value is written.
- **Compatibility:** the engine is resolved and stored at queue time, so rows keep their backend when a default
  flips; old queued and in-flight rows, rollback, and extending from an older keyframe are covered by tests
  before a flip. Sequenced after the video-agent plan's S1 tela-lease hardening, which edits the same files.

## Risks

- **R1. Drift through the sampler.** Component bars can pass while 9-12 steps drift. Per-step dumps localise it.
- **R2. 16 GB.** Decided in stage 0, not discovered in stage 1.
- **R3. Flash mask cost** on the unmasked path; L0 timing gate.
- **R4. vert's RAM** is already committed by the ComfyUI `mem_limit`s (`compose/services/comfyui.yml:114-119`);
  tela-4070's limit and its host-side LoRA buffers are in the stage-0 budget.
- **R5. Reference pixels.** gen's library refs may not be the scripts' files; goldens use gen's graph inputs.

## Hand-offs

Each gen move is sent to gen's video-agent session (vert.default.i35y2yrd2jqm) first, which routes it into gen,
so two sessions never edit `run-pictures.ts` at once. gen's S1 lease hardening is already on gen main.

## Open questions

- Q1. The sm_86 exemption ended. slate joined on 2026-12-10 (RTX 3080, 10 GiB VRAM, 13 GiB RAM). The first
  run used `df57a44`, CUDA 12.8.1 and an sm_86-only build. Rerun that runner's checkout with
  `hc run --bg --outlive-parent --name tela-slate-accept --on slate -- timeout 3600 /home/rob/tela-slate-acceptance/accept all`.
  The INT8 budget probe measured 9,652 MiB free after context, 6.63 GB/s pinned upload on PCIe 4.0 ×4, and
  226–228 INT8 TOPS; the probe's FP8 GEMM is unsupported on sm_86.

  - Style and perf lint passed. CPU: 60/62 passed, including registry and D6 `torch_randn`; the two O_DIRECT
    page-cache tests failed. L0: 39/43 passed, including Krea kernels and H3 CUDA graph at CFG 1 and 2
    (`max_abs_diff=0`). Two Blackwell-only tests were unsupported. The heap spill page-cache assertion failed.
    Full `kernels_norm` doesn't fit on slate: its three large BF16 buffers alone need 12.32 GiB;
    `--fast` passed both sanitizers. Overall synccheck/racecheck: 48 passed, four Blackwell-only invocations
    unsupported, zero hazards in the runs that completed. Strict spill scan failed with five pre-existing
    sm_86 hot records and six allowlisted cold records (none in Krea), separate from the vert counts.
  - The Wan 2.2 guard uses [frozen per-architecture goldens](../testing/wan22-bit-exact.md), checked byte for
    byte. The sm_86 golden was captured twice on slate from pre-port `9559d84`; all 12 tensors also matched
    `df57a44` on slate bit for bit. The existing sm_89 golden and its bar are unchanged. A missing
    architecture's golden fails the test.
  - D2 text taps passed: relative L2 / cosine / max abs were 0.005814 / 0.999983 / 1.37280 (BF16) and
    0.031237 / 0.999524 / 11.94641 (INT8), versus 0.038824 / 0.999256 / 13.51611. D3 VAE encode and all
    four decode cases passed against FP32; tiled decode was bit-identical to untiled. Encode relative L2 was
    0.003954 untiled and 0.003963 tiled against Comfy BF16's 0.005720. D5 replay was bit-exact across all four
    scenes, both passes and the seam.
  - D4 (both sizes), D7 (all ten cases, including b3rt0 and Mercy), Stage 1 rest and full K1 (both sizes),
    and the ten-request profile don't fit on slate. Host cgroup OOM happened before scoring; the profile died
    before its first request finished at 9,363 MB sampled RSS and 628 MiB sampled PID VRAM under a 9 GiB
    container cap. DiT stages all 28 blocks on the host (11.3 GiB for block storage alone, before scratch and
    LoRAs). The BF16 encoder already fell back to mmap. More host RAM or mmap-backed DiT staging is needed
    before judging these gates on the 3080. The DiT and RGB bars are unchanged; there are no slate RGB scores.
- Q2. Resolved for Stage 1: BF16 converted from the Comfy FP8 scene encoder is the default. INT8 ConvRot is opt-in.

## Review log

Revision 2 folds in the Opus and Sol reviews of revision 1: the oracle (txtfusion mean-mask LoRAs, LoKr alpha,
2.494 bias, partial denoise, ReDiverse seam, two TE files, noise rank, resamplers), D3 rewritten as a Wan 2.1
graph with a bit-exact 2.2 guard, D4's strict metadata reader, adjacent-pair RoPE and 16384-column path, D7/D8
fold-vs-branch and per-row LoKr scale, D9's two descriptors, D12 typed requests and async image jobs, the harness
twin graphs, outermost dump wrapper, fixture extractor and perturbation bars, the stage-0 VRAM budget, lease-aware
gen flips, gen's client and migration work, the tenant's registration and image exception, house-rule gates, and
the seed-0 bug. The reviewers' concern that the fork's serve policy would break gen's video requests is resolved
separately: the fork's `--allow-local-paths` now admits model-asset paths, and gen no longer sends `quant`.

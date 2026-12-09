# Native Krea 2 in tela

Status: draft for plan review, 2026-12-09. Owner: the bob-ms/tela fork. Consumer: bob-ms/gen's video agent
(`docs/plans/2026-12-09-video-agent.md` in bob-ms/gen, section A4).

## Why

gen makes every keyframe of a video with Krea 2 on ComfyUI: a concept frame (`generate` on `sickollie`), a
regional render that puts the characters into the scene (`regional`), and a face pass that re-renders each
face against its reference (`facepass`). Rob's rule: ComfyUI is for prototyping, and a workflow that is
understood moves to native code. Krea 2 is understood. This plan moves it into tela as a second model family,
`krea`, stage by stage, with ComfyUI as the oracle at every stage, and moves each gen step kind onto a
`tela serve` tenant on vert's 4070 as its stage passes.

What we gain: the same reasons tela won the video engine (bob-ms/book
`knowledge/concepts/bob-ms/tela-or-comfyui-video-engine-decision-2026-12-07.md`): a light container instead
of a node-pack zoo that needs both ComfyUI containers restarted, no workflow drift between repo and host, and
code agents can read.

## Non-goals

- The `krea2` generate path (cielbleu fp8 DiT, `er_sde`). tela has no FP8 weight path for a DiT and `er_sde`
  draws per-step noise from the CUDA RNG, which a port cannot match bit for bit. gen's keyframe pipeline uses
  Sick Ollie int8 only. Revisit after stage 4.
- The regional detailer (`Krea2RegionalDetailer`). gen runs regional with `DETAIL=0`.
- The `ref_*` photo-mold inputs of `Krea2RegionalMultiLoRAV12`. They are inert in gen's config (no region has
  an in-node ref photo, `v9.py:1518-1534`), so they are not ported. The port refuses them if set.
- Training, `tela quantize` for Krea, Windows. Krea builds and its CPU tests run on Windows CI as the rest of
  tela does, but nothing here is proved there.
- Upstreaming. The work is written to upstream cleanly (CODING_STYLE, gates, no bob-ms paths in code), but
  opening anything on sfumato-ai/tela needs Rob's word.

## The oracle: Krea 2 as ComfyUI runs it

All references are into the ComfyUI tree inside the `bobms-comfyui` image (`/comfyui/`) and the custom nodes
under `/data/fast/comfyui/custom_nodes/` on vert, read on 2026-12-09. These are the facts the port must
reproduce; a stage that finds one wrong corrects this section in the same commit.

### DiT (`comfy/ldm/krea2/model.py`, `SingleStreamDiT`)

- Detected by the key `txtfusion.projector.weight` (`comfy/model_detection.py:1077-1088`).
- Single-stream: one stack of 28 blocks over `[text ; image]` tokens. Width 6144, 48 query heads and 12 KV
  heads of 128 (GQA 4:1), SwiGLU hidden 16384, patch 2, 16 latent channels (`first` is Linear 64 -> 6144).
- Block (`model.py:169-218`): shared modulation `tvec = tproj(tmlp(t))` (36864 = 6 x 6144) plus a per-block
  `mod.lin` [6 x 6144], chunked into prescale, preshift, pregate, postscale, postshift, postgate.
  `x += pregate * Attn((1+prescale) * RMSNorm(x) + preshift)`;
  `x += postgate * MLP((1+postscale) * RMSNorm(x) + postshift)`. Gates are raw (no sigmoid).
- Attention (`model.py:62-106`): bias-free wq, wk, wv, wo and a per-token `gate` linear; per-head RMSNorm on
  q and k (eps 1e-5, weight as `1 + scale`) before RoPE; output `wo(attn * sigmoid(gate(x)))`; scale
  `128^-0.5`; no mask in t2i.
- RoPE (`model.py:249-252`, `comfy/ldm/flux/math.py:20-33`): three axes of 32, 48, 48 channels, theta 1000,
  rotation on consecutive channel pairs. Text tokens sit at (0,0,0), image token at (0, row, col) of the
  patch grid. Reference latents (edit) sit at axis-0 index 1, 2, ... (`model.py:317-327`).
- Timestep (`comfy/ldm/flux/layers.py:42-56`): 256-dim `[cos, sin]` of `1000 * sigma * exp(-ln(10000) k / 128)`;
  `tmlp` = Linear 256->6144 (+bias), GELU-tanh, Linear 6144->6144; `tproj` = GELU-tanh, Linear 6144->36864.
- Text fusion (`model.py:130-166`): the 12 tapped encoder layers per token form a length-12 sequence through
  2 layerwise blocks (20 heads of 128, SwiGLU 6912), a Linear 12->1 projector across layers, 2 refiner blocks
  over the token sequence, then RMSNorm(2560) -> Linear 2560->6144 -> GELU-tanh -> Linear 6144->6144.
- Head (`model.py:221-231`): `(scale, shift)` from the raw `tmlp` output plus `last.lin`, then
  `Linear 6144->64((1+scale) * RMSNorm(x) + shift)`.
- Output is the velocity: `x0 = x - sigma * v` (CONST, `comfy/model_sampling.py:90-92`).

### Sampling

- Flux model sampling with a constant `mu = 1.15` at every resolution (`comfy/supported_models.py:2033-2036`,
  `comfy/model_sampling.py:413-427`): `sigma(t) = e^mu / (e^mu + 1/t - 1)` over a 10000-entry table.
- gen's `sickollie` (bob-ms/gen `api/server/scenes/renderers.ts:231-272`): euler, `beta` scheduler (alpha =
  beta = 0.6), 9 steps, cfg 1, with the ReDiverse LoRA on step 1 only (SplitSigmas after step 1). Sigmas:
  1.0, 0.98459, 0.9488, 0.89258, 0.81154, 0.69854, 0.54565, 0.35007, 0.13529, 0.
- Regional and face pass: euler, `simple`, 12 steps, cfg 1.
- cfg 1 drops the negative, so every step is one forward.
- Initial noise (`comfy/sample.py:9-36`): `torch.manual_seed(seed); torch.randn([1,16,H/8,W/8],
  dtype=float32, device='cpu')`. Euler is deterministic after it.

### Text encoder (`comfy/text_encoders/krea2.py`, `qwen3vl.py`, `llama.py`)

- Qwen3-VL 4B (hidden 2560, 36 layers, ffn 9728, rope theta 5e6). Files on vert: `qwen3vl_4b_fp8_scaled`
  (regional and face pass) and `Huihui-Qwen3-VL-4B-Instruct-abliterated` (bf16 and fp8; gen's `krea2` path).
- Template: `<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity,
  text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n
  <|im_start|>assistant\n`. Everything through the second `<|im_start|>user\n` is dropped
  (`krea2.py:43-57`). No BOS, no padding, no truncation.
- Taps: the hidden state entering blocks 2, 5, 8, ..., 35 (12 taps, HF `hidden_states[i]`), without the final
  norm, stacked layer-major as (12, seq, 2560) (`krea2.py:17, 59-61`; `llama.py:1058-1062, 1108-1113`).
- Grounded encode (lbouaraba `comfyui-krea2edit/__init__.py:428-513`): a system text, then one
  `<|vision_start|><|image_pad|><|vision_end|>` per image before the prompt; each image capped at
  `grounding_px` on its long side by area downscale. Regional uses 1024, the face pass 768.

### VAE

`qwen_image_vae` is the Wan 2.1 VAE (`comfy/ldm/wan/vae.py:432`): dim 96, z 16, `dim_mult [1,2,4,4]`, x8
spatial, a single image as one frame. Pixels `2x - 1` in, `(x + 1) / 2` out. The 16 per-channel Wan 2.1
mean/std (`comfy/latent_formats.py:729-775`) are applied between the VAE and the DiT, not inside the VAE.
Encode returns the posterior mean.

### Weights

- Sick Ollie (`diffusion_models/Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors`, 13.1 GB,
  prefix `model.diffusion_model.`): 256 linears int8 with F32 `weight_scale` [rows,1], all
  `int8_tensorwise`, convrot, group 256, declared once in `__metadata__._quantization_metadata` rather than per
  layer (`.comfy_quant`). That is the W8A8 convrot format tela's int8 GEMM already runs for H3. BF16: `first`,
  `last.linear`, `tmlp`, `tproj`, `txtfusion.projector`, `txtmlp`, every `mod.lin`, norms and biases.
- LoRAs: native `diffusion_model.blocks.N.{attn,mlp}.*.lora_{A,B}` (ReDiverse, F32 rank 32) and kohya
  `networks.lora` (character LoRAs, rank 32, including the 4 txtfusion blocks); b3rt0 is LoKr. No `.alpha`
  tensors; ComfyUI's scale is `strength * alpha / rank` with alpha = rank when absent
  (`comfy/weight_adapter/lora.py:249-283`). The identity-edit LoRA (`krea2_identity_edit_v1_2`, 1.8 GB) is
  applied as a whole-model patch at 0.68.

### Regional (`Krea2RegionalMultiLoRAV12`, CliffNodes)

The node chain is `Ideogram4PromptBuilderKJ` -> `Krea2RegionalMultiLoRAV12` -> KSampler. What it does, with
gen's values (bob-ms/gen `api/server/pipeline.ts:57-80`):

- **Edit mode with the scene as a reference.** The sequence is `[text | scene ref | target]`
  (krea2edit `__init__.py:253-255`); the scene is cover-cropped to the canvas, VAE-encoded, and placed at
  axis-0 index 1 on its own grid. The identity-edit LoRA is folded at 0.68.
- **One caption** compiled from the boxes (`v12.py:215-356`): a camera sentence by the tallest box, the
  builder's high-level description, `Scene background: ...`, one clause per region (`In the {vertical}
  {horizontal}, render {desc} as {framing}. Exactly one visible subject ...`), and with two regions a
  no-duplicates sentence. It is grounded-encoded once with the scene image (`grounding_px` 1024). Each
  region's clause is a token span found by tokenising caption prefixes (`v12.py:342-348`).
- **LoRA by mask** (`krea2_regional_multilora.py:400-471, 512-538`): every linear a region LoRA names gets
  `out += mask_r * (x A^T B^T) * scale_r` on target tokens only, where the mask is the region box padded by
  `max(0.35 w, 0.06)` per side (clamped to half the gap to a neighbour), feathered by smoothstep over
  `min(seam_feather, 0.30 min(w,h))`, and made exclusive by argmax so no token gets two LoRAs. Scale is
  `strength * base_strength` (gen: Mercy 1.4 x 1.1, b3rt0 1.0 x 1.1). Every block, every step.
- **Attention routing** (`v12.py:562-728`): a token's owner is the region whose box core (inset 25% in x, 8% in
  y) holds it, or whose clause span holds it; owner 0 (global text, scene ref, outside boxes) is visible to
  all. A text key owned by region r is hidden from text and target queries owned by another region; a target
  key owned by r is hidden from text queries owned by another region. Plus a fixed +2.5 pre-softmax logit
  between region r's full box and its clause span, both directions (`v12.py:48, 660-695`).

### Face pass (`facepass.py`, gen `api/server/scenes/keyframes.ts:129-200`)

Per character with denoise > 0, left to right:

1. Box and head mask from `BobmsFaceMasks` (bob-ms/gen-comfy `custom_nodes/face_masks.py`): crop widened
   0.60 w each side, 0.50 h above, 0.30 h below, floored to 16; upscale factor `max(1, target / min(w,h))`
   capped at `sqrt(max_mp * 1e6 / (w h))`, sides floored to 16 (gen: target 4096, max_mp 2).
2. Lanczos upscale of the crop; VAE encode.
3. Model: identity-edit LoRA at 0.68, the character LoRA at `strength * 0.7`, and `Krea2EditModelPatch` with
   the crop latent as source (`aligned`, fit mode) and the character's reference as `image_b` placed `beside
   (right of target)`, with `ref_boost` 0.5 on the last ref (adds `log(boost)` to target->ref logits,
   `__init__.py:170-199`).
4. `Krea2EditGroundedEncode` of the prompt with the crop and the reference (`grounding_px` 768).
5. KSampler euler/simple, 12 steps, cfg 1, seed `7 + i`, the character's denoise (Mercy 0.75).
6. Decode, Lanczos back to crop size, Reinhard colour match to the crop (KJNodes `ColorMatch`, color-matcher
   0.6.0 `reinhard_matcher.py`: lαβ mean/std transfer over the whole crop), composite through the head mask.

Face masks (`face_masks.py:55-225`): YOLOv8m face detector (`face_yolov8m.pt`, conf 0.4) sorted left to right;
YOLOv8m-seg person instances (conf 0.3); Segformer face parsing (19 labels, head = labels 1-13 and 15); head
minus other people dilated by `2f + 1`, the component under the face centre, eroded by f, Gaussian sigma f/2,
with `f = max(2, 0.03 face_h)`.

## Design decisions

- **D1. A `krea` family beside `h3`.** `native/src/models/krea/` with `config.h`, `dit.{h,cpp}` (load,
  prepare, evaluate, render), `text.{h,cpp}` (template, taps, grounded encode), `options.{h,cpp}`,
  `lora_policy.{h,cpp}`, `regional.{h,cpp}`, `edit.{h,cpp}`, `pipeline.{h,cpp}` and `kernels/` for what is
  Krea-only. Registered in `engine/registry.cpp` after h3; the probe requires `txtfusion.projector.weight` and
  the block shapes, never name presence alone (the h3 probe is name-only, so the krea probe must not depend on
  order to be right). Explicit CMake targets. The pipeline does not reuse `engine::Codecs` (H3-shaped); it owns
  a small `krea::Codecs` of text encoder and VAE.
- **D2. Text encoder: tela's qwen3vl, taught to tap.** Add a layer-tap request to `qwen3vl::encode` (a list of
  block indices, final norm off) instead of a Krea fork of the encoder. Pass the 4B `Config` explicitly
  everywhere (32B defaults leak through `qwen3vl.h:239-253, 334-336, 399-401`). Weights: a converter
  `tools/convert_comfy_te.py` turns ComfyUI `fp8_scaled` (per-layer `comfy_quant`) into tela's bf16 and int8
  convrot layouts with a per-tensor checksum log; the TE parity oracle is the fp8 file ComfyUI loads.
- **D3. VAE: generalise `models/wan_vae` to Wan 2.1.** Move the z_dim 48 / x16 / patch-2 constants and the
  48-entry stats into a runtime `wan_vae::Config` detected from the checkpoint, add the 16-channel x8 unpatched
  Wan 2.1 shape and its 16-entry stats, and keep Wan 2.2 bit-identical (its L1 parity test is the guard).
  Encode and decode both, single frame first.
- **D4. DiT on existing kernels.** int8 W8A8 convrot via `kernels/linear` (same format as H3; the loader reads
  the `__metadata__` quant map and refuses any entry that is not `int8_tensorwise`/convrot/256, as strictly as
  H3's `.comfy_quant` check); attention via `kernels/flash` (GQA, qk-norm, RoPE table, full mask) with a new
  per-token sigmoid output gate fused where it pays; norms, modulation and SwiGLU from `kernels/norm` and
  `nn/`. New: the 3-axis theta-1000 pair-rotation RoPE table and the sinusoidal timestep embedding, both in
  `models/krea/kernels` unless a second family needs them (Rule of Two).
- **D5. Sampler from `models/common`.** euler on x0 estimates (`x0 = x - sigma v`), the Flux `mu` schedule, and
  the `simple` and `beta` schedulers ported exactly (scipy's beta ppf for `beta`, computed on the host in
  double). A per-LoRA step window (`lora=...:branch:steps=0-1`) carries gen's ReDiverse-on-step-1.
- **D6. Torch-identical noise.** A host implementation of `torch.randn` on the CPU generator (mt19937 and
  torch's normal transform, including its 16-wide vectorised path) so a seed in tela draws the same initial
  latent as ComfyUI. gen's seeds were chosen by Rob looking at ComfyUI pictures; without this, moving a step
  to tela silently changes every composition. Parity tests also accept an explicit `noise=<file.safetensors>`
  so they never depend on D6 being right.
- **D7. LoRAs through the model-agnostic layer.** A Krea linears table (28 blocks x 8, 4 txtfusion blocks x 8,
  plus the bf16 top-level linears as shadow-fold targets) and a `KeyPolicy` for the native, kohya and
  diffusers spellings. Fold into int8 by dequantise-fold-requantise as H3 does; LoKr through the existing
  code. Folded weights are cached per LoRA set so a repeated request does not refold 13 GB.
- **D8. Regional LoRAs are masked branches.** Extend `lora/branch` with a per-token row scale (the region mask
  times strength), applied to target rows only, so two region LoRAs run as branches on one shared base instead
  of per-region weight copies. The identity-edit LoRA is folded (it is global).
- **D9. Regional attention is a block mask plus a bias.** Extend `kernels/flash` with an optional owner-id mask
  (per-token owner, text/target kind; the V12 `mask_mod` rule) and the +2.5 region-pair bias, evaluated per
  tile, not a dense mask. A fallback path materialises the mask densely for the oracle test only.
- **D10. Face masks native, last.** YOLOv8 detect and segment and Segformer are a CNN and a small transformer:
  ported into `models/facemask/` (not a DiT family; a tool model the krea pipeline calls). Until stage 4 the
  face pass takes boxes and masks as inputs, which gen already gets from `BobmsFaceMasks` on ComfyUI.
- **D11. One serve surface.** Krea renders go through `/v1/images/generations` (concept, regional) and
  `/v1/images/edits` (face pass) with Krea options in the existing OptionDef schema; regional's regions and the
  face pass's characters travel as one JSON option each. No new routes. The family is chosen by the model, as
  today.

## Parity harness (built first, used by every stage)

- **Goldens come from ComfyUI on vert, at fixed seeds, with the noise saved.** `tools/krea_goldens/` holds the
  graphs (the exact gen graphs, from bob-ms/gen `api/server/scenes/renderers.ts` and `keyframes.ts`, frozen as
  JSON with their gen commit) and a runner that queues them on `bobms-comfyui-4070` under the GPU lease.
  Two small custom nodes, added to bob-ms/gen-comfy `custom_nodes/` (the deployed node pack), make it work:
  `TelaNoise` (a NOISE object that loads or saves `[1,16,H/8,W/8]` from a safetensors file, used with
  `SamplerCustomAdvanced`) and `TelaDump` (saves any tensor it is wired to: TE taps, conditioning, latents per
  step, masks). Goldens live on vert under `$TELA_MODELS/goldens/krea/<stage>/<case>/` with a manifest of
  inputs, file sizes and sha256, and the ComfyUI and node-pack commits.
- **Parity is measured, not guessed.** Each stage measures ComfyUI against itself first (two runs of the same
  graph): if it is deterministic the end-to-end bar is set from the component errors; if not, the bar is
  ComfyUI's own run-to-run spread. Starting targets, to be fixed by that measurement and then never loosened
  (CODING_STYLE §6): TE taps and one DiT forward rel-L2 <= 1e-2 against ComfyUI's tensors; final latent
  rel-L2 <= 3e-2; decoded image PSNR >= 35 dB against the ComfyUI PNG; masks IoU >= 0.98; boxes IoU >= 0.95.
- **Tests.** Component goldens as L1 tests (`tests/l1/krea_*.cpp`, skip with 77 when `H3_DATA` lacks them, as
  today); pure host logic (caption compile, schedules, torch randn, mask geometry, colour match, ownership
  rules) as CPU tests with values copied from ComfyUI; kernels as L0 with FP64 oracles. Every stage also runs
  the repo gates: `style_scan --strict`, `perf_lint --strict`, `check_spills --strict-hot` and `racecheck.sh`
  for CUDA edits, `profile_mem.py`, `ctest -L cpu` and `-L l0`.

## Stages

Order is by value to gen: each stage ends with gen able to move a step kind. A stage lands on the fork's main
when its gates pass; its gen move follows as its own change in bob-ms/gen.

### Stage 0. Harness and skeleton

- `TelaNoise` and `TelaDump` in bob-ms/gen-comfy, deployed; `tools/krea_goldens/` with the first goldens:
  gen's `sickollie` graph at 1632x1264, seed 7, no LoRA and with the Mercy LoRA, and the TE taps for its prompt.
- The `krea` family registered with probe, options and a pipeline that refuses to render; registry CPU test
  with positive and negative fixtures.
- D6 torch randn with a CPU test against values dumped from torch for several seeds and shapes.

Gate: goldens reproducible (two ComfyUI runs measured), registry and randn tests green.

### Stage 1. Concept text-to-image with LoRAs (gen `generate` on `sickollie`)

- D2 text encoder: 4B config, Krea template, 12 taps; converter for `qwen3vl_4b_fp8_scaled`.
- D3 Wan 2.1 decode.
- D4 DiT including text fusion; D5 euler, beta and simple, Flux mu.
- D7 LoRAs: Mercy (kohya, incl. txtfusion), b3rt0 (LoKr), ReDiverse with a step window.
- `tela render --checkpoint SICK_OLLIE... --size 1632x1264 --steps 9 --scheduler beta` reproduces the golden.
- Fits a 16 GB card: the TE is evicted before the DiT loads (13.1 GB int8 plus activations at 1632x1264);
  `profile_mem.py` records the peak.

Gate: component and end-to-end parity on the stage-0 goldens; render time on the 4070 recorded beside
ComfyUI-4070's for the same graph.

Then: **the 4070 tenant** (below) and gen moves `generate` on `sickollie` to it.

### Stage 2. Regional keyframe (gen `regional`)

- D3 Wan 2.1 encode (scene). Edit-mode sequence with reference latents at axis-0 index 1, `aligned`.
- Grounded encode: qwen3vl vision tower for the 4B checkpoint (24 blocks, deepstack taps) with Krea's
  template and `grounding_px`.
- Identity-edit LoRA folded at 0.68.
- `Ideogram4PromptBuilderKJ` (compact output, normalised yx boxes) and the V12 caption compiler ported as host
  code with CPU tests copied from the node on the hut boxes.
- D8 masked region LoRAs and D9 routed attention with the +2.5 attraction.
- Crop as gen does (in-graph 16 px each side, `keyframes.ts:100`).

Gate: goldens from gen's `regionalKeyframe` graph for LF1 and LF2b boxes at seeds 7 and 23 (2048x1152), parity
as above; an ablation golden with routing off proves D9 is the part that matters.

Then: gen moves `regional`.

### Stage 3. Face pass (gen `facepass`), masks supplied

- Crop, Lanczos up and down (the PIL/ComfyUI kernel, CPU-tested), VAE encode.
- `Krea2EditModelPatch`: source at `aligned` with stride-1 fractional centred positions (`_imgids_offset`),
  `image_b` `beside`, `ref_boost` as a log bias on target->ref logits (extends D9's bias path).
- Grounded encode with two images at 768.
- Reinhard colour match and masked composite.
- Inputs: the regional keyframe, per character box, mask, reference image, LoRA, denoise, seed.

Gate: goldens of gen's `facePass` graph on the stage-2 keyframes with the masks `BobmsFaceMasks` produced
(saved by `TelaDump`), parity as above, composite PSNR on the whole frame.

Then: gen moves `facepass`, still calling `BobmsFaceMasks` on ComfyUI for boxes and masks.

### Stage 4. Face masks (D10)

- YOLOv8m detect (face) and segment (person) with their NMS and retina-mask upsampling, Segformer face parsing,
  and the `face_masks.py` post-processing.
- The face pass finds its own boxes and masks; the request carries only the characters.

Gate: boxes IoU and mask IoU against `BobmsFaceMasks` on the stage-3 inputs and on 20 library keyframes with
one and two faces, including the count-mismatch error.

Then: gen's `facepass` stops calling ComfyUI; gen's Krea keyframe chain no longer needs ComfyUI.

## The 4070 tenant

- A `tela-4070` service in bob-ms/infra beside `tela-5090`: the same image (one image builds both), the
  `engine.py` admin wrapper, warm default the Sick Ollie checkpoint with the converted 4B encoder and
  `qwen_image_vae`, device the 4070 Ti SUPER (`GPU-e01cc64f-...`), outputs under ComfyUI's output folder as
  `tela-5090` does.
- A `Tela` tenant entry for `tela-4070` in `compose/services/gpu-lease/tenants.py` (as `tela-5090`: start on
  grant, stop after its renders end, priority 40, not preemptible), with its README row.
- Healthcheck and `bobms.health.window` per infra's compose rules.
- Lands after stage 1, before gen's first move.

## gen moves (bob-ms/gen, one change per step kind)

Each move adds `engine: "tela"` to the step kind, defaulting to ComfyUI until Rob's eye has passed the tela
output, then flips the default:

- `generate` on `sickollie` -> `POST /v1/images/generations` on `tela-4070` (stage 1).
- `regional` -> same route with the scene image and regions option (stage 2).
- `facepass` -> `POST /v1/images/edits` with the keyframe, characters and references (stage 3, then without
  masks after stage 4).
- `refpack` -> `tela refmod`: an H3 job, not a Krea one, so it does not wait on any stage. gen's refpacks are
  ComfyUI BExplains packs that gen unpacks into PNG refs for tela (`api/server/tela/refpack.ts`); `tela refmod`
  would freeze the H3 video-VAE tokens of the same pictures once. It needs gen's agreement on whether the
  refpack step should produce a refmod instead of a pack, so it is listed here and owned by gen's spec.

gen's lease handling, job follow-up and output import (`api/server/tela/engine.ts`) are reused; the image path
needs `content` for a PNG and a holder per card.

## Risks

- **R1. int8 activation rounding differs.** comfy_kitchen and tela both run W8A8 with rotated activations, but
  different kernels round differently; end-to-end drift over 12 steps may exceed a PSNR bar a component test
  passes. Mitigation: per-step latent dumps localise it; bars come from measurement.
- **R2. 16 GB.** DiT 13.1 GB int8 plus a 2048x1152 sequence (9216 image tokens plus text and a scene ref of
  the same size) leaves little for activations and two LoRA branches. Mitigation: TE and VAE evicted around the
  DiT, branch factors in bf16, tela's park/stream for the last blocks if needed; measured in stage 1.
- **R3. Flash-attention mask cost.** A per-tile owner mask must not regress the unmasked path; L0 timing gate.
- **R4. Fold time.** Folding a 1.8 GB edit LoRA plus character LoRAs into 13 GB of int8 per request would cost
  seconds; D7's cache keys on the LoRA set.
- **R5. Reference pictures.** gen's library refs may not be the pixels the scripts used (scout open question);
  goldens are made from gen's own graph inputs, so parity holds against what gen sends either way.

## Open questions

- Q1. The face pass's mask mode: `PIPELINE.facepass.mask` is `parse`, but LF1r won with `ellipse` (its wrapper
  sets no `MASK`). Stage 3 takes masks as input either way; stage 4 ports both, and gen decides the default.
- Q2. Whether `krea2` (cielbleu fp8, `er_sde`) should follow. Not planned; asks for an FP8 weight path and a
  custom ComfyUI sampler to dump per-step noise.

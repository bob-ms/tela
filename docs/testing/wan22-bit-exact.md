# Wan 2.2 VAE bit-exact guard

`wan22_bit_exact` is an L1 CUDA test of the existing Wan 2.2 encoder and full decoder. It compares the bytes of the native F32 tensors, without an error tolerance. The decoder gets its own fixed latent input so an encoder change cannot mask a decoder change.

| Case | Frames × height × width | Path |
| --- | --- | --- |
| `still` | 1 × 256 × 256 | Single-frame encoder, untiled decoder |
| `clip` | 5 × 256 × 256 | Temporal encode and decode |
| `tiled` | 1 × 1152 × 2048 | Default spatial tiling in both directions |

RGB uses the native `[1,T,3,H,W]` layout in `[-1,1]`; latents use `[1,48,T,H,W]` and include Wan 2.2's normalization. The safetensors file includes both input tensors and all compared outputs. The manifest records SHA-256 over each tensor's raw bytes, each weight file, and the whole safetensors file, plus the tela source commit and CUDA device/runtime.

## Run and regenerate

Set `H3_DATA` to the fixture root (`/data/rocket/models/wan22-guard` on vert, or the slate runner's
`models/wan22-guard` directory). Keep the converted `Wan2.2_VAE.safetensors` at its root or set `WAN_VAE_PATH`.
The guard selects the frozen fixture for the active CUDA device's compute capability:

| Architecture | Fixture directory under `$H3_DATA` |
| --- | --- |
| `sm_89` (vert's RTX 4070 Ti SUPER) | `goldens/wan22/` |
| `sm_86` (slate's RTX 3080) | `goldens/wan22/sm_86/` |
| Other architectures | `goldens/wan22/sm_<major><minor>/` |

Each directory holds `wan22.safetensors` and `manifest.json`. A missing golden fails the test; it never
falls back to a different architecture. Missing weights can still skip the test. Malformed data, CUDA
errors, and differing output bytes fail it.

Build `test_wan22_bit_exact` with `-DH3_TESTS=ON`. On vert run with CUDA 12.8.1 under
`gpu-lease-run --card 4070`; on slate use the acceptance runner's GPU lock and CUDA 12.8.1 image.

```sh
ctest --test-dir build -R '^wan22_(bit_exact|missing_golden)$' --output-on-failure
```

To capture or deliberately refresh a baseline, run the generator with Python 3.11+ on the target GPU,
passing the tela source commit used to build the binary. If Python runs outside the CUDA container, pass
a launcher that forwards `--capture` and its output path, and mount `H3_DATA` at the same absolute path
inside the container. Capture twice to new directories and compare both files before promoting the first
capture to the correct architecture directory. Retain the old baseline for comparison when working on VAE
code; don't refresh goldens to make a refactor pass.

```sh
python3 tools/capture_wan22_goldens.py build/test_wan22_bit_exact \
  --commit "$TELA_COMMIT" --output-dir "$H3_DATA/goldens/wan22-first"
python3 tools/capture_wan22_goldens.py build/test_wan22_bit_exact \
  --commit "$TELA_COMMIT" --output-dir "$H3_DATA/goldens/wan22-second"
diff -r "$H3_DATA/goldens/wan22-first" "$H3_DATA/goldens/wan22-second"
```

The two initial captures were byte-identical on each card. The sm_86 manifest records the pre-port guard
at `9559d841344a45a8cee8bb8286fd1de8370a0e55`. Its golden SHA-256 is
`63732a30a4efc8cb8101e33af6f6d39a0a9098ce652570db438f19bc4b4b68fd`. The original sm_89 golden
and manifest remain in their original directory.

The downloaded LightVAE Lite checkpoint is not in the baseline. Tela rejects its packed decoder (`decoder.conv1.down.weight` and `decoder.conv1.up.weight` instead of a recognized `decoder.conv1.weight`). To include a LightVAE checkpoint that tela loads, set `LIGHTVAE_PATH` at capture. Verification then requires the same weights; set `LIGHTVAE_PATH` if they are not at `$H3_DATA/lightvae-lite-wan22-decoder.safetensors`.

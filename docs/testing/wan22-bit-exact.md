# Wan 2.2 VAE bit-exact guard

`wan22_bit_exact` is an L1 CUDA test of the existing Wan 2.2 encoder and full decoder. It compares the bytes of the native F32 tensors, without an error tolerance. The decoder gets its own fixed latent input so an encoder change cannot mask a decoder change.

| Case | Frames × height × width | Path |
| --- | --- | --- |
| `still` | 1 × 256 × 256 | Single-frame encoder, untiled decoder |
| `clip` | 5 × 256 × 256 | Temporal encode and decode |
| `tiled` | 1 × 1152 × 2048 | Default spatial tiling in both directions |

RGB uses the native `[1,T,3,H,W]` layout in `[-1,1]`; latents use `[1,48,T,H,W]` and include Wan 2.2's normalization. The safetensors file includes both input tensors and all compared outputs. The manifest records SHA-256 over each tensor's raw bytes, each weight file, and the whole safetensors file, plus the tela source commit and CUDA device/runtime.

## Run and regenerate

On vert, use `H3_DATA=/data/rocket/models/wan22-guard`, with the converted `Wan2.2_VAE.safetensors` at its root. Override the weight location with `WAN_VAE_PATH` if needed. The fixtures are in `$H3_DATA/goldens/wan22/` (`wan22.safetensors` and `manifest.json`). The test skips when required fixture data is absent; malformed data, CUDA errors, and differing output bytes fail the test.

Build with `-DH3_TESTS=ON` and build the `test_wan22_bit_exact` target. On vert, run with CUDA 12.8.1 in a GPU container under `gpu-lease-run --card 4070`; the baseline is for the RTX 4070 Ti SUPER (sm_89).

```sh
ctest --test-dir build -R '^wan22_bit_exact$' --output-on-failure
```

To capture or deliberately refresh a baseline, run the generator with Python 3.11+, passing the tela VAE source commit under test. If Python runs outside the CUDA container, pass a launcher in place of the binary that forwards `--capture` and its output path, and mount `H3_DATA` at the same absolute path inside the container. Capture twice to new directories and compare both files before promoting the first capture to `$H3_DATA/goldens/wan22/`. Retain the old baseline for comparison when working on VAE code; don't refresh goldens to make a refactor pass.

```sh
python3 tools/capture_wan22_goldens.py build/test_wan22_bit_exact \
  --commit "$TELA_COMMIT" --output-dir "$H3_DATA/goldens/wan22-first"
python3 tools/capture_wan22_goldens.py build/test_wan22_bit_exact \
  --commit "$TELA_COMMIT" --output-dir "$H3_DATA/goldens/wan22-second"
diff -r "$H3_DATA/goldens/wan22-first" "$H3_DATA/goldens/wan22-second"
```

Omit `--output-dir` to capture directly to `$H3_DATA/goldens/wan22/` when no baseline exists. The two initial RTX 4070 Ti SUPER captures were byte-identical.

The downloaded LightVAE Lite checkpoint is not in the baseline. Tela rejects its packed decoder (`decoder.conv1.down.weight` and `decoder.conv1.up.weight` instead of a recognized `decoder.conv1.weight`). To include a LightVAE checkpoint that tela loads, set `LIGHTVAE_PATH` at capture. Verification then requires the same weights; set `LIGHTVAE_PATH` if they are not at `$H3_DATA/lightvae-lite-wan22-decoder.safetensors`.

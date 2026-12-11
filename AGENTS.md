# `tela` Agent Instructions

## Read First (Single Source of Truth)

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — single source of truth for all C++20/CUDA architecture, structural Code Judo (Seam Test, zero scattered `if`s, zero hidden `this` pointers, atomic plan-then-commit, canonical helper reuse), layer boundaries, zero-stutter naming, RAII, assertions, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]` telemetry, `scripts/perf_lint.py`, and `scripts/profile_nsys.sh`.

## Which House Agent to Use When

Every House persona reads `docs/CODING_STYLE.md` first (never external `~/.agents/skills/...`) and runs repo-local scripts.

| Agent | Use When | Notes / Skip Rule |
| :--- | :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Writing or refactoring C++20/CUDA features, kernels, or structural splits. | Default implementation standard for all code tasks. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-merge structural & hygiene audit on big (`>= 250` L), architectural, multi-file, or external PRs. | Skip separate auditor subagent on small `< 250`-line internal PRs covered by CI. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | Reviewing, scoring (`0–10`), or redesigning external contributor PRs. | Any PR scoring `< 9.0` gets a clean redesign before merge. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Triaging, reproducing, classifying, and fixing GitHub issues. | 6-step protocol + 4-way Anti-Band-Aid gate; run the 3 auditors when unsure. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Locking a new spec, major refactor, or multi-module architecture. | Run in parallel with Maintainability + Extensibility ("the 3 auditors"). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Checking single source of truth, RAII, atomic commits, CUDA/thread safety. | Part of the 3-auditor spec/PR panel. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Checking multi-model boundaries, Rule of Two, C ABI, Windows portability. | Part of the 3-auditor spec/PR panel. |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | CUDA/PTX kernel optimization, register-spill audits, or silicon SOL ceilings. | Always verify `0` hot spills and apples-to-apples timings. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`perf`/`compute-sanitizer` profiling, OOM/race/security audits. | Isolated worktree off `origin/main`; Iron Proof Law (zero speculation). |

## Shared CPU on vert: `scripts/build_slot.sh`

vert's 16 cores also run gen, ComfyUI, the router and live agents. Run every native build, test build, CPU-heavy test run, golden capture and timed bench through `scripts/build_slot.sh <command...>` (installed as `tela-build-slot`): at most two hold a slot at once (flock under `/tmp/tela-build-slots`), each capped at 6 CPUs at low priority. A host command runs under `nice -n 15` in a systemd user scope with `CPUQuota=600%`, with 6 build jobs (`cmake --build` and `ctest` pick up `CMAKE_BUILD_PARALLEL_LEVEL`/`CTEST_PARALLEL_LEVEL`; pass `-j6` to a bare `ninja` or `make`) and 6 math threads (`OMP_NUM_THREADS`, MKL, OpenBLAS, NumExpr, torch). `docker run` through it gets `--cpus 6` and low CPU shares; run it attached (not `-d`), since the slot lasts as long as the client. `docker build` and `docker buildx build` run on the `tela-slot` buildx builder (docker-container driver, 6-CPU quota, low shares) with `--load`, because BuildKit compiles under buildkitd, where neither nice nor `--cpus` reaches; the build gets `TELA_BUILD_JOBS=6` as a build arg. Benches take a slot so their timings do not measure contention.

A pi session working on tela cannot forget the slot: `scripts/docker_guard.sh`, installed as `docker` in `~/.pi/agent/bin` (first on pi's PATH; `install -m 755 scripts/docker_guard.sh ~/.pi/agent/bin/docker`), refuses `docker run`, `create`, `start`, `build`, `buildx build`, `bake` and `compose up` when the session file lives under a tela checkout and `TELA_BUILD_SLOT` is unset, and passes every other command and session through to `/usr/bin/docker`. Inside the container, nice does not apply, so pass the thread caps on (`-e OMP_NUM_THREADS` and friends arrive from the slot) and keep new resident memory small: vert swaps when its 121 GiB is short.

## Shared GPUs on vert: `scripts/gpu_dev_lease.sh`

Rob's live renders come first. gen, ComfyUI and the tela tenants serve live renders on the 5090 and the 4070. Every dev GPU run (capture, bench, profile, GPU test) goes through `scripts/gpu_dev_lease.sh --card 5090|4070 --client <name> [--max <seconds>] -- <command...>` (`tela-gpu-dev` on vert's PATH), never a bare `gpu-lease-run`:

- **10 minutes per hold at most.** `--max` defaults to 600 and cannot go higher. The command is killed at the limit and the lease is released. `docker exec` does not forward signals, so also put `timeout` at most `--max` inside the container.
- **Dev work waits; Rob's live renders don't.** The script applies the same gate as gen's classifier (gen e010b96) and waits while any of these holds:
  - gen has an unfinished picture step for the card (queued, submitted or running) in a picture that moved in the last 2 h, read from gen's `picture_steps`;
  - gen last submitted or finished a step on the card less than 10 minutes ago, so the gaps inside a picture stay gen's;
  - gpu-lease (`curl -s --noproxy '*' http://127.0.0.1:8190/v1/cards`) shows a waiter, another manual lease (manual leases share a card, and two dev jobs on it can exhaust VRAM), queued or running ComfyUI work, or a running tela tenant.

  It checks the gate again once the lease is granted. If gen moved in the meantime, it gives the card straight back and waits again.
- **Harnesses never run inside a production container** (`bobms-comfyui`, `bobms-comfyui-4070`, the tela tenants). Run them in their own `docker run --rm` container from the same image, with model and node mounts read-only.
- **Long work runs in resumable chunks.** Split a long capture or bench into pieces, one per case, mode or character. Call the script once per chunk, so the card is released between holds and waiting work goes first.
- Never interrupt another session's GPU job or Rob's own runs, such as `qwen4u-4070-tune`.

## Renders Rob judges go into gen's library

Rob judges image and video quality himself, and he sees only what is in gen's library. Every image or video rendered for evaluation (native/ComfyUI pairs, parity panels, A/Bs, diagnostics) goes there, never only into `/data/fast/tela/**` or a scratch directory:

- **Through gen's pair route** when the render is a gen step: `api/scripts/compare-picture.ts` in bob-ms/gen renders both backends and prints a `/compare` wipe link.
- **Otherwise into ComfyUI's output under `lab/<topic>/`** on vert (`/data/fast/comfyui/output/lab/<topic>/`, for example `lab/krea-parity/` or `lab/face-likeness/`), which gen's output watcher imports. Write only under `lab/`; never touch anything else in ComfyUI's output.
- Report the gen links (gallery or `/compare`), not file paths.

Raw tensors, goldens and oracle captures stay where they are.
## Autonomous GitHub Loop & `/gh-check`

- **Zero-token delta polling:** Run `python3 docs/HOUSE/gh_poll.py check --exit-code` (ETag-cached; state in `~/.cache/tela/gh_loop_state.json`, never in the repo). Exit `0` (`NOOP`) burns zero tokens; exit `10` returns only new/changed PRs, issues, or external comments.
- **Routing:** External PRs -> **`GENERAL_OF_PRS`**; GitHub issues -> **`THE_ISSUE_SURGEON`**. Record completed work with `mark-pr`, `mark-issue`, or `ignore-pr` so parked or already-triaged items never re-trigger.
- **`/gh-check` escalations:** Only escalate to Francesco / `/gh-check` when human judgment or a visual A/B pick is needed — always written in plain **first-year CS English** (what broke, why, what was tested, and the exact decision needed).

## Pre-Merge Verification Gates

```bash
python3 scripts/style_scan.py . --include-tests --strict   # coding style & duplicate scan
python3 scripts/perf_lint.py --strict                      # hot-path sync/alloc/fallback lint
python3 scripts/check_spills.py build --strict-hot         # 0 hot register spills on .cu/.cuh edits
bash scripts/racecheck.sh build                            # 0 synccheck/racecheck hazards on GPU edits
python3 scripts/profile_mem.py --repeat 2 -- <cmd>         # host RAM, page faults, warm SSD writes, VRAM leak
ctest --test-dir build --output-on-failure -L cpu          # 0-skip CPU suites (-L l0 for GPU)
```

## Code, Test & Benchmark Discipline

- **When in doubt, check prior art:** Before inventing a custom pattern for model architecture, tokenization, quantization, LoRA, memory/KV layout, or serving, check how **Hugging Face `transformers`**, **`llama.cpp`**, **`vLLM`**, or **ComfyUI** solve the same problem.
- **Every issue gets a general regression test + hardware proof gate (`docs/CODING_STYLE.md` §6):** No bug fix merges without a general test covering the full failure class, and no optimization/kernel/memory PR merges without passing its matching gate (`test_model_cuda_graph`, `racecheck.sh`, `check_spills.py --strict-hot`, `profile_mem.py`, and dual-GPU `sm_86`+`sm_89` canonical A/B renders).
- **Cold pre-code audit:** Read actual current code paths, defaults, and callers before editing — never trust stale summaries.
- **Production shapes & unhappy paths:** Register-audit and benchmark at full production shapes (`0` hot spills); test wide-dynamic-range / partial-warp inputs, corrupt caches, concurrent writers, live reloads, and unsupported-hardware errors from a clean build.
- **Apples-to-apples benchmarks only:** Identical task, inputs, resolution, frame count, attention/quant mode, cache state, and measured hardware — zero mixed workloads or unmeasured bars.

## Canonical Renders & MiniMax-H3 Prompt Gate

- **Zero-invention rule:** Never invent a prompt, seed, ref, or resolution for any health check, regression check, A/B benchmark, or showcase render. Always use an exact verbatim scene (ref + prompt + resolution + seed) from **[docs/calibration/canonical_scenes.md](docs/calibration/canonical_scenes.md)** (mirrored at [`sfumato-ai/tela-showcase/canonical`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical)).
- **Default showcase quant:** Pass both `--quant dit=int8 --quant text=int8` unless explicitly testing 4-bit quantization (omitting `text=int8` auto-picks INT4 when present on disk).
- **Mandatory speech & photorealism gate:** Wrap all spoken or sung lines verbatim inside `<d>[Language] ... </d>` with `(S1)` (e.g., `<d>[Italian] ...</d>`, `<d>[English] ...</d>`), use the 6-section H3 structure (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`), and keep photorealistic UGC flat/overcast daylight with deep front-camera focus (no golden-hour glow, shallow bokeh, or fake freckles).

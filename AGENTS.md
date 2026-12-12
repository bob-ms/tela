# `tela` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, Code Judo, layer boundaries, RAII, Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]`, `perf_lint.py`, `nsys`, and `ncu`.

## House Personas

C++/CUDA personas read `docs/CODING_STYLE.md` first (never external coding/style skills under `~/.agents/skills/...`) and run repo-local scripts; maintainer loop agents still use `local-artifacts` for `/gh-check`.

| Agent | Use When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA implementation & visual verification standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | External PR gatekeeper, scorer (`0–10`), & merge router. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Anti-Band-Aid fixes. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with Maintainability + Extensibility before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, C ABI, Windows portability. |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` kernel edit: Cold-L2 Graph `% SOL`, `0` hot spills, `racecheck.sh`. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`perf`/`compute-sanitizer`, OOM/race audits. |
| **[PROFESSOR_LOOP_PROMPT](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)** | Autonomous maintainer GitHub/`/gh-check` loop, workstation locks (`sfumato-guard`, `3090`), & post-merge cleanup. |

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

## Single-Source-of-Truth Runbooks

- **Pre-PR loop, Model-Agnostic Placement, Build & Local Gates:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Visual vs. Non-Visual Paths (fail-closed) & Escalation Matrix:** [docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md)
- **Structural Audit Trigger & Blocker Ratings:** [docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)
- **Canonical Visual Gate & H3 Prompt Gate:** [docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)
- **Maintainer Autonomous Loop, `gh_poll.py`, Workstation Locks & Post-Merge Cleanup:** [docs/HOUSE/PROFESSOR_LOOP_PROMPT.md](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)

## Audience-Split Explanations

- **Francesco chat, `/gh-check`, & user issue replies:** Proactive plain first-year CS English (~150–250 words; zero ML/CUDA jargon, raw math, or `file:line`; define proper names like `Spark` inline once).
  Cover 4 beats in order: (1) What works today, (2) The problem, (3) What this changes, (4) What it buys & tradeoffs.
- **Technical reviews (`GENERAL_OF_PRS`, `BIG_CHIEF_UNSLOP`, PR proofs):** Keep exact `file:line`, CLI flags, and measured metrics.

## Mandatory Visual Inspection Law (Zero-Lie Rule)

Every agent touching a model, kernel, sampler, VAE, quantizer, or visual feature **MUST open and inspect the actual rendered frames itself** — never claim "clean", "works", or approve from metrics, subagent summaries, or zoomed-out contact sheets:

1. **Open the real media + 1:1 crops:** Open the playable `.mp4` (or full `.png`) directly via `read_file`, **and** crop & open **1:1 native-resolution crops of faces, eyes, hands, held objects, and fine edges at start (`f0`), middle, and end**.
2. **Defect checklist (ANY hit = FAIL / HOLD, zero exceptions):** zombie/dead/asymmetrical eyes; hollow, melted, or plastic faces; doubled/ghosted headbands, eyebrows, or hairlines; smeared, extra, or melted fingers/hands/held objects; Frame-0 blowup, color inversion, or fried highlights; block/mosaic/speckle artifacts; temporal flicker or warping backgrounds; softness, desaturation, or audio/lip-sync drift vs baseline or official PyTorch reference.
3. **Strict 1:1 Model-Port Fidelity Law (NEVER Re-Invent Architecture):** When porting an existing model (spec, builder, or debugger), **NEVER** invent or swap in custom stages, bridges, samplers, schedulers, resizers, normalizers, or post-processing workarounds (e.g., never invent an `rgb_reencode` bridge when upstream uses `latent_trilinear`, never alter CFG/noise schedules/letterboxing). First read the upstream repo's **README, PRs, Issues, and inference code**, match the official implementation **1:1 tensor-for-tensor across the entire end-to-end pipeline** (tokenizer/prompt → text/ref encoders → every diffusion step → stage handoffs/refiner → VAE decode → RGB) in BF16 BEFORE touching quantization or optimization. If output looks wrong, prove it by diffing tensors against official upstream on identical inputs — never paper over a bug with an invented hack.
4. **`/gh-check` publishing law (NON-NEGOTIABLE):** Every visual/render section on `/gh-check` **MUST** carry an explicit top badge (**`FINAL RENDER`** or **`DEBUG EXPERIMENT`** — never mix them, never put `✅` on anything with a visible defect) and **these 5 mandatory plain-English lines in exact order at the very top of the section (directly above the media)** (non-visual / Gate 0 / issue decision sections use the 4-beat summary above with no `FINAL RENDER` / `DEBUG EXPERIMENT` badge):
   - **`What it is:`** 1 plain-English sentence (zero ML/CUDA jargon) explaining what this PR, feature, or model actually is.
   - **`What problem it solves:`** 1 plain-English sentence explaining what was broken, missing, or slow before and why it matters.
   - **`Exact config & timings:`** exact engine/model/quant/VAE/resolution/duration/wall time/speedup/VRAM.
   - **`What is being tested:`** what the renders compare or prove.
   - **`1:1 crop & video verdict:`** every defect observed after opening the real `.mp4`/`.png` + 1:1 start/mid/end crops (or `0 defects on 1:1 start/mid/end crops`).

## Pre-Merge Gates & Code Discipline

- **Build & verification (SSOT):** Run **[CONTRIBUTING.md Step 2](CONTRIBUTING.md#step-2--build--local-gates)** in order (static lints → full Release build → CPU/L0/spill/racecheck/roofline/memory gates).
- **Mandatory nested `<wt>/build` + Ninja + native-arch dev loop (`ccache` 100% hit rule):** Always build in a nested `<wt>/build` directory inside the worktree with `-G Ninja -DCMAKE_CUDA_ARCHITECTURES=<native>` (e.g., `89` on RTX 4090, `86` on RTX 3090) during dev iteration so `CCACHE_BASEDIR` normalizes paths identically across worktrees for ~100% cross-worktree `ccache` hits; reserve multi-arch `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"` for the final pre-merge spill check (`scripts/check_spills.py build --strict-hot`).
- **Code & benchmark discipline:** Check prior art (`transformers`, `llama.cpp`, `vLLM`, `ComfyUI`); read live callers first; add a general regression test per fix (`docs/CODING_STYLE.md` §6); apples-to-apples timings only.

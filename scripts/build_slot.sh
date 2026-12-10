#!/usr/bin/env bash
# Runs one native build, test build, test run, capture or bench in a shared CPU slot on this host.
#
#   scripts/build_slot.sh <command> [args...]
#
# At most TELA_BUILD_SLOTS (default 2) commands hold a slot at once; a further one waits for a slot to free.
# Slots are flock(1) locks on files under /tmp/tela-build-slots, released when the command and every child
# holding the descriptor exit. Each slot is capped at 6 CPUs and low priority however the work runs:
# - A host command runs under `nice -n 15` inside a systemd user scope with CPUQuota=600% (when systemd-run
#   --user works), with 6 build jobs (CMAKE_BUILD_PARALLEL_LEVEL, CTEST_PARALLEL_LEVEL, MAKEFLAGS; a bare
#   `ninja` ignores them, so pass `-j6` to it) and 6 math threads (OMP/MKL/OpenBLAS/NumExpr/torch variables).
# - `docker run` gets `--cpus 6`, a low `--cpu-shares` (nice does not reach a container) and the same variables.
# - `docker exec` gets the same variables; it runs in the target container's cgroup, under that container's cap.
# - `docker build` and `docker buildx build` run on the `tela-slot` buildx builder (docker-container driver,
#   created on first use with a 6-CPU quota and low shares) with `--load`. BuildKit compiles under buildkitd,
#   outside this process tree, so neither nice nor --cpus reaches the default builder.
# A command already inside a slot (TELA_BUILD_SLOT set) runs directly.
set -euo pipefail

jobs="${TELA_BUILD_JOBS:-6}"
slots="${TELA_BUILD_SLOTS:-2}"
dir="${TELA_BUILD_SLOT_DIR:-/tmp/tela-build-slots}"
builder="${TELA_BUILD_BUILDER:-tela-slot}"

if [[ $# -eq 0 ]]; then
  echo "usage: scripts/build_slot.sh <command> [args...]" >&2
  exit 2
fi

thread_vars=(OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS TORCH_NUM_THREADS
  RAYON_NUM_THREADS)
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs" CTEST_PARALLEL_LEVEL="$jobs" MAKEFLAGS="-j$jobs"
for v in "${thread_vars[@]}"; do export "$v=$jobs"; done

if [[ -n "${TELA_BUILD_SLOT:-}" ]]; then exec "$@"; fi

mkdir -p "$dir"
chmod 1777 "$dir" 2>/dev/null || true

acquired=""
announced=""
while [[ -z "$acquired" ]]; do
  for ((i = 0; i < slots; i++)); do
    exec 9>>"$dir/slot-$i"
    chmod 666 "$dir/slot-$i" 2>/dev/null || true
    if flock -n 9; then acquired="$i"; break; fi
    exec 9>&-
  done
  if [[ -z "$acquired" ]]; then
    if [[ -z "$announced" ]]; then
      echo "[build-slot] all $slots slots busy; waiting" >&2
      announced=1
    fi
    # Block on one slot for a while, then rescan so whichever frees first is taken.
    slot=$((RANDOM % slots))
    exec 9>>"$dir/slot-$slot"
    if flock -w 10 9; then acquired="$slot"; else exec 9>&-; fi
  fi
done

export TELA_BUILD_SLOT="$acquired"
echo "$$ $(date -Is) $*" >"$dir/slot-$acquired.owner" 2>/dev/null || true
echo "[build-slot] slot $acquired, nice 15, $jobs CPUs" >&2

env_args=(-e CMAKE_BUILD_PARALLEL_LEVEL="$jobs" -e CTEST_PARALLEL_LEVEL="$jobs" -e MAKEFLAGS="-j$jobs"
  -e TELA_BUILD_SLOT="$acquired")
for v in "${thread_vars[@]}"; do env_args+=(-e "$v=$jobs"); done

ensure_builder() {
  docker buildx inspect "$builder" >/dev/null 2>&1 && return 0
  docker buildx create --name "$builder" --driver docker-container \
    --driver-opt "cpu-quota=$((jobs * 100000))" --driver-opt cpu-period=100000 --driver-opt cpu-shares=256 \
    >/dev/null
}

buildx() {
  local args=("$@") has_out="" a
  for a in "${args[@]}"; do
    case "$a" in --load | --push | -o | --output | --output=*) has_out=1 ;; esac
  done
  ensure_builder
  local extra=(--builder "$builder" --build-arg "TELA_BUILD_JOBS=$jobs")
  [[ -z "$has_out" ]] && extra+=(--load)
  exec nice -n 15 docker buildx build "${extra[@]}" "${args[@]}"
}

if [[ "$1" == docker ]]; then
  case "${2:-}" in
    run) shift 2; exec nice -n 15 docker run --cpus "$jobs" --cpu-shares 256 "${env_args[@]}" "$@" ;;
    exec) shift 2; exec nice -n 15 docker exec "${env_args[@]}" "$@" ;;
    build) shift 2; buildx "$@" ;;
    buildx)
      if [[ "${3:-}" == build ]]; then
        shift 3
        # An explicit --builder wins; drop it so ours is the only one.
        rest=() skip=""
        for a in "$@"; do
          if [[ -n "$skip" ]]; then skip=""; continue; fi
          case "$a" in --builder) skip=1; continue ;; --builder=*) continue ;; esac
          rest+=("$a")
        done
        buildx "${rest[@]}"
      fi
      ;;
  esac
fi

if systemd-run --user --scope -q -p CPUQuota=1% true >/dev/null 2>&1; then
  exec systemd-run --user --scope -q -p "CPUQuota=$((jobs * 100))%" -p CPUWeight=20 -- nice -n 15 "$@"
fi
exec nice -n 15 "$@"

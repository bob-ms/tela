#!/usr/bin/env bash
# Runs one native build, test build, capture or bench in a shared CPU slot on this host.
#
#   scripts/build_slot.sh <command> [args...]
#
# At most TELA_BUILD_SLOTS (default 2) commands hold a slot at once; a further one waits for a slot to free.
# Slots are flock(1) locks on files under /tmp/tela-build-slots, released when the command and every child
# holding the descriptor exit. The command runs under `nice -n 15` with 6 build jobs: CMAKE_BUILD_PARALLEL_LEVEL,
# CTEST_PARALLEL_LEVEL and MAKEFLAGS are set, so build with `cmake --build` (a bare `ninja` ignores them; pass
# `-j6` to it yourself). A `docker run` command gets `--cpus 6`, a low `--cpu-shares` (nice does not reach a
# container) and the same job variables. A command already inside a slot (TELA_BUILD_SLOT set) runs directly.
set -euo pipefail

jobs="${TELA_BUILD_JOBS:-6}"
slots="${TELA_BUILD_SLOTS:-2}"
dir="${TELA_BUILD_SLOT_DIR:-/tmp/tela-build-slots}"

if [[ $# -eq 0 ]]; then
  echo "usage: scripts/build_slot.sh <command> [args...]" >&2
  exit 2
fi

export CMAKE_BUILD_PARALLEL_LEVEL="$jobs" CTEST_PARALLEL_LEVEL="$jobs" MAKEFLAGS="-j$jobs"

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
echo "[build-slot] slot $acquired, nice 15, $jobs jobs" >&2

if [[ "$1" == docker && "${2:-}" == run ]]; then
  shift 2
  exec nice -n 15 docker run --cpus "$jobs" --cpu-shares 256 \
    -e CMAKE_BUILD_PARALLEL_LEVEL="$jobs" -e CTEST_PARALLEL_LEVEL="$jobs" -e MAKEFLAGS="-j$jobs" \
    -e TELA_BUILD_SLOT="$acquired" "$@"
fi
exec nice -n 15 "$@"

#!/usr/bin/env bash
# docker, as agent sessions working on tela see it (installed as `docker` in ~/.pi/agent/bin, which pi puts
# first on its sessions' PATH). A session whose pi session file lives under a tela checkout's directory
# (`--home-rob-repos-bob-ms-tela-*`) may start a container or a build only inside a CPU slot
# (scripts/build_slot.sh, `tela-build-slot`, which sets TELA_BUILD_SLOT), so it cannot take vert's CPU
# outside the caps. Every other docker command, and every other session, passes straight through.
set -euo pipefail

real="${TELA_REAL_DOCKER:-/usr/bin/docker}"

tela_session() {
  [[ "${PI_SESSION_FILE:-}" == *"/--home-rob-repos-bob-ms-tela-"* ]]
}

# The first two words after docker's global options: `run`, `container run`, `buildx build`, `compose up`.
words=()
skip=0
for arg in "$@"; do
  if (( skip )); then skip=0; continue; fi
  case "$arg" in
    -c|--context|-H|--host|--config|-l|--log-level|--tlscacert|--tlscert|--tlskey) skip=1 ;;
    -*) ;;
    *) words+=("$arg"); (( ${#words[@]} == 2 )) && break ;;
  esac
done

starts_work() {
  local word
  for word in "${words[@]:0:2}"; do
    case "$word" in run|create|start|build|bake|up) return 0 ;; esac
  done
  return 1
}

if [[ -z "${TELA_BUILD_SLOT:-}" ]] && tela_session && (( ${#words[@]} )) && starts_work; then
  echo "docker ${words[*]} refused: tela work starts containers and builds through tela-build-slot," \
    "which caps them at 6 CPUs at low priority (AGENTS.md, Shared CPU on vert)." >&2
  echo "Run: tela-build-slot docker $*   (inside tela-gpu-dev for a GPU)" >&2
  exit 125
fi
exec "$real" "$@"

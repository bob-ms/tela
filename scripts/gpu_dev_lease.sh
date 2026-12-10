#!/usr/bin/env bash
# Runs one chunk of dev GPU work (a capture, bench, profile or GPU test) on a shared card on vert,
# behind Rob's live renders:
#
#   scripts/gpu_dev_lease.sh --card 5090|4070 --client NAME [--max SECONDS] -- <command> [args...]
#
# - Waits, without taking anything, while the card has a lease waiter (a gen step, ComfyUI, tela
#   or an LLM tenant), its ComfyUI has queued or running work, or another manual lease holds it
#   (gpu-lease lets manual clients share a card, and two dev jobs on one card can run out of VRAM).
# - Then asks for the card with a short wait (it evicts an idle resident tenant). If someone else
#   queued in the meantime and the ask is refused, it goes back to waiting instead of failing.
# - Holds the card for at most --max seconds (default and ceiling 600): the command is killed at
#   the limit and the lease is released. Split longer work into resumable chunks and call this once
#   per chunk, so waiting work gets the card between chunks.
# - `docker exec` does not forward signals: put `timeout <= --max` inside the container as well.
#
# A manual lease outranks ComfyUI's in gpu-lease's queue, so a gen step that starts waiting in the
# seconds between the check and the grant can still go second; the 600 s cap bounds that delay.
set -euo pipefail

card="" client="" max=600 ask_wait=120
api=${GPU_LEASE_API:-http://127.0.0.1:8190}
usage() { echo "usage: gpu_dev_lease.sh --card 5090|4070 --client NAME [--max SECONDS<=600] -- <command> [args...]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case $1 in
    --card) card=$2; shift 2 ;;
    --client) client=$2; shift 2 ;;
    --max) max=$2; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[[ $card == 5090 || $card == 4070 ]] || usage
[[ -n $client && $# -gt 0 ]] || usage
[[ $max =~ ^[0-9]+$ ]] && (( max > 0 && max <= 600 )) || { echo "gpu_dev_lease.sh: --max must be 1-600 seconds" >&2; exit 2; }

# Prints why the card is busy with someone else's work, or nothing when it is free to take.
busy_reason() {
  curl -sS --noproxy '*' -m 10 "$api/v1/cards" | jq -r --arg card "$card" '
    .cards[] | select(.card == $card) |
    ([.waiters[]? | "waiter \(.holder)\(if .client then " (\(.client))" else "" end)"]
     + [.leases[]? | select(.holder == "manual") | "manual lease \(.client // "?")"]
     + [.tenants | to_entries[] | select(.key | startswith("comfyui")) | .value
        | select((.queue.running // 0) + (.queue.pending // 0) > 0 or (.node.executing // false))
        | "ComfyUI has queued or running work"]) | .[0] // empty'
}

wait_until_free() {
  local reason announced=""
  while true; do
    reason=$(busy_reason) || { echo "gpu_dev_lease.sh: cannot read gpu-lease state at $api" >&2; exit 75; }
    [[ -z $reason ]] && return
    [[ $reason != "$announced" ]] && echo "gpu_dev_lease.sh: the $card is wanted ($reason); waiting behind it" >&2
    announced=$reason
    sleep 15
  done
}

# The command leaves this marker when it starts, so a refused ask (gpu-lease-run exits 75 before
# running anything) is told apart from the command's own exit status.
started=$(mktemp -t gpu-dev-lease.XXXXXX)
trap 'rm -f "$started"' EXIT
while true; do
  wait_until_free
  rm -f "$started"
  status=0
  gpu-lease-run --card "$card" --wait "$ask_wait" --client "$client" -- \
    sh -c 'touch "$0"; exec timeout --kill-after=30s "$@"' "$started" "$max" "$@" || status=$?
  [[ $status == 75 && ! -e $started ]] || exit "$status"
  echo "gpu_dev_lease.sh: the ask for the $card was refused; waiting again" >&2
  sleep 5
done

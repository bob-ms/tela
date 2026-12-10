#!/usr/bin/env bash
# Runs one chunk of dev GPU work (a capture, bench, profile or GPU test) on a shared card on vert,
# behind Rob's live renders. Dev work waits; Rob's live renders don't.
#
#   scripts/gpu_dev_lease.sh --card 5090|4070 --client NAME [--max SECONDS] -- <command> [args...]
#
# It takes the card only when all of these hold (the same gate as gen's classifier, gen e010b96):
# - gen has no unfinished picture step for the card (queued, submitted or running), counting only
#   pictures that have moved in the last 2 h, read from gen's picture_steps;
# - gen last submitted or finished a step on the card at least 10 minutes ago, so the gaps between
#   the steps of one picture stay gen's;
# - gpu-lease shows no waiter, no other manual lease (manual clients share a card, and two dev jobs
#   on one card can run out of VRAM), no queued or running ComfyUI work and no running tela tenant.
# The gate is checked again once the lease is granted and before the command starts; if gen moved in
# between, the lease goes straight back and it waits again.
#
# It holds the card for at most --max seconds (default and ceiling 600): the command is killed at
# the limit and the lease is released. Split longer work into resumable chunks, one call per chunk.
# `docker exec` does not forward signals: put `timeout <= --max` inside the container as well, and
# run harnesses in their own `docker run --rm` container, never inside a production one.
set -euo pipefail

self=$(readlink -f "${BASH_SOURCE[0]}")
card="" client="" max=600 ask_wait=120 check_only=0
api=${GPU_LEASE_API:-http://127.0.0.1:8190}
gen_db_container=${GEN_DB_CONTAINER:-bobms-postgres-vert}
quiet_s=${GPU_DEV_QUIET_SECONDS:-600}
usage() { echo "usage: gpu_dev_lease.sh --card 5090|4070 --client NAME [--max SECONDS<=600] -- <command> [args...]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case $1 in
    --card) card=$2; shift 2 ;;
    --client) client=$2; shift 2 ;;
    --max) max=$2; shift 2 ;;
    --check) check_only=1; shift ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[[ $card == 5090 || $card == 4070 ]] || usage
[[ -n $client ]] || usage
(( check_only )) || [[ $# -gt 0 ]] || usage
[[ $max =~ ^[0-9]+$ ]] && (( max > 0 && max <= 600 )) || { echo "gpu_dev_lease.sh: --max must be 1-600 seconds" >&2; exit 2; }

# gen's view: unfinished steps for the card in pictures that moved within 2 h, and seconds since
# gen last submitted or finished a step there. Read-only, through the database container's socket.
gen_reason() {
  local row pending age
  row=$(timeout 15 docker exec -i "$gen_db_container" psql -U gen -d gen -qAt -v ON_ERROR_STOP=1 -v card="$card" <<'SQL'
BEGIN READ ONLY;
SELECT
  (SELECT count(*) FROM picture_steps s
    WHERE s.instance = :'card' AND s.output IS NULL AND s.error IS NULL
      AND EXISTS (SELECT 1 FROM picture_steps m WHERE m.picture_id = s.picture_id
                  AND greatest(m.created_at, m.submitted_at, m.finished_at) > now() - interval '2 hours'))
  || '|' ||
  coalesce((SELECT floor(extract(epoch FROM now() - max(greatest(submitted_at, finished_at))))::bigint
            FROM picture_steps WHERE instance = :'card')::text, '');
COMMIT;
SQL
  ) || { echo "gen's database did not answer"; return; }
  pending=${row%%|*} age=${row#*|}
  [[ $pending =~ ^[0-9]+$ ]] || { echo "gen's database gave an unreadable answer"; return; }
  if (( pending > 0 )); then echo "$pending gen picture step(s) for the $card queued or running"; return; fi
  if [[ -n $age ]] && (( age < quiet_s )); then echo "gen used the $card ${age} s ago"; fi
}

# The lease service's view, ignoring this client's own lease.
lease_reason() {
  local cards
  cards=$(curl -sS --noproxy '*' -m 10 "$api/v1/cards") || { echo "the GPU lease service did not answer"; return; }
  jq -r --arg card "$card" --arg client "$client" '
    .cards[] | select(.card == $card) |
    ([.waiters[]? | "waiter \(.holder)\(if .client then " (\(.client))" else "" end)"]
     + [.leases[]? | select(.holder == "manual" and .client != $client) | "manual lease \(.client // "?")"]
     + [.tenants | to_entries[] | select(.key | startswith("comfyui")) | .value
        | select((.queue.running // 0) + (.queue.pending // 0) > 0 or (.node.executing // false))
        | "ComfyUI has queued or running work"]
     + [.tenants | to_entries[] | select((.key | startswith("tela")) and .value.state == "running") | "\(.key) is running"])
    | .[0] // empty' <<<"$cards"
}

busy_reason() {
  local reason
  reason=$(gen_reason)
  [[ -n $reason ]] || reason=$(lease_reason)
  echo "$reason"
}

if (( check_only )); then
  reason=$(busy_reason)
  [[ -z $reason ]] && exit 0
  echo "gpu_dev_lease.sh: the $card is wanted ($reason); giving it back" >&2
  exit 1
fi

wait_until_free() {
  local reason announced=""
  while true; do
    reason=$(busy_reason)
    [[ -z $reason ]] && return
    [[ $reason != "$announced" ]] && echo "gpu_dev_lease.sh: the $card is wanted ($reason); waiting behind it" >&2
    announced=$reason
    sleep 15
  done
}

# The command leaves this marker when it starts, so a refused ask or a give-back after the re-check
# (both exit 75 before the command runs) is told apart from the command's own exit status.
started=$(mktemp -t gpu-dev-lease.XXXXXX)
trap 'rm -f "$started"' EXIT
while true; do
  wait_until_free
  rm -f "$started"
  status=0
  gpu-lease-run --card "$card" --wait "$ask_wait" --client "$client" -- \
    sh -c '"$1" --check --card "$2" --client "$3" || exit 75; touch "$0"; shift 3; exec timeout --kill-after=30s "$@"' \
    "$started" "$self" "$card" "$client" "$max" "$@" || status=$?
  [[ $status == 75 && ! -e $started ]] || exit "$status"
  echo "gpu_dev_lease.sh: did not get the $card to itself; waiting again" >&2
  sleep 5
done

#!/usr/bin/env bash
# Build tools/krea_probe.cu and run it on one of vert's cards under the GPU lease (Krea 2 plan, stage 0).
#
#   tools/krea_probe.sh 4070|5090 [out-dir]
#
# Writes <out-dir>/<card>.json (default /data/fast/tela/krea-probe). Waits up to a day for the lease, so a
# card held by someone else is never interrupted.
set -euo pipefail

card=${1:?usage: krea_probe.sh 4070|5090 [out-dir]}
out=${2:-/data/fast/tela/krea-probe}
image=nvidia/cuda:12.8.1-devel-ubuntu24.04
src=$(cd "$(dirname "$0")" && pwd)
case $card in
  4070) uuid=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/4070/ {print $2}') ;;
  5090) uuid=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/5090/ {print $2}') ;;
  *) echo "krea_probe.sh: unknown card $card" >&2; exit 2 ;;
esac
mkdir -p "$out"
docker run --rm -v "$src:/src:ro" -v "$out:/out" "$image" \
  nvcc -O2 -std=c++20 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
  /src/krea_probe.cu -lcublasLt -o /out/krea_probe >/dev/null
gpu-lease-run --card "$card" --wait 86400 --client "krea-probe:$card" -- \
  docker run --rm --gpus "\"device=$uuid\"" -v "$out:/out" "$image" bash -c "/out/krea_probe > /out/$card.json"
cat "$out/$card.json"

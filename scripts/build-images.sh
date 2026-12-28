#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
WHAT=${1:-all}
case "$WHAT" in pouw | worker | worker-cuda | miner | all) ;; *) echo "usage: $0 [pouw|worker|worker-cuda|miner|all]" >&2; exit 2 ;; esac

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
git -C "$_root" archive HEAD pouw-node worker | tar -x -C "$T"
mkdir "$T/bombyx"
git -C "$_root/bombyx" archive "$(git -C "$_root" rev-parse HEAD:bombyx)" chain | tar -x -C "$T/bombyx"

build() {
  local log=$1
  shift
  echo "== docker build $* (log: $T/$log)"
  if ! docker build "$@" >"$T/$log" 2>&1; then
    tail -40 "$T/$log"
    echo "BUILD_FAIL: $log" >&2
    trap - EXIT
    exit 1
  fi
}

BUILT=()
ZKPOW_BASE=bombyx-zkpow-base:c205b5e
if [ "$WHAT" = pouw ] || [ "$WHAT" = all ]; then
  if ! docker image inspect "$ZKPOW_BASE" >/dev/null 2>&1; then
    build zkpow-base.log -t "$ZKPOW_BASE" -f "$T/pouw-node/zkpow-base.Dockerfile" "$T/pouw-node"
    BUILT+=("$ZKPOW_BASE")
  fi
  build pouw.log --build-arg "BASE=$ZKPOW_BASE" -t "bombyx-pouw-node:$POUW_TAG" -f "$T/pouw-node/Dockerfile" "$T"
  BUILT+=("bombyx-pouw-node:$POUW_TAG")
fi
if [ "$WHAT" = worker ] || [ "$WHAT" = all ]; then
  require_image "bombyx-pouw-node:$POUW_TAG"
  build worker.log --build-arg "BASE=bombyx-pouw-node:$POUW_TAG" -t "bombyx-worker:$WORKER_TAG" "$T/worker"
  BUILT+=("bombyx-worker:$WORKER_TAG")
fi
if [ "$WHAT" = worker-cuda ]; then
  require_image "bombyx-pouw-node:$POUW_TAG"
  build worker-cuda.log --build-arg "BASE=bombyx-pouw-node:$POUW_TAG" -t "bombyx-worker:$WORKER_TAG-cuda" -f "$T/worker/cuda.Dockerfile" "$T/worker"
  BUILT+=("bombyx-worker:$WORKER_TAG-cuda")
fi
if [ "$WHAT" = miner ] || [ "$WHAT" = all ]; then
  require_image "bombyx-pouw-node:$POUW_TAG"
  build miner.log --build-arg "BASE=bombyx-pouw-node:$POUW_TAG" -t "bombyx-miner:$POUW_TAG" -f "$T/pouw-node/miner.Dockerfile" "$T"
  BUILT+=("bombyx-miner:$POUW_TAG")
fi
echo "built: ${BUILT[*]}"

#!/usr/bin/env bash
set -euo pipefail

# Bombyx One-Click Native Apple Silicon Mac Miner & BYO AI Server Bundle.
# Supports Apple M1/M2/M3/M4 Metal PoUW mining + private OpenAI-compatible BYO inference
# using HF v2 SmoothQuant-calibrated models (Qwen3.5-0.8B / 4B or any supported HF family).

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CACHE=${BOMBYX_CACHE:-"$HOME/.cache/bombyx"}
VENV=${BOMBYX_VENV:-"$CACHE/worker-venv"}
DATA_DIR=${BOMBYX_MAC_DIR:-"$HOME/.bombyx/mac-miner"}
POOL_DEFAULT="pool.devnet.bombyx.network:18460"
POOL_ID_DEFAULT="dbx1qg9mffcy8fe3m3xena7y74t9d6fsyj2jgkm8646ekr5s82n4h2zfq7atx7d"
GATEWAY_DEFAULT="gateway.devnet.bombyx.network:18470"
GATEWAY_ID_DEFAULT="dbx1qe97qhxpfeqj6z32hvv84j7q7rn24qmjkc22ex8z470tearxxkq2q2yhp24"
HF_V2_08B="BombyxNetwork/Qwen3.5-0.8B-bombyx"
HF_V2_4B="BombyxNetwork/Qwen3.5-4B-bombyx"

usage() {
  cat <<'EOF'
Bombyx Apple Silicon Native Miner & BYO AI Server

Usage:
  bombyx-mac.sh doctor                       Check macOS/Metal/Rust/Python readiness
  bombyx-mac.sh init                         Build Metal bombyx-native + prover + Python venv
  bombyx-mac.sh mine [options]               Start native Metal PoUW pool miner
    --pool <host:port>                       Pool endpoint (default: Devnet pool)
    --pool-id <dbx1...>                      Expected pool ID (default: Devnet pool ID)
    --worker <name>                          Worker name (default: hostname)
    --key <path>                             Login key path (auto-created if missing)
  bombyx-mac.sh serve [options]              Start BYO private OpenAI + Metal PoUW server
    --model <0.8b|4b|hf-repo-or-dir>         Model preset or local dir (default: 0.8b HF v2)
    --host <ip> --port <port>                Bind address (default: 127.0.0.1:8000)
    --batch-window-ms <ms>                   Dynamic decode batching window (default: 20)
    --max-batch-size <N>                     Max dynamic batch size (default: 128; >=74 minable)
    --pool <host:port>                       Pool endpoint (default: Devnet pool)
    --worker <name>                          Worker name (default: mac-byo)
    --api-key-file <path>                    Optional Bearer auth key file
EOF
}

check_apple_silicon() {
  if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "error: bombyx-mac.sh requires Apple Silicon macOS (Darwin arm64)." >&2
    exit 1
  fi
}

cmd_doctor() {
  check_apple_silicon
  echo "=== Bombyx Mac Native Doctor ==="
  echo "Chip:   $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
  echo "Memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB unified"
  echo "Disk:   $(df -h "$HOME" | awk 'NR==2{print $4 " free of " $2}')"
  command -v cargo >/dev/null && echo "Rust:   $(rustc --version)" || echo "Rust:   MISSING (install via https://rustup.rs)"
  command -v python3 >/dev/null && echo "Python: $(python3 --version)" || echo "Python: MISSING (brew install python@3.11)"
  if [ -x "$VENV/bin/python3" ]; then
    "$VENV/bin/python3" -c "import bombyx_native; print('Native: OK ->', bombyx_native.device())" 2>/dev/null || echo "Native: NOT BUILT (run: $0 init)"
  else
    echo "Venv:   NOT INITIALIZED (run: $0 init)"
  fi
  [ -x "$CACHE/target-native/release/bombyx-prover-pouw" ] && echo "Prover: OK" || echo "Prover: NOT BUILT (run: $0 init)"
}

ensure_key() {
  local key_path=$1
  mkdir -p "$(dirname "$key_path")"
  if [ ! -f "$key_path" ]; then
    python3 - "$key_path" <<'PY'
import os, secrets, sys
p = sys.argv[1]
fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
try:
    os.write(fd, (secrets.token_hex(32) + "\n").encode("utf-8"))
finally:
    os.close(fd)
print(f"[mac] generated new prover login key at {p} (0600)")
PY
  fi
}

cmd_init() {
  check_apple_silicon
  command -v cargo >/dev/null || { echo "error: rustup/cargo required (https://rustup.rs)" >&2; exit 1; }
  mkdir -p "$CACHE" "$DATA_DIR"
  if [ ! -x "$VENV/bin/python3" ]; then
    echo "[init] creating Python venv at $VENV"
    python3 -m venv "$VENV"
  fi
  echo "[init] installing worker Python dependencies"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -e "$ROOT/worker" huggingface_hub
  echo "[init] building Metal bombyx_native extension"
  PYTHON="$VENV/bin/python3" "$ROOT/worker/macos/build-native.sh" build
  echo "[init] building native Metal bombyx-prover-pouw"
  (
    cd "$CACHE/src/chain/pouw-node"
    CARGO_TARGET_DIR="$CACHE/target-native" cargo build --release --locked --bin bombyx-prover-pouw --features metal
  )
  echo "[init] ready! Run '$0 mine' or '$0 serve --model 0.8b'"
}

resolve_model() {
  local spec=$1
  case "$spec" in
    0.8b)
      local out="$CACHE/models/qwen3.5-0.8b-v2"
      if [ ! -f "$out/model.safetensors" ]; then
        echo "[model] downloading $HF_V2_08B@v2 -> $out" >&2
        "$VENV/bin/python3" - "$HF_V2_08B" "$out" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision="v2", local_dir=sys.argv[2], allow_patterns=["*.json", "model*.safetensors", "*.txt", "*.jinja"], ignore_patterns=["*.bxm", "smoothquant*"])
PY
      fi
      echo "$out"
      ;;
    4b)
      local out="$CACHE/models/qwen3.5-4b-v2"
      if [ ! -f "$out/model.safetensors" ]; then
        echo "[model] downloading $HF_V2_4B@v2 -> $out" >&2
        "$VENV/bin/python3" - "$HF_V2_4B" "$out" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision="v2", local_dir=sys.argv[2], allow_patterns=["*.json", "model*.safetensors", "*.txt", "*.jinja"], ignore_patterns=["*.bxm", "smoothquant*"])
PY
      fi
      echo "$out"
      ;;
    *)
      if [ -d "$spec" ]; then
        echo "$spec"
      else
        local slug
        slug=$(echo "$spec" | tr '/:' '__')
        local out="$CACHE/models/$slug"
        if [ ! -d "$out" ]; then
          echo "[model] downloading $spec -> $out" >&2
          "$VENV/bin/python3" - "$spec" "$out" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
PY
        fi
        echo "$out"
      fi
      ;;
  esac
}

cmd_mine() {
  check_apple_silicon
  local pool=$POOL_DEFAULT pool_id=$POOL_ID_DEFAULT worker key_path="$DATA_DIR/prover.key"
  worker=$(hostname -s | tr -cd 'A-Za-z0-9._-' | cut -c1-32)
  while [ $# -gt 0 ]; do
    case "$1" in
      --pool) pool=$2; shift 2 ;;
      --pool-id) pool_id=$2; shift 2 ;;
      --worker) worker=$2; shift 2 ;;
      --key) key_path=$2; shift 2 ;;
      *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
  done
  local bin="$CACHE/target-native/release/bombyx-prover-pouw"
  [ -x "$bin" ] || cmd_init
  ensure_key "$key_path"
  echo "[mine] starting Apple Silicon Metal PoUW miner -> pool=$pool worker=$worker"
  exec "$bin" --pool "$pool" --pool-id "$pool_id" --key "$key_path" --worker "$worker"
}

cmd_serve() {
  check_apple_silicon
  local model_spec="0.8b" host="127.0.0.1" port="8000" batch_window="20" max_batch="128"
  local pool=$POOL_DEFAULT pool_id=$POOL_ID_DEFAULT worker="mac-byo" key_path="$DATA_DIR/prover.key"
  local api_key_file=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --model) model_spec=$2; shift 2 ;;
      --host) host=$2; shift 2 ;;
      --port) port=$2; shift 2 ;;
      --batch-window-ms) batch_window=$2; shift 2 ;;
      --max-batch-size) max_batch=$2; shift 2 ;;
      --pool) pool=$2; shift 2 ;;
      --pool-id) pool_id=$2; shift 2 ;;
      --worker) worker=$2; shift 2 ;;
      --key) key_path=$2; shift 2 ;;
      --api-key-file) api_key_file=$2; shift 2 ;;
      *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
  done
  [ -x "$VENV/bin/python3" ] || cmd_init
  ensure_key "$key_path"
  local model_dir
  model_dir=$(resolve_model "$model_spec")
  local extra=()
  [ -n "$api_key_file" ] && extra+=(--api-key-file "$api_key_file")
  echo "[serve] launching BYO Metal PoUW server model=$model_dir http://$host:$port (batch_window=${batch_window}ms max_batch=$max_batch)"
  exec env PYTHONPATH="$ROOT/worker" "$VENV/bin/python3" -m bombyx_worker serve \
    --model "$model_dir" \
    --pool "$pool" --pool-id "$pool_id" --key "$key_path" --worker "$worker" \
    --host "$host" --port "$port" \
    --batch-window-ms "$batch_window" --max-batch-size "$max_batch" \
    "${extra[@]}"
}

case "${1:-help}" in
  doctor) shift; cmd_doctor "$@" ;;
  init) shift; cmd_init "$@" ;;
  mine) shift; cmd_mine "$@" ;;
  serve) shift; cmd_serve "$@" ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac

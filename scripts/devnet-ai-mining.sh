#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../bombyx/chain"
source scripts/image-tag.sh
IMG=${IMG:-bombyx-worker:$WORKER_TAG}
require_image "$IMG"
MODEL=${MODEL:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/* | head -1)}
[ -f "$MODEL/tokenizer.json" ] || { echo "model not found: $MODEL"; exit 1; }
cargo build -q --release -p bombyxd -p bombyx-gateway -p bombyx-client
BIN="$PWD/target/release/bombyxd"
GWB="$PWD/target/release/bombyx-gw"
CLB="$PWD/target/release/bombyx-client"
NET=bombyx-devnet-pouw
R=/bombyx/chain/pouw-node/target/release
IRPC=127.0.0.1:18445
POOL=127.0.0.1:18500
C=bam-$$
D="$(mktemp -d)"
P=$((21200 + RANDOM % 400))
RPC=127.0.0.1:$((P+1)); GWA=127.0.0.1:$((P+2)); CA=127.0.0.1:$((P+3))
REPO=$(cd "$MODEL/../.." && pwd)
CMODEL=/hf/snapshots/$(basename "$MODEL")
cleanup() {
  kill $(jobs -p) 2>/dev/null || true
  wait 2>/dev/null || true
  docker exec "$C" sh -c 'cat /tmp/node.log' >"$D/node.log" 2>/dev/null || true
  docker exec "$C" sh -c 'cat /tmp/pool.log' >"$D/pool.log" 2>/dev/null || true
  docker exec "$C" sh -c 'cat /tmp/rand.log' >"$D/rand.log" 2>/dev/null || true
  docker exec "$C" sh -c 'cat /tmp/worker.err' >"$D/worker.err" 2>/dev/null || true
  docker rm -f "$C" >/dev/null 2>&1 || true
  echo "logs kept in $D"
}
trap cleanup EXIT
docker run -d --name "$C" --network none --cap-drop ALL --security-opt no-new-privileges \
  -v "$REPO":/hf:ro "$IMG" sleep infinity >/dev/null
x() { docker exec "$C" "$@"; }
put() { docker exec -i "$C" sh -c "cat > $2" <"$1"; }
check() {
  if [ "$2" = "$3" ]; then echo "  ok  $1 = $2"; else echo "FAIL  $1: got $2, want $3"; exit 1; fi
}
wait_for() {
  local what=$1 secs=$2; shift 2
  for _ in $(seq $((secs / 2))); do "$@" >/dev/null 2>&1 && return 0; sleep 2; done
  echo "TIMEOUT: $what"; exit 1
}

for k in custa prov gw arb; do "$BIN" keygen --out "$D/$k" >/dev/null; put "$D/$k" "/tmp/$k"; done
addr() { "$BIN" address --key "$D/$1"; }
CUSTA=$(addr custa); PROV=$(addr prov); ARB=$(addr arb)
x "$R/bombyxd-pouw" keygen --out /tmp/pool.key >/dev/null
x "$R/bombyxd-pouw" keygen --out /tmp/m1.key >/dev/null
PA=$(x "$R/bombyxd-pouw" address --key /tmp/pool.key)

x sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "$C" "$R/bombyxd-pouw" wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1
echo "== Premine ${PREMINE:-1000} blocks with real certificates until rewards settle"
x "$R/bombyxd-pouw" --data /tmp/n.redb mine --key /tmp/pool.key --blocks "${PREMINE:-1000}" --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw >/dev/null
x sh -c "nohup $R/bombyxd-pouw --data /tmp/n.redb run --json-rpc $IRPC --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw >/tmp/node.log 2>&1 &"
for _ in $(seq 60); do x "$R/bombyxd-pouw" rpc --rpc "$IRPC" --rpc-cookie /tmp/n.cookie getinfo >/dev/null 2>&1 && break; sleep 1; done
docker cp "$C:/tmp/n.cookie" "$D/n.cookie" >/dev/null
python3 scripts/rpc-relay.py "${RPC##*:}" "$C" "${IRPC##*:}" >"$D/relay.log" 2>&1 &
RA=(--rpc "$RPC" --rpc-cookie "$D/n.cookie")
rpc() { "$BIN" rpc "${RA[@]}" "$@"; }
wait_for "relay" 30 rpc getinfo
check "node network via relay" "$(rpc getinfo | jq -r .network)" "$NET"
x sh -c "nohup $R/bombyx-pool-pouw serve --rpc $IRPC --rpc-cookie /tmp/n.cookie --listen $POOL --key /tmp/pool.key --data /tmp/pool.redb --share-shift 4 --fee-bps 100 >/tmp/pool.log 2>&1 &"
sleep 2
x sh -c "nohup $R/bombyx-miner --pool $POOL --pool-id $PA --key /tmp/m1.key --worker rand --plain-shares true --yield-to /tmp/mining.lock >/tmp/rand.log 2>&1 &"

height() { rpc getinfo | jq -r .height; }
spendable() { rpc getutxos "[\"$1\"]" | jq -r '.[] | .amount'; }
bal() { spendable "$1" | awk '{s+=$1} END {print s+0}'; }
coins_ge() { [ "$(spendable "$1" | grep -c . || true)" -ge "$2" ]; }
send() { x "$R/bombyxd-pouw" node-send --rpc "$IRPC" --rpc-cookie /tmp/n.cookie --key /tmp/pool.key --to "$1" --amount "$2" >/dev/null; }
send "$CUSTA" 30; wait_for "customer funded" 600 coins_ge "$CUSTA" 1
send "$PROV" 10; wait_for "provider funded" 600 coins_ge "$PROV" 1
CA0=$(bal "$CUSTA"); P0=$(bal "$PROV")
echo "customer $CA0, provider $P0 atoms at height $(height)"

echo "== Manifest for Qwen3-1.7B"
mkdir -p "$D/model"
cp "$MODEL/tokenizer.json" "$D/model/tokenizer.json"
python3 - "$MODEL" "$D/model" <<'PY'
import hashlib, json, pathlib, sys
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
w = hashlib.sha256()
for f in sorted(src.glob("*.safetensors")):
    with open(f, "rb") as h:
        for b in iter(lambda: h.read(1 << 24), b""):
            w.update(b)
m = {
    "decoding": "greedy non-thinking",
    "eval_suite_hash": "sha256:" + hashlib.sha256(b"none").hexdigest(),
    "kernel_profile": "pouw-int7",
    "max_input_tokens": 4096,
    "max_lines": 8,
    "max_output_tokens": 16,
    "model_weights_hash": "sha256:" + w.hexdigest(),
    "name": "qwen3-1.7b",
    "price_in_per_1k": 1000000000,
    "price_out_per_1k": 1000000000,
    "quantization": "w8a8-int7",
    "runtime": "bombyx-worker-0.1",
    "tokenizer_sha256": hashlib.sha256((src / "tokenizer.json").read_bytes()).hexdigest(),
}
(out / "manifest.json").write_bytes(json.dumps(m, sort_keys=True, separators=(",", ":")).encode())
PY

echo "== Gateway, provider (worker mines while it infers), customer bridge"
"$GWB" serve --data "$D/gw.d" --key "$D/gw" "${RA[@]}" --network "$NET" --listen "$GWA" \
  --manifest "$D/model/manifest.json" --tokenizer "$D/model/tokenizer.json" 2>"$D/gw.log" &
wait_for "gateway up" 30 grep -q "listening on" "$D/gw.log"
WCMD="docker exec -i -e BOMBYX_PLAIN_SHARES=\"\$BOMBYX_PLAIN_SHARES\" $C sh -c 'python3 -m bombyx_worker run --model $CMODEL --max-output-tokens 16 --backend mining --pool $POOL --pool-id $PA --key /tmp/m1.key --worker infer --plain-shares --hold-lock /tmp/mining.lock 2>>/tmp/worker.err'"
mkdir -p "$D/pdir"
"$GWB" provider work --gateway "$GWA" --key "$D/prov" --dir "$D/pdir" --network "$NET" --cmd "$WCMD" --workers 1 \
  --interval-ms 1000 --heartbeat-secs 5 --auto-accept "${RA[@]}" --arbitrator "$ARB" \
  --max-budget 10 --max-bond-ratio 500 --max-bond-total 4 >"$D/provider.log" 2>&1 &
"$CLB" keys create --data "$D/ca" --label script >"$D/ca.apikey"
"$CLB" serve --data "$D/ca" --key "$D/custa" --gateway "$GWA" --network "$NET" "${RA[@]}" --listen "$CA" \
  --provider "$PROV" --arbitrator "$ARB" --bond 2 --deposit 1 --max-penalty 1 \
  --challenge-blocks 20 --review-blocks 60 --arb-blocks 60 \
  --min-budget 8 --max-batch-price 6 --deliver-in 120 --poll-ms 1000 2>"$D/ca.log" &
wait_for "bridge up" 30 grep -q "listening on" "$D/ca.log"
KA=$(cat "$D/ca.apikey")
api() {
  if [ $# -ge 3 ]; then curl -sf -X "$1" -H "Authorization: Bearer $KA" -H 'content-type: application/json' -d "$3" "http://$CA$2"
  else curl -sf -X "$1" -H "Authorization: Bearer $KA" "http://$CA$2"; fi
}

python3 - >"$D/in.jsonl" <<'PY'
import json
for i, t in enumerate([
    "The capital of France is",
    "Write one sentence about the ocean.",
    "What is 2 + 2?",
    "Begin a short poem about autumn leaves.",
    "In Python, how do you reverse a list?",
    "Name the three primary colors.",
    "Translate to French: good morning",
    "Why do quantum computers threaten elliptic-curve signatures?",
], 1):
    print(json.dumps({"custom_id": f"q{i}", "method": "POST", "url": "/v1/chat/completions",
                      "body": {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": t}], "max_tokens": 16}}))
PY

echo "== Customer submits an OpenAI Batch file; the bridge opens an order and accepts the metered result"
F=$(curl -sf -H "Authorization: Bearer $KA" -F purpose=batch -F "file=@$D/in.jsonl" "http://$CA/v1/files" | jq -r .id)
B=$(api POST /v1/batches "{\"input_file_id\":\"$F\",\"endpoint\":\"/v1/chat/completions\",\"completion_window\":\"24h\"}" | jq -r .id)
done_() { api GET "/v1/batches/$B" | jq -e '.status == "completed"'; }
wait_for "batch completed" 1800 done_
api GET "/v1/batches/$B" >"$D/batch.json"
api GET "/v1/files/$(jq -r .output_file_id "$D/batch.json")/content" >"$D/out.jsonl"
check "result lines" "$(jq -s '[.[] | select(.response.status_code == 200 and (.response.body.choices[0].message.content | length) > 0)] | length' "$D/out.jsonl")" 8
check "custom_id order" "$(jq -r .custom_id "$D/out.jsonl" | paste -sd, -)" "$(jq -r .custom_id "$D/in.jsonl" | paste -sd, -)"
jq -r '"  \(.custom_id): \(.response.body.choices[0].message.content | gsub("\n"; " ") | .[0:70])"' "$D/out.jsonl"

api GET /v1/billing >"$D/bill.json"
OA=$(jq -r '.orders[0].order' "$D/bill.json")
METERED=$(jq -r '.batches[0].metered' "$D/bill.json")
put "$D/in.jsonl" /tmp/in.jsonl
put "$D/out.jsonl" /tmp/out.jsonl
WANT=$(x python3 -c "
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('$CMODEL')
n = lambda s: len(tok.encode(s, add_special_tokens=False))
ins = [json.loads(l) for l in open('/tmp/in.jsonl')]
outs = [json.loads(l) for l in open('/tmp/out.jsonl')]
t = 0
for i, o in zip(ins, outs):
    t += (sum(n(m['content']) + 5 for m in i['body']['messages']) + 3) * 1000000000
    t += min(n(o['response']['body']['choices'][0]['message']['content']), i['body']['max_tokens']) * 1000000000
print(-(-t // 1000))
" 2>/dev/null)
check "metered = independent count with the model tokenizer" "$METERED" "$WANT"
check "receipt signed for the metered amount" "$(jq -r '.authorized_unsettled' "$D/bill.json")" "$METERED"

echo "== Inference produced accepted pool shares; the random miner yielded and resumed"
STATS=$(x sh -c "grep WORKER_STATS /tmp/worker.err | tail -1 | sed 's/^WORKER_STATS //'")
echo "  $STATS" | cut -c1-300
python3 -c "import json,sys; s=json.loads(sys.argv[1]); sys.exit(0 if s['accepted'] >= 1 and s['prove_errors'] == 0 and s['mined_gemms'] >= 1 else 1)" "$STATS" \
  || { echo "FAIL: no accepted share from inference"; exit 1; }
echo "  ok  inference shares accepted"
x sh -c 'grep -q "resumed after yielding" /tmp/rand.log' || { echo "FAIL: random miner did not yield"; exit 1; }
echo "  ok  random miner yielded to the batch"

echo "== Cooperative close at the metered amount"
CUM=$(python3 -c "print(f'{$METERED / 10**8:.8f}')")
x "$R/bombyxd-pouw" order sign --key /tmp/custa --order "$OA" --out /tmp/cc close --cumulative "$CUM" >/dev/null
x "$R/bombyxd-pouw" order sign --key /tmp/prov --order "$OA" --out /tmp/pc close --cumulative "$CUM" >/dev/null
x "$R/bombyxd-pouw" order act --rpc "$IRPC" --rpc-cookie /tmp/n.cookie --order "$OA" --wait coop-close --customer /tmp/cc --provider /tmp/pc | sed 's/^/  /'
share() { python3 -c "c=$1; print(c - (-(-c*2//100)) - c//100)"; }
OPEN_FEES=$(awk '/^open fee/{s+=$3} END {print s+0}' "$D/provider.log")
settled() { [ "$(bal "$CUSTA")" = "$((CA0 - METERED))" ]; }
wait_for "customer refund spendable" 300 settled
check "customer net" "$(bal "$CUSTA")" $((CA0 - METERED))
check "provider net" "$(bal "$PROV")" $((P0 - OPEN_FEES + $(share "$METERED")))
echo "PASS AI order served by a mining worker"

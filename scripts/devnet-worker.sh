#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
IMG=${IMG:-bombyx-worker:$WORKER_TAG}
require_image "$IMG"
MODEL=${MODEL:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/* | head -1)}
TOKENS=${TOKENS:-8}
LAYOUT=${LAYOUT:-mixed}
C=bwk-$$
R=/bombyx/chain/pouw-node/target/release
RPC=127.0.0.1:18445
CK=/tmp/n.cookie

[ -f "$MODEL/config.json" ] || { echo "model not found: $MODEL"; exit 1; }
REPO=$(cd "$MODEL/../.." && pwd)
CMODEL=/hf/snapshots/$(basename "$MODEL")
trap 'docker rm -f "$C" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$C" --network none --cap-drop ALL --security-opt no-new-privileges \
  -v "$REPO":/hf:ro "$IMG" sleep infinity >/dev/null
x() { docker exec "$C" "$@"; }

x "$R/bombyxd-pouw" keygen --out /tmp/pay.key >/dev/null
PAY=$(x "$R/bombyxd-pouw" address --key /tmp/pay.key)
x sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "$C" "$R/bombyxd-pouw" wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1
x sh -c "nohup $R/bombyxd-pouw --data /tmp/n.redb run --json-rpc $RPC --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw >/tmp/node.log 2>&1 &"
for _ in $(seq 60); do x "$R/bombyxd-pouw" rpc --rpc "$RPC" --rpc-cookie "$CK" getinfo >/dev/null 2>&1 && break; sleep 1; done

docker exec -i "$C" sh -c 'cat > /tmp/in.jsonl' <<'IN'
{"custom_id":"r1","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"The capital of France is"}]}}
{"custom_id":"r2","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Write one sentence about the ocean:"}]}}
{"custom_id":"r3","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"2 + 2 equals"}]}}
{"custom_id":"r4","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"A short poem about autumn leaves begins with the line"}]}}
{"custom_id":"r5","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"In Python, to reverse a list you can"}]}}
{"custom_id":"r6","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"The three primary colors are"}]}}
{"custom_id":"r7","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Translate to French: good morning"}]}}
{"custom_id":"r8","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Quantum computers threaten elliptic-curve signatures because"}]}}
IN

W="python3 -m bombyx_worker run --model $CMODEL --layout $LAYOUT --max-output-tokens $TOKENS"
echo "== Plain int7 (no mining)"
x sh -c "$W --backend plain </tmp/in.jsonl >/tmp/out_plain.jsonl 2>/tmp/plain.err" || { x tail -20 /tmp/plain.err; exit 1; }
x sh -c "grep WORKER_STATS /tmp/plain.err"
echo "== Mining (solo, node RPC)"
x sh -c "$W --backend mining --rpc $RPC --rpc-cookie $CK --payee $PAY </tmp/in.jsonl >/tmp/out_mine.jsonl 2>/tmp/mine.err" || { x tail -20 /tmp/mine.err; exit 1; }
x sh -c "grep WORKER_STATS /tmp/mine.err"
x sh -c "head -3 /tmp/out_mine.jsonl"

echo "== Checks"
P=$(x sh -c "grep WORKER_STATS /tmp/plain.err | sed 's/^WORKER_STATS //'")
M=$(x sh -c "grep WORKER_STATS /tmp/mine.err | sed 's/^WORKER_STATS //'")
H=$(x "$R/bombyxd-pouw" rpc --rpc "$RPC" --rpc-cookie "$CK" getinfo | sed -n 's/.*"mining_height":\([0-9]*\).*/\1/p')
SAME=$(x sh -c "cmp -s /tmp/out_plain.jsonl /tmp/out_mine.jsonl && echo yes || echo no")
python3 - "$P" "$M" "$H" "$SAME" <<'PY'
import json, sys
p, m, h, same = json.loads(sys.argv[1]), json.loads(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ok = True
def chk(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {detail}")
chk("outputs identical (mining vs plain int7)", same == "yes")
chk("node accepted blocks mined from inference GEMMs", h >= 1 and m["accepted"] >= 1, f"mining_height={h} accepted={m['accepted']}")
chk("no rejected submissions / prove errors", m["rejected"] == 0 and m["prove_errors"] == 0, f"last_error={m['last_error']!r}")
print(f"  int7 GEMMs {m['int7_gemms']}, minable {m['minable_gemms']} "
      f"({100*m['minable_macs']/max(m['int7_macs'],1):.1f}% of int7 MACs); mined {m['mined_gemms']}, tiles {m['tiles']}, hits {m['hits']}")
print(f"  generate: plain {p['generate_s']} s, mining {m['generate_s']} s (x{m['generate_s']/max(p['generate_s'],1e-9):.2f}); "
      f"mining GEMM time {m['mine_secs_total']:.1f} s; proofs {m['proved']} avg {m['prove_secs_total']/max(m['proved'],1):.2f} s")
sys.exit(0 if ok else 1)
PY
echo "PASS inference mining"

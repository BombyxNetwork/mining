#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
IMG=${IMG:-bombyx-worker:$WORKER_TAG}
require_image "$IMG"
MODEL=${MODEL:-$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/* | head -1)}
TOKENS=${TOKENS:-8}
C=bwp-$$
R=/bombyx/chain/pouw-node/target/release
RPC=127.0.0.1:18445
CK=/tmp/n.cookie
POOL=127.0.0.1:18500

[ -f "$MODEL/config.json" ] || { echo "model not found: $MODEL"; exit 1; }
REPO=$(cd "$MODEL/../.." && pwd)
CMODEL=/hf/snapshots/$(basename "$MODEL")
trap 'docker rm -f "$C" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$C" --network none --cap-drop ALL --security-opt no-new-privileges \
  -v "$REPO":/hf:ro "$IMG" sleep infinity >/dev/null
x() { docker exec "$C" "$@"; }

x "$R/bombyxd-pouw" keygen --out /tmp/pool.key >/dev/null
x "$R/bombyxd-pouw" keygen --out /tmp/m1.key >/dev/null
PA=$(x "$R/bombyxd-pouw" address --key /tmp/pool.key)
x sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "$C" "$R/bombyxd-pouw" wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1
x sh -c "nohup $R/bombyxd-pouw --data /tmp/n.redb run --json-rpc $RPC --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw >/tmp/node.log 2>&1 &"
for _ in $(seq 60); do x "$R/bombyxd-pouw" rpc --rpc "$RPC" --rpc-cookie "$CK" getinfo >/dev/null 2>&1 && break; sleep 1; done
x sh -c "nohup $R/bombyx-pool-pouw serve --rpc $RPC --rpc-cookie $CK --listen $POOL --key /tmp/pool.key --data /tmp/pool.redb --share-shift 4 --fee-bps 100 >/tmp/pool.log 2>&1 &"
sleep 2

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

W="python3 -m bombyx_worker run --hold-lock /tmp/mining.lock --model $CMODEL --max-output-tokens $TOKENS --backend mining --pool $POOL --pool-id $PA --key /tmp/m1.key --worker w1 --plain-shares"
for mode in forbid allow; do
  if [ "$mode" = allow ]; then
    echo "== random-matrix miner on the same key, yielding to the worker"
    x sh -c "nohup $R/bombyx-miner --pool $POOL --pool-id $PA --key /tmp/m1.key --worker rand --plain-shares true --yield-to /tmp/mining.lock >/tmp/rand.log 2>&1 &"
    for _ in $(seq 120); do [ "$(x sh -c 'grep -c "^\[prover\] pool height" /tmp/rand.log || true')" -ge 2 ] && break; sleep 1; done
  fi
  echo "== worker joins the pool, BOMBYX_PLAIN_SHARES=$mode"
  x sh -c "BOMBYX_PLAIN_SHARES=$mode $W </tmp/in.jsonl >/tmp/out_$mode.jsonl 2>/tmp/$mode.err" || { x tail -20 "/tmp/$mode.err"; exit 1; }
  x sh -c "grep WORKER_STATS /tmp/$mode.err"
done
if x sh -c "BOMBYX_PLAIN_SHARES=Forbid $W </tmp/in.jsonl >/dev/null 2>/tmp/bad.err"; then
  echo "FAIL: bad BOMBYX_PLAIN_SHARES accepted"; exit 1
fi

BEFORE=$(x sh -c 'grep -c "^\[prover\] pool height" /tmp/rand.log || true')
for _ in $(seq 60); do [ "$(x sh -c 'grep -c "^\[prover\] pool height" /tmp/rand.log || true')" -gt "$BEFORE" ] && break; sleep 1; done
AFTER=$(x sh -c 'grep -c "^\[prover\] pool height" /tmp/rand.log || true')
YIELDS=$(x sh -c 'grep -c "resumed after yielding" /tmp/rand.log || true')
echo "random miner: $BEFORE shares before the last resume check, $AFTER after; $YIELDS pauses"
[ "$YIELDS" -ge 1 ] || { echo "FAIL: random miner did not yield to the worker"; exit 1; }
[ "$AFTER" -gt "$BEFORE" ] || { echo "FAIL: random miner did not resume"; exit 1; }
PAUSE=$(x sh -c 'sed -n "s/.*resumed after yielding \([0-9.]*\)s.*/\1/p" /tmp/rand.log | sort -n | tail -1')
GEN=$(x sh -c "grep WORKER_STATS /tmp/allow.err | sed 's/.*\"generate_s\": \([0-9.]*\).*/\1/'")
echo "longest pause ${PAUSE}s, allow batch generation ${GEN}s"
python3 -c "import sys; sys.exit(0 if float('$PAUSE') >= float('$GEN') else 1)" || { echo "FAIL: random miner ran during inference"; exit 1; }

echo "== Checks"
A=$(x sh -c "grep WORKER_STATS /tmp/allow.err | sed 's/^WORKER_STATS //'")
F=$(x sh -c "grep WORKER_STATS /tmp/forbid.err | sed 's/^WORKER_STATS //'")
SAME=$(x sh -c "cmp -s /tmp/out_allow.jsonl /tmp/out_forbid.jsonl && echo yes || echo no")
python3 - "$A" "$F" "$SAME" <<'PY'
import json, sys
a, f, same = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
ok = True
def chk(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {detail}")
avg = lambda s: s["prove_secs_total"] / max(s["proved"], 1)
chk("outputs identical (allow vs forbid)", same == "yes")
chk("mode flags", a["plain_shares"] is True and f["plain_shares"] is False)
for n, s in (("allow", a), ("forbid", f)):
    stale_only = s["rejected"] == 0 or "stale job" in s["last_error"]
    chk(f"{n}: shares accepted, rejections only stale", s["accepted"] >= 1 and s["prove_errors"] == 0 and stale_only,
        f"accepted={s['accepted']} rejected={s['rejected']} last_error={s['last_error']!r}")
chk("plain shares skip local ZK proving", avg(a) * 5 < avg(f), f"avg seal {avg(a):.3f}s vs ZK {avg(f):.2f}s")
sys.exit(0 if ok else 1)
PY
x sh -c "grep -iE 'prov(e|er).*(fail|error)' /tmp/pool.log" && { echo "FAIL: pool prover errors"; exit 1; }
echo "PASS worker pool plain-share switch"

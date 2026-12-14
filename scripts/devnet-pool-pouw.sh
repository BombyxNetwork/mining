#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
IMG=${IMG:-bombyx-pouw-node:$POUW_TAG}
require_image "$IMG"
MIN_SHARES=${MIN_SHARES:-12}
MIN_BLOCKS=${MIN_BLOCKS:-3}
PLAIN=${PLAIN:-0}
PLAIN_FLAG=""
[ "$PLAIN" = 1 ] && PLAIN_FLAG="--plain-shares"
C=bpp-$$
R=/bombyx/chain/pouw-node/target/release
RPC=127.0.0.1:18445
CK=/tmp/n.cookie
POOL=127.0.0.1:18500

trap 'docker rm -f "$C" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$C" --network none --cap-drop ALL --security-opt no-new-privileges "$IMG" sleep infinity >/dev/null
x() { docker exec "$C" "$@"; }
alive() {
  for p in bombyxd-pouw bombyx-pool-pea bombyx-prover-p; do
    x pgrep -x "$p" >/dev/null || { echo "FATAL: $p died"; x sh -c 'tail -5 /tmp/*.log'; exit 1; }
  done
}
blocks_json() { x "$R/bombyx-pool-pouw" blocks --pool "$POOL"; }

x "$R/bombyxd-pouw" keygen --out /tmp/pool.key >/dev/null
x "$R/bombyxd-pouw" keygen --out /tmp/m1.key >/dev/null
PA=$(x "$R/bombyxd-pouw" address --key /tmp/pool.key)
M1=$(x "$R/bombyxd-pouw" address --key /tmp/m1.key)

x sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "$C" "$R/bombyxd-pouw" wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1
x sh -c "nohup $R/bombyxd-pouw --data /tmp/n.redb run --json-rpc $RPC --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw >/tmp/node.log 2>&1 &"
for _ in $(seq 60); do x "$R/bombyxd-pouw" rpc --rpc "$RPC" --rpc-cookie "$CK" getinfo >/dev/null 2>&1 && break; sleep 1; done
x sh -c "nohup $R/bombyx-pool-pouw serve --rpc $RPC --rpc-cookie $CK --listen $POOL --key /tmp/pool.key --data /tmp/pool.redb --share-shift 4 --fee-bps 100 >/tmp/pool.log 2>&1 &"
sleep 2
x sh -c "nohup $R/bombyx-prover-pouw --pool $POOL --pool-id $PA --key /tmp/m1.key $PLAIN_FLAG >/tmp/prover.log 2>&1 &"
echo "== Node + pool (share target = block target × 2^4) + 1 PoUW pool miner (PLAIN=${PLAIN}); wait for ≥ $MIN_SHARES shares and ≥ $MIN_BLOCKS blocks"
t0=$(date +%s)
for _ in $(seq 1800); do
  alive
  S=$(x sh -c "grep -c 'pool height' /tmp/prover.log || true")
  B=$(x sh -c "grep -c 'Block {' /tmp/prover.log || true")
  [ "${S:-0}" -ge "$MIN_SHARES" ] && [ "${B:-0}" -ge "$MIN_BLOCKS" ] && break
  sleep 1
done
echo "shares $S blocks $B after $(( $(date +%s) - t0 ))s"
[ "${S:-0}" -ge "$MIN_SHARES" ] && [ "${B:-0}" -ge "$MIN_BLOCKS" ] || { echo "TIMEOUT"; exit 1; }
x sh -c "pkill -x bombyx-prover-p" || true
sleep 1

echo "== Check accounting"
STATS=$(x "$R/bombyx-pool-pouw" stats --pool "$POOL" --address "$M1")
BLOCKS=$(blocks_json)
python3 - "$BLOCKS" "$STATS" "$M1" <<'EOF'
import json, sys
blocks, st, m1 = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
ok = True
for b in blocks:
    paid = sum(int(c["amount_atoms"]) for c in b["credits"])
    cons = paid + int(b["pool_atoms"]) == int(b["coinbase_atoms"])
    fee = int(b["pool_atoms"]) >= int(b["coinbase_atoms"]) * 100 // 10000
    print(f"height {b['height']} {b['status']} coinbase {int(b['coinbase_atoms'])} miner {paid} pool {int(b['pool_atoms'])} conserve={cons} fee_ok={fee}")
    ok &= cons and fee and all(c["address"] == m1 for c in b["credits"])
mine = sum(int(c["amount_atoms"]) for b in blocks for c in b["credits"])
held = int(st["pending_atoms"]) + int(st["matured_atoms"]) + int(st["orphaned_atoms"])
print(f"miner shares {st['shares']} credited {mine} stats {held}")
ok &= mine == held and st["shares"] >= 1
sys.exit(0 if ok else 1)
EOF
echo "== Share verification"
echo "pool rejected: $(x sh -c "grep -ci 'rejected' /tmp/prover.log || true")"
x sh -c "grep -o 'seal [0-9.]*s' /tmp/prover.log" | awk '{gsub("s","",$2); s+=$2; n++} END {printf "prover seal n=%d avg=%.2fs\n", n, s/n}'
x sh -c "grep 'pool height' /tmp/prover.log | tail -3"
REJ=$(x sh -c "grep -ci 'rejected' /tmp/prover.log || true")
[ "${REJ:-0}" = 0 ] || { echo "FAIL shares rejected"; exit 1; }
NS=$(x sh -c "grep -c 'Share {' /tmp/prover.log || true")
echo "non-block shares $NS (the share target is 16x easier than the block target; while the initial target is saturated, most shares are blocks)"
echo "pool peak RSS: $(x sh -c 'grep VmHWM "/proc/$(pgrep -o -x bombyx-pool-pea)/status"')"
if [ "$PLAIN" = 1 ]; then
  x sh -c "grep 'pool height' /tmp/prover.log | grep -o 'cert [0-9]* B' | sort -u | head -3"
  BIG=$(x sh -c "grep 'pool height' /tmp/prover.log | grep -oE 'cert [0-9]+ B' | awk '\$2 > 100000' | wc -l")
  [ "${BIG:-0}" = 0 ] || { echo "FAIL: plain miner sent certificate-sized shares"; exit 1; }
  PF=$(x sh -c "grep -c 'pool prover' /tmp/prover.log /tmp/pool.log | awk -F: '{s+=\$2} END {print s+0}'")
  [ "${PF:-0}" = 0 ] || { echo "FAIL: pool prover errors"; exit 1; }
fi
echo "PASS"

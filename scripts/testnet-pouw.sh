#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
IMG=${IMG:-bombyx-pouw-node:$POUW_TAG}
require_image "$IMG"
DUR=${DUR:-600}
NET=bombyx-tn-$$
BIN=/bombyx/chain/pouw-node/target/release/bombyxd-pouw
PROVER=/bombyx/chain/pouw-node/target/release/bombyx-prover-pouw
PORT=18444
RPC=127.0.0.1:18445
CK=/tmp/n.cookie
STARTED=""

HOST_BIN="$(cd "$(dirname "$0")/../bombyx/chain" && pwd)/target/release/bombyxd"
if [ -x "$HOST_BIN" ]; then
  if "$HOST_BIN" --network testnet --data /dev/null info >/dev/null 2>&1; then
    echo "FAIL host bombyxd accepted --network testnet"; exit 1
  fi
  echo "ok: host bombyxd refuses testnet"
fi

cleanup() {
  docker rm -f "btn1-$$" "btn2-$$" "btn3-$$" >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$NET" >/dev/null
for i in 1 2 3; do
  docker run -d --name "btn$i-$$" --network "$NET" --cap-drop ALL --security-opt no-new-privileges "$IMG" sleep infinity >/dev/null
done
ip() { docker inspect -f "{{(index .NetworkSettings.Networks \"$NET\").IPAddress}}" "btn$1-$$"; }
IP1=$(ip 1); IP2=$(ip 2)
x() { local n=$1; shift; docker exec "btn$n-$$" "$@"; }
rpc() { local n=$1; shift; x "$n" "$BIN" --network testnet rpc --rpc "$RPC" --rpc-cookie "$CK" "$@"; }
info() { rpc "$1" getinfo; }
field() { info "$1" | sed -n "s/.*\"$2\":\"\{0,1\}\([0-9A-Za-z_.-]*\).*/\1/p"; }
peers() { rpc "$1" getpeers; }
alive_all() {
  for n in $STARTED; do
    if ! x "$n" pgrep -f "$BIN --network" >/dev/null; then
      echo "FATAL: node n$n died; last log lines:"; x "$n" tail -5 /tmp/node.log; exit 1
    fi
  done
  if ! x 1 pgrep -f "$PROVER" >/dev/null; then
    echo "FATAL: prover died; last log lines:"; x 1 tail -5 /tmp/prover.log; exit 1
  fi
}
wait_for() { local what=$1 secs=$2; shift 2
  for _ in $(seq "$secs"); do alive_all; "$@" && return 0; sleep 1; done; echo "TIMEOUT: $what"; exit 1; }
height_ge() { local h; h=$(field "$1" height 2>/dev/null || echo 0); [ "${h:-0}" -ge "$2" ]; }
mining_ge() { local h; h=$(field "$1" mining_height 2>/dev/null || echo 0); [ "${h:-0}" -ge "$2" ]; }

x 1 "$BIN" --network testnet keygen --out /tmp/k >/dev/null
A1=$(x 1 "$BIN" --network testnet address --key /tmp/k)
x 1 sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "btn1-$$" "$BIN" --network testnet wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1

start() {
  local n=$1; shift
  x "$n" sh -c "nohup $BIN --network testnet --data /tmp/n.redb run --listen 0.0.0.0:$PORT --json-rpc $RPC --allow-private $* >/tmp/node.log 2>&1 &"
  STARTED="$STARTED $n"
}
start 1 --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw
for _ in $(seq 60); do info 1 >/dev/null 2>&1 && break; sleep 1; done
x 1 sh -c "nohup $PROVER --rpc $RPC --rpc-cookie $CK --payee $A1 >/tmp/prover.log 2>&1 &"
sleep 1
x 1 sh -c 'head -3 /tmp/node.log'
start 2 --seed "$IP1:$PORT"

echo "== n1 $IP1 mines with a prover; n2 $IP2 gets seeds only"
t0=$(date +%s)
wait_for "first blocks on n2" 600 mining_ge 2 10
echo "n2 at mining height $(field 2 mining_height) after $(( $(date +%s) - t0 ))s"

echo "== n3 gets seeds only and syncs from scratch"
start 3 --seed "$IP1:$PORT"
H=$(field 1 height)
wait_for "n3 sync" 300 height_ge 3 "$H"
direct() { peers 3 | grep -q "\"addr\":\"$IP2:"; }
wait_for "n3 <-> n2 direct link (learned via Addr)" 120 direct
for i in 1 2 3; do echo "n$i: $(peers "$i")"; done

echo "== Watch ASERT for ${DUR}s (log n3 mining height every 60 s)"
prev=$(field 3 mining_height); tp=$(date +%s); tend=$((tp + DUR))
while [ "$(date +%s)" -lt "$tend" ]; do
  sleep 60; alive_all
  h=$(field 3 mining_height); t=$(date +%s)
  echo "t+$((t - t0))s mining height $h  last-minute $((h - prev)) blocks  ($(python3 -c "print(round(($t-$tp)/max($h-$prev,1),1))") s/block)"
  prev=$h; tp=$t
done

echo "== Tips match"
ok=0
for _ in $(seq 60); do
  T1=$(field 1 tip); T2=$(field 2 tip); T3=$(field 3 tip)
  if [ "$T1" = "$T2" ] && [ "$T2" = "$T3" ]; then ok=1; break; fi
  sleep 1
done
for i in 1 2 3; do echo "n$i $(info "$i")"; done
[ $ok = 1 ] && echo "PASS tips equal" || { echo "FAIL tips differ"; exit 1; }
echo "prover seal: $(x 1 sh -c "grep -o 'seal [0-9.]*s' /tmp/prover.log" | awk '{gsub("s","",$2); s+=$2; n++} END {printf "n=%d avg=%.2fs", n, s/n}')"
echo "last prover lines:"; x 1 tail -3 /tmp/prover.log
echo "bans: $(for i in 1 2 3; do x $i sh -c "grep -c '] ban ' /tmp/node.log || true"; done | paste -sd+ - | bc)"
echo "PASS testnet drill"

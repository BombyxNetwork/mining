#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/image-tag.sh"
IMG=${IMG:-bombyx-pouw-node:$POUW_TAG}
require_image "$IMG"
NET=bombyx-p2p-$$
BIN=/bombyx/chain/pouw-node/target/release/bombyxd-pouw
PROVER=/bombyx/chain/pouw-node/target/release/bombyx-prover-pouw
PORT=18444
RPC=127.0.0.1:18445
CK=/tmp/n.cookie
MINED=${MINED:-20}
STARTED=""

cleanup() {
  docker rm -f "bpn1-$$" "bpn2-$$" "bpn3-$$" >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$NET" >/dev/null
for i in 1 2 3; do
  docker run -d --name "bpn$i-$$" --network "$NET" --cap-drop ALL --security-opt no-new-privileges "$IMG" sleep infinity >/dev/null
done
ip() { docker inspect -f "{{(index .NetworkSettings.Networks \"$NET\").IPAddress}}" "bpn$1-$$"; }
IP1=$(ip 1); IP2=$(ip 2)
x() { local n=$1; shift; docker exec "bpn$n-$$" "$@"; }
rpc() { local n=$1; shift; x "$n" "$BIN" rpc --rpc "$RPC" --rpc-cookie "$CK" "$@"; }
info() { rpc "$1" getinfo; }
field() { info "$1" | sed -n "s/.*\"$2\":\"\{0,1\}\([0-9A-Za-z_.-]*\).*/\1/p"; }
alive_all() {
  for n in $STARTED; do
    if ! x "$n" pgrep -f "$BIN --data" >/dev/null; then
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

x 1 "$BIN" keygen --out /tmp/k >/dev/null
A1=$(x 1 "$BIN" address --key /tmp/k)
x 1 sh -c "printf pw-vote >/tmp/vote.pw"
docker exec -e BOMBYX_WALLET_NEW_PASSWORD=pw-vote "bpn1-$$" "$BIN" wallet vote-key --random --out /tmp/vote.json --kdf-mem-mib 64 >/dev/null 2>&1

start() {
  local n=$1; shift
  x "$n" sh -c "nohup $BIN --data /tmp/n.redb run --listen 0.0.0.0:$PORT --json-rpc $RPC $* >/tmp/node.log 2>&1 &"
  STARTED="$STARTED $n"
}
start 1 --vote-keystore /tmp/vote.json --vote-password-file /tmp/vote.pw
for _ in $(seq 60); do info 1 >/dev/null 2>&1 && break; sleep 1; done
x 1 sh -c "nohup $PROVER --rpc $RPC --rpc-cookie $CK --payee $A1 >/tmp/prover.log 2>&1 &"
start 2 --connect "$IP1:$PORT"
echo "== n1 $IP1 mines with a prover, n2 $IP2 relays, until mining height ${MINED}"
t0=$(date +%s)
wait_for "miner reaches $MINED" 5400 mining_ge 2 "$MINED"
H=$(field 2 height)
echo "n2 relayed ledger height $H (mining height $(field 2 mining_height)) after $(( $(date +%s) - t0 ))s"

echo "== n3 syncs from scratch (connected to n2 only)"
t0=$(python3 -c 'import time;print(time.time())')
start 3 --connect "$IP2:$PORT"
wait_for "n3 sync" 600 height_ge 3 "$H"
echo "n3 synced to ledger height $H in $(python3 -c "import time;print(round(time.time()-$t0,2))")s (incl. startup; every certificate verified)"

echo "== Tips match"
ok=0
for _ in $(seq 30); do
  T1=$(field 1 tip); T2=$(field 2 tip); T3=$(field 3 tip)
  if [ "$T1" = "$T2" ] && [ "$T2" = "$T3" ]; then ok=1; break; fi
  sleep 1
done
for i in 1 2 3; do echo "n$i $(info "$i")"; done
[ $ok = 1 ] && echo "PASS tips equal" || { echo "FAIL tips differ"; exit 1; }
echo "prover seal: $(x 1 sh -c "grep -o 'seal [0-9.]*s' /tmp/prover.log" | awk '{gsub("s","",$2); s+=$2; n++} END {printf "n=%d avg=%.2fs", n, s/n}')"
for i in 1 2 3; do echo "n$i peak RSS: $(x "$i" sh -c 'grep VmHWM "/proc/$(pgrep -o -x bombyxd-pouw)/status"')"; done
echo "prover peak RSS: $(x 1 sh -c 'grep VmHWM "/proc/$(pgrep -o -f bombyx-prover-pouw)/status"')"
echo "prover rejected: $(x 1 sh -c 'grep -c rejected /tmp/prover.log || true')"
echo "bans: $(for i in 1 2 3; do x $i sh -c "grep -c '] ban ' /tmp/node.log || true"; done | paste -sd+ - | bc)"

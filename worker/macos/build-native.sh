#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PYTHON=${PYTHON:-python3}
REPO=https://github.com/pearl-research-labs/pearl.git
COMMIT=c205b5e5737f4ba5a82b37464a9b46d1860519a9
CACHE=${BOMBYX_CACHE:-$HOME/.cache/bombyx}
NODE=$ROOT/pouw-node
sync() {
  rsync -rlpc --delete --exclude target --exclude .git --exclude /pouw-node "$ROOT/bombyx/chain/" "$1/"
  rsync -rlpc --delete --exclude target --exclude /Cargo.toml "$NODE/" "$1/pouw-node/"
}
TAG=$(cat "$NODE"/patches/*.patch | shasum -a 256 | cut -c1-12)
PEARL=$CACHE/pearl-${COMMIT:0:7}-$TAG

if [ ! -s "$PEARL/zk-pow/src/v2/circuit/v2_cache.bin" ]; then
  part=$PEARL.part
  rm -rf "$part"
  src=$(mktemp -d)
  git -C "$src" init -q
  git -C "$src" fetch -q --depth 1 "$REPO" "$COMMIT"
  git -C "$src" checkout -q FETCH_HEAD
  test "$(git -C "$src" rev-parse HEAD)" = "$COMMIT"
  mkdir -p "$part/node/zkpow"
  cp -a "$src"/LICENSE "$src"/plonky2 "$src"/pearl-blake3 "$src"/zk-pow "$part/"
  cp -a "$src/node/zkpow/testdata" "$part/node/zkpow/testdata"
  rm -rf "$src"
  build() { (cd "$part/zk-pow" && cargo run --release --locked --no-default-features --bin build_cache "$@"); }
  build src/v4/api/v4_cache.bin src/v2/circuit/v2_cache.bin src/v1/v1_cache.bin
  for p in "$NODE"/patches/*.patch; do
    patch -d "$part" -p1 --forward --no-backup-if-mismatch -s < "$p"
  done
  build - src/v2/circuit/v2_cache.bin -
  mv "$part" "$PEARL"
fi

SRC=$CACHE/src
mkdir -p "$SRC/chain"
sync "$SRC/chain"
manifest=$(sed "s#\"/pearl/#\"$PEARL/#g" "$NODE/Cargo.toml")
[ "$manifest" = "$(cat "$SRC/chain/pouw-node/Cargo.toml" 2>/dev/null)" ] || printf '%s\n' "$manifest" > "$SRC/chain/pouw-node/Cargo.toml"
export CARGO_TARGET_DIR=$CACHE/target-native
export RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup ${RUSTFLAGS:-}"
cd "$SRC/chain/pouw-node"
case "${1:-build}" in
  test) cargo test --release --locked --features metal --test metal -- "${@:2}" ;;
  clippy) cargo clippy --release --locked --workspace --all-targets --features metal -- -D warnings
          cargo clippy --release --locked --workspace --all-targets -- -D warnings ;;
  build)
    cargo build --release --locked -p bombyx-native --features metal
    site=$("$PYTHON" -c 'import site; print(site.getsitepackages()[0])')
    cp "$CARGO_TARGET_DIR/release/libbombyx_native.dylib" "$site/bombyx_native.abi3.so"
    "$PYTHON" -c "import bombyx_native; print('bombyx_native', bombyx_native.minable(128, 2048, 2048))" ;;
  node) cargo build --release --locked --bin bombyxd-pouw && echo "$CARGO_TARGET_DIR/release/bombyxd-pouw" ;;
  *) echo "usage: build-native.sh [build|test|clippy|node]" >&2; exit 2 ;;
esac

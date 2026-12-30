# syntax=docker/dockerfile:1.7
# Applies pouw-node/patches to the zk-pow base image, rebuilds the v2 verifier cache and fixtures,
# then builds bombyxd-pouw and the prover. Only cargo fetch uses the network.
# Run: docker run --rm --network none bombyx-pouw-node:<tag> <command>
ARG BASE=bombyx-zkpow-base:c205b5e
FROM ${BASE}
ARG RUSTFLAGS=""
ENV RUSTFLAGS=${RUSTFLAGS}

COPY pouw-node/patches /bombyx-patches
WORKDIR /pearl
RUN --network=none set -e; for p in /bombyx-patches/*.patch; do echo "apply $p"; patch -p1 --forward --no-backup-if-mismatch < "$p"; done
WORKDIR /pearl/zk-pow
RUN --network=none cargo run --release --locked --no-default-features --bin build_cache - src/v2/circuit/v2_cache.bin - \
 && ls -l src/v2/circuit/v2_cache.bin
RUN --network=none cargo test --release --locked --features embedded_cache --lib -- --ignored --exact \
      v2::circuit::compat_test::test::test_generate_v2_fixture v2::circuit::compat_test::test::test_generate_moe_fixture \
 && ls -l src/v2/fixtures/

COPY bombyx/chain /bombyx/chain
COPY pouw-node /bombyx/chain/pouw-node
WORKDIR /bombyx/chain/pouw-node
RUN rustup component add clippy && CARGO_NET_OFFLINE=false cargo fetch --locked
ENV CARGO_NET_OFFLINE=true
RUN --network=none test -s /pearl/zk-pow/src/v2/circuit/v2_cache.bin \
 && cargo build --release --locked \
 && cargo test --release --locked --no-run

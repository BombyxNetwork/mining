# syntax=docker/dockerfile:1.7
# Upstream zk-pow proof library (Pearl, ISC, see /pearl/LICENSE) at a pinned commit.
# Only the git and cargo fetch steps use the network; every compile step runs with --network=none.
FROM rust:1-bookworm

ARG PEARL_REPO=https://github.com/pearl-research-labs/pearl.git
ARG PEARL_COMMIT=c205b5e5737f4ba5a82b37464a9b46d1860519a9

WORKDIR /src
RUN git init -q . \
 && git fetch -q --depth 1 "$PEARL_REPO" "$PEARL_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$PEARL_COMMIT" \
 && mkdir -p /pearl/node/zkpow \
 && cp -a LICENSE plonky2 pearl-blake3 zk-pow /pearl/ \
 && cp -a node/zkpow/testdata /pearl/node/zkpow/testdata \
 && rm -rf /src

WORKDIR /pearl/zk-pow
RUN rustup show && cargo fetch --locked

ENV CARGO_NET_OFFLINE=true
RUN --network=none cargo run --release --locked --no-default-features --bin build_cache \
      src/v4/api/v4_cache.bin src/v2/circuit/v2_cache.bin src/v1/v1_cache.bin \
 && ls -l src/v4/api/v4_cache.bin src/v2/circuit/v2_cache.bin src/v1/v1_cache.bin
RUN --network=none cargo test --release --locked --features embedded_cache --lib --no-run

# syntax=docker/dockerfile:1.7
# Miner launcher image on top of bombyx-pouw-node. Build: scripts/build-images.sh miner
# Run: docker run -d -v bombyx-miner:/data bombyx-miner:<tag> --pool <host:port> --pool-id <pool address> --worker rig-a
ARG BASE
FROM ${BASE}

COPY pouw-node/src/bin/bombyx-miner.rs /bombyx/chain/pouw-node/src/bin/bombyx-miner.rs
WORKDIR /bombyx/chain/pouw-node
RUN --network=none cargo build --release --locked --offline --bin bombyx-miner \
 && test -x target/release/bombyx-prover-pouw && test -x target/release/bombyxd-pouw

VOLUME /data
WORKDIR /data
ENTRYPOINT ["/bombyx/chain/pouw-node/target/release/bombyx-miner"]

# Bombyx testnet deployment

Build the PoUW node image from the repository root with the base image specified in `pouw-node/Dockerfile`. Use a reviewed revision for the build context and image tag.

```sh
scripts/build-images.sh pouw
source scripts/image-tag.sh
export BOMBYX_IMAGE=bombyx-pouw-node:$POUW_TAG
cd deploy/testnet
```

## Credentials

Create the node RPC credential once in the Compose directory. The node, pool and prover read the same secret file. The password never appears on the command line.

```sh
(umask 077 && set -C && openssl rand -hex 32 > rpc-password.local)
docker compose --profile solo --profile pool config --quiet
```

For a new pool only, create its identity and payout key once. Existing operators retain the original `bombyx-data` volume, pool ledger and key.

```sh
B=/bombyx/chain/pouw-node/target/release
docker compose run --rm --entrypoint "$B/bombyxd-pouw" node --network testnet keygen --out /data/pool.key
```

## Services

Run a node, optionally with static seeds.

```sh
SEEDS="--seed seed1.example.org:18444" docker compose up -d node
```

For solo mining, set `MINER_ADDRESS` to the receiving address in Bech32m or 64 hexadecimal digits. Keep the receiving key outside the prover. The prover uses about 4 GiB of memory.

```sh
docker compose --profile solo up -d
```

To operate a pool, enable its profile instead. Its command enables automatic payouts.

```sh
docker compose --profile pool up -d
```

Check peers through the authenticated loopback RPC.

```sh
docker compose exec node /bombyx/chain/pouw-node/target/release/bombyxd-pouw --network testnet node-peers --rpc 127.0.0.1:18445 --rpc-user service --rpc-password-file /run/secrets/rpc_password
```

Public ports are 18444 for P2P and 18460 for the pool. Only processes sharing the node network namespace can connect to 127.0.0.1:18445. Rotate the RPC file by recreating the node and enabled profile together. Back up the ledger and keys before upgrading. Keep the data volume when stopping or reverting the stack.

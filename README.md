# Bombyx mining

The PoUW node, prover, pool, miner and inference worker for Bombyx. Blocks are secured by verifiable matrix work, and the worker turns the same work into AI inference.

| Directory | Contents |
| --- | --- |
| [pouw-node](pouw-node/) | `bombyxd-pouw`, `bombyx-prover-pouw`, `bombyx-pool-pouw` and `bombyx-miner`, linked with the zk-pow proof library |
| [worker](worker/) | `bombyx-worker`: inference mining worker |
| [scripts](scripts/) | Image builds and local network checks |
| [deploy/testnet](deploy/testnet/) | Docker Compose deployment of a node, prover and pool |
| `bombyx` | Submodule: the [bombyx](https://github.com/BombyxNetwork/bombyx) node and consensus crates |

## Build the images

The PoUW node is built only in containers. Install Docker and clone with submodules.

```sh
git clone --recurse-submodules https://github.com/BombyxNetwork/mining.git
cd mining
scripts/build-images.sh        # pouw, worker, miner or all (default)
```

Images are built from committed code. Tags come from `scripts/image-tag.sh`. Then follow the [mining guide](https://docs.bombyx.network/guides/mining) to join a pool with `bombyx-miner`.

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the Pearl attribution.

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/logo-dark.svg">
  <img src="assets/readme/logo-light.svg" width="96" height="96" alt="Bombyx logo">
</picture>

<h1>Bombyx Mining</h1>

**Secure the chain with verifiable matrix work, and serve AI inference with the same GPUs.**

[![Release](https://img.shields.io/github/v/release/BombyxNetwork/bombyx?label=bombyx&color=6d4cf5)](https://github.com/BombyxNetwork/bombyx/releases/latest) [![Docker](https://img.shields.io/badge/build-Docker-2496ed.svg)](scripts/build-images.sh) [![Python 3.11+](https://img.shields.io/badge/worker-python%203.11%2B-3776ab.svg)](worker/pyproject.toml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[**Mining guide**](https://docs.bombyx.network/guides/mining) · [Provider guide](https://docs.bombyx.network/guides/ai-service-provider) · [Public devnet](https://docs.bombyx.network/guides/public-devnet) · [Whitepaper](https://bombyx.network/whitepaper)

</div>

## Why mine Bombyx

<table>
<tr><td width="50%" valign="top"><b>Proof of useful work</b><br>Blocks are secured by verifiable int7 matrix work instead of wasted hashes.</td><td width="50%" valign="top"><b>Inference pays too</b><br>The worker turns the same matrix work into model output, so a GPU earns block rewards and service fees.</td></tr>
<tr><td width="50%" valign="top"><b>Pool ready</b><br><code>bombyx-pool-pouw</code> credits accepted shares over an ML-KEM encrypted transport.</td><td width="50%" valign="top"><b>Container builds</b><br>Images are built from committed code and tagged by <code>scripts/image-tag.sh</code>.</td></tr>
</table>

## Get started

<table>
<tr><th width="50%">Build the images</th><th width="50%">Join a pool</th></tr>
<tr><td valign="top">

```sh
git clone --recurse-submodules https://github.com/BombyxNetwork/mining.git
cd mining
scripts/build-images.sh   # pouw, worker, miner or all
```

</td><td valign="top">

Follow the [mining guide](https://docs.bombyx.network/guides/mining) to point `bombyx-miner` at a pool, or the [provider guide](https://docs.bombyx.network/guides/ai-service-provider) to serve inference orders with `bombyx-worker`.

</td></tr>
</table>

## Components

| Directory | Contents |
| --- | --- |
| [pouw-node](pouw-node/) | `bombyxd-pouw`, `bombyx-prover-pouw`, `bombyx-pool-pouw` and `bombyx-miner` |
| [worker](worker/) | `bombyx-worker`, the inference mining worker |
| [scripts](scripts/) | Image builds and local network checks |
| [deploy/testnet](deploy/testnet/) | Docker Compose deployment of a node, prover and pool |
| `bombyx` | Submodule: the [bombyx](https://github.com/BombyxNetwork/bombyx) node and consensus crates |

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the Pearl attribution.

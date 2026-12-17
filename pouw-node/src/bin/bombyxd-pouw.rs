use bombyx_consensus::{Certificate, ConsensusParams, Header, WorkVerifier};
use bombyx_pouw_node::{PouwBackend, PouwProver};
use bombyx_pouw::PouwV2Work;
use bombyxd::{Engine, Network, Result};

struct PouwEngine {
    prover: PouwProver,
}

impl Engine for PouwEngine {
    fn params(&self, net: Network) -> Result<ConsensusParams> {
        Ok(match net {
            Network::Devnet | Network::DevnetPouw => ConsensusParams::devnet_pouw(),
            Network::Testnet => ConsensusParams::testnet(),
        })
    }
    fn verifier(&self) -> Box<dyn WorkVerifier> {
        match PouwBackend::new() {
            Ok(b) => Box::new(PouwV2Work::new(b)),
            Err(e) => {
                eprintln!("error: {e:#}");
                std::process::exit(1);
            }
        }
    }
    fn seal(&self, header: &mut Header) -> Result<Certificate> {
        self.prover.seal(header).map_err(|e| format!("{e:#}"))
    }
}

fn main() {
    bombyxd::main_with(&PouwEngine { prover: PouwProver::new() });
}

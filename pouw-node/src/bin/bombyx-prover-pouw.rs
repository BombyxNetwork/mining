use bombyx_consensus::{Certificate, Header};
use bombyx_primitives::Target;
use bombyx_pouw_node::PouwProver;
use bombyx_prover::{Result, Sealer};

struct PouwSealer(PouwProver);

impl Sealer for PouwSealer {
    fn seal(&self, header: &mut Header, bound: Target) -> Result<Certificate> {
        self.0.seal_bound(header, bound).map_err(|e| format!("{e:#}"))
    }

    fn seal_plain(&self, header: &mut Header, bound: Target) -> Result<Certificate> {
        self.0.seal_plain_bound(header, bound).map_err(|e| format!("{e:#}"))
    }
}

fn main() {
    bombyx_prover::main_with(&PouwSealer(PouwProver::new()));
}

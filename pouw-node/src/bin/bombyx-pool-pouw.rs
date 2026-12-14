use bombyx_consensus::ConsensusParams;
use bombyx_pouw_node::PouwBackend;
use bombyx_pouw_node::plain::PlainBackend;
use bombyx_pool::cli::Backends;
use bombyx_pouw::PouwV2Work;

fn main() {
    bombyx_pool::cli::main_with(ConsensusParams::devnet_pouw().coinbase_maturity, || match PouwBackend::new() {
        Ok(b) => Backends { work: Box::new(PouwV2Work::new(b)), plain: Some(Box::new(PlainBackend::new())) },
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
    });
}

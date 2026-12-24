#![allow(clippy::unwrap_used)]

use std::time::Instant;

use bombyx_chain::{Chain, ChainError, MinedOutcome};
use bombyx_consensus::{BlockError, Certificate, ConsensusParams, MEntry, WorkError};
use bombyx_crypto::{Address, Keypair, SpendPolicy, VoteKeypair};
use bombyx_pouw_node::{PouwBackend, PouwProver};
use bombyx_pouw::{CERT_POUW_V2_PQ, CERT_POUW_V2_PQ_M3B_RETIRED, CERT_POUW_V2_RETIRED, PUBLIC_DATA_LEN, PouwV2Work, statement_commitment};
use bombyx_primitives::Hash48;

const NOW: u64 = 4_000_000_000;

fn chain() -> Chain {
    Chain::open_in_memory(ConsensusParams::devnet_pouw(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap()
}

fn payee() -> Address {
    SpendPolicy::MlDsa65(Keypair::from_seed(&[7; 32]).public_key().clone()).address()
}

fn genesis_m(c: &Chain) -> Hash48 {
    c.tip().unwrap().1.last_mined
}

fn entry(c: &Chain, parent: &Hash48, timestamp: u64) -> MEntry {
    let vote_pk = VoteKeypair::from_seed(&[8; 32]).public_key().clone();
    let (header, coinbase) = c.mined_template(&c.tip().unwrap().0, parent, payee(), vote_pk.key_id(), timestamp).unwrap();
    MEntry { header, coinbase, vote_pk }
}

fn work_err(r: Result<MinedOutcome, ChainError>) -> WorkError {
    match r {
        Err(ChainError::Block(BlockError::Work(e))) => e,
        other => panic!("expected work error, got {other:?}"),
    }
}

#[test]
#[ignore = "requires the upstream proof library and embedding cache; runs only inside Docker"]
fn mine_verify_and_tamper() {
    let miner = chain();
    let prover = PouwProver::new();
    let p = ConsensusParams::devnet_pouw();
    let mut blocks: Vec<(MEntry, Certificate)> = vec![];
    let mut parent = genesis_m(&miner);
    for h in 1..=4u64 {
        let mut e = entry(&miner, &parent, p.genesis_timestamp + 120 * h);
        let t = Instant::now();
        let cert = prover.seal(&mut e.header).unwrap();
        let seal = t.elapsed().as_secs_f64();
        let t = Instant::now();
        assert_eq!(miner.accept_mined(&e, &cert, NOW).unwrap(), MinedOutcome::Accepted);
        println!(
            "POUWE2E height={h} seal_s={seal:.3} accept_ms={:.2} cert_bytes={} block_bytes={}",
            t.elapsed().as_secs_f64() * 1e3,
            cert.proof.len() + 2,
            e.encode_mined(&cert).len()
        );
        assert_eq!(cert.version, CERT_POUW_V2_PQ);
        assert_eq!(cert.proof.len(), PUBLIC_DATA_LEN + 230_712);
        parent = e.id();
        blocks.push((e, cert));
    }

    let node = chain();
    for (e, c) in &blocks[..3] {
        node.accept_mined(e, c, NOW).unwrap();
    }
    let (e, c) = &blocks[3];
    let accept = |e: &MEntry, c: &Certificate| node.accept_mined(e, c, NOW);

    let mut bad = c.clone();
    *bad.proof.last_mut().unwrap() ^= 1;
    let err = work_err(accept(e, &bad));
    assert_eq!(err, WorkError::Proof);
    assert!(err.is_certificate_only());
    let mut bad = c.clone();
    let mid = PUBLIC_DATA_LEN + (bad.proof.len() - PUBLIC_DATA_LEN) / 2;
    bad.proof[mid] ^= 0x40;
    assert_eq!(work_err(accept(e, &bad)), WorkError::Proof);
    let mut bad = c.clone();
    bad.proof.truncate(PUBLIC_DATA_LEN + 100);
    assert_eq!(work_err(accept(e, &bad)), WorkError::Proof);
    let mut bad = c.clone();
    bad.proof[120] ^= 1;
    assert_eq!(work_err(accept(e, &bad)), WorkError::Statement);
    let (mut be, mut bad) = (e.clone(), c.clone());
    bad.proof[120] ^= 1;
    be.header.statement_commitment = statement_commitment(bad.version, &bad.proof[..PUBLIC_DATA_LEN]);
    let err = work_err(accept(&be, &bad));
    assert!(matches!(err, WorkError::Proof | WorkError::Target), "{err:?}");
    let mut be = e.clone();
    be.header.timestamp += 1;
    assert_eq!(work_err(accept(&be, c)), WorkError::Proof);
    assert_eq!(work_err(accept(e, &blocks[2].1)), WorkError::Statement);
    for v in [CERT_POUW_V2_RETIRED, CERT_POUW_V2_PQ_M3B_RETIRED] {
        let (mut be, mut bad) = (e.clone(), c.clone());
        bad.version = v;
        be.header.statement_commitment = statement_commitment(v, &bad.proof[..PUBLIC_DATA_LEN]);
        let err = work_err(accept(&be, &bad));
        assert_eq!(err, WorkError::Version(v));
        assert!(err.is_certificate_only());
    }

    assert_eq!(accept(e, c).unwrap(), MinedOutcome::Accepted);
    assert_eq!(node.mindex(&e.id()).unwrap().unwrap().chainwork, miner.mindex(&e.id()).unwrap().unwrap().chainwork);
}

#[test]
#[ignore = "requires the upstream proof library and embedding cache; runs only inside Docker"]
fn verify_latency() {
    let miner = chain();
    let prover = PouwProver::new();
    let p = ConsensusParams::devnet_pouw();
    let mut e = entry(&miner, &genesis_m(&miner), p.genesis_timestamp + 120);
    let cert = prover.seal(&mut e.header).unwrap();
    let w = PouwV2Work::new(PouwBackend::new().unwrap());
    let mut ms = vec![];
    for _ in 0..15 {
        let t = Instant::now();
        bombyx_consensus::WorkVerifier::verify(&w, &e.header, &cert).unwrap();
        ms.push(t.elapsed().as_micros());
    }
    ms.sort_unstable();
    println!("POUWE2E verify_us p50={} max={}", ms[ms.len() / 2], ms[ms.len() - 1]);
}

#[test]
#[ignore = "requires the upstream proof library and embedding cache; runs only inside Docker"]
fn non_saturated_bound_is_enforced() {
    use bombyx_primitives::{U256, round_to_compact};
    let g = round_to_compact(U256::one() << 232);
    let base = ConsensusParams::devnet_pouw();
    let p = ConsensusParams { genesis_target: g, asert: bombyx_primitives::AsertParams { pow_limit: g, ..base.asert }, ..base };
    let c = Chain::open_in_memory(p.clone(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap();
    let prover = PouwProver::new();
    let bound = g << 18;
    let mut hits_below_quarter = 0;
    let mut parent = genesis_m(&c);
    for h in 1..=4u64 {
        let mut e = entry(&c, &parent, p.genesis_timestamp + 120 * h);
        let t = Instant::now();
        let cert = prover.seal(&mut e.header).unwrap();
        let jackpot = U256::from_little_endian(&cert.proof[116..148]);
        assert!(jackpot <= bound, "jackpot must be within the bound");
        if jackpot <= bound >> 2 {
            hits_below_quarter += 1;
        }
        println!("POUWE2E bound=2^250 height={h} seal_s={:.3} jackpot_log2={}", t.elapsed().as_secs_f64(), jackpot.bits());
        assert_eq!(c.accept_mined(&e, &cert, NOW).unwrap(), MinedOutcome::Accepted);
        parent = e.id();
    }
    println!("POUWE2E hits_below_quarter_bound={hits_below_quarter}/4");
}

#[test]
#[ignore = "requires the upstream proof library and embedding cache; runs only inside Docker"]
fn pool_shares_bind_block_and_check_share_target() {
    use bombyx_consensus::{WorkError, WorkVerifier};
    use bombyx_primitives::{U256, round_to_compact};
    let g = round_to_compact(U256::one() << 232);
    let base = ConsensusParams::devnet_pouw();
    let p = ConsensusParams { genesis_target: g, asert: bombyx_primitives::AsertParams { pow_limit: g, ..base.asert }, ..base };
    let w = PouwV2Work::new(PouwBackend::new().unwrap());
    let c = Chain::open_in_memory(p.clone(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap();
    let prover = PouwProver::new();
    let share = round_to_compact(g << 4);
    let (block_bound, share_bound) = (g << 18, share << 18);
    let mut blocks = 0;
    for i in 0..6u64 {
        let mut e = entry(&c, &genesis_m(&c), p.genesis_timestamp + 120 + i);
        let t = Instant::now();
        let cert = prover.seal_bound(&mut e.header, share).unwrap();
        let jackpot = U256::from_little_endian(&cert.proof[116..148]);
        assert!(jackpot <= share_bound);
        w.verify_share(&e.header, &cert, share).unwrap();
        let is_block = jackpot <= block_bound;
        match w.verify(&e.header, &cert) {
            Ok(()) => assert!(is_block),
            Err(e) => assert_eq!((e, is_block), (WorkError::Target, false)),
        }
        blocks += usize::from(is_block);
        let mut h2 = e.header;
        h2.timestamp += 1;
        assert!(w.verify_share(&h2, &cert, share).is_err());
        println!("POUWE2E share={i} seal_s={:.3} jackpot_log2={} block={is_block}", t.elapsed().as_secs_f64(), jackpot.bits());
    }
    println!("POUWE2E shares=6 blocks={blocks}");
    assert!(prover.seal_bound(&mut entry(&c, &genesis_m(&c), p.genesis_timestamp + 200).header, g >> 1).is_err());
}

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use anyhow::{Context, ensure};
use bombyx_consensus::{Certificate, Header};
use bombyx_primitives::{Target, round_to_compact, target_to_compact};
use bombyx_pouw::{
    BackendError, CERT_POUW_V2_PQ, PUBLIC_DATA_LEN, PouwHeader, PouwV2Backend, encode_certificate, pouw_header,
    statement_commitment,
};
use zk_pow::v2::api::proof::{IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern, PublicProofParams, ZKProof};
use zk_pow::v2::api::seed::SeedDerivation;
use zk_pow::v2::api::{prove, sanity_checks, verify};
use zk_pow::v2::circuit::circuit_utils::CircuitCache;
use zk_pow::v2::circuit::embedded_cache;

pub mod mining;
pub mod plain;

pub const SEED: SeedDerivation = SeedDerivation::Salted;

fn to_zkpow_header(h: &PouwHeader) -> IncompleteBlockHeader {
    IncompleteBlockHeader {
        version: h.version,
        prev_block: h.prev_block,
        merkle_root: h.merkle_root,
        timestamp: h.timestamp,
        nbits: h.nbits,
    }
}

fn embedded_verifier_cache() -> anyhow::Result<CircuitCache> {
    let cache = CircuitCache::from_bytes(embedded_cache::CACHE_DATA).context("embedded v2 cache")?;
    ensure!(!cache.verifier_circuits_2.is_empty(), "embedded v2 verifier cache is empty (build_cache not run?)");
    Ok(cache)
}

pub struct PouwBackend {
    cache: CircuitCache,
}

impl PouwBackend {
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self { cache: embedded_verifier_cache()? })
    }

    fn verify_inner(&self, h: &PouwHeader, bound_nbits: u32, public_data: &[u8], zk_proof: &[u8]) -> Result<(), BackendError> {
        let pp = PublicProofParams::from_wire_bytes(to_zkpow_header(h), SEED, public_data).map_err(|_| BackendError::PublicData)?;
        pp.sanity_check().map_err(|_| BackendError::PublicData)?;
        sanity_checks::check_jackpot_against_nbits(&pp, Some(bound_nbits)).map_err(|_| BackendError::Target)?;
        check_rank_credit(&pp.mining_config, &pp.hash_jackpot(), bound_nbits).map_err(|_| BackendError::Target)?;
        let proof = ZKProof::from_bytes(zk_proof).map_err(|_| BackendError::Proof)?;
        verify::verify_block_cached_circuits_only(&pp, &proof, &self.cache, Some(bound_nbits)).map_err(|_| BackendError::Proof)
    }
}

pub fn check_rank_credit(config: &MiningConfiguration, hash_jackpot: &[u8; 32], bound_nbits: u32) -> anyhow::Result<()> {
    let r = config.rank;
    ensure!(r >= bombyx_pouw::MIN_RANK, "rank {r} below minimum {}", bombyx_pouw::MIN_RANK);
    if usize::from(r) >= sanity_checks::PENALTY_BASE_RANK {
        return sanity_checks::check_rank_penalty(config, hash_jackpot, bound_nbits);
    }
    let bound = sanity_checks::extract_difficulty_bound(bound_nbits, config);
    ensure!(primitive_types::U256::from_little_endian(hash_jackpot) <= bound, "jackpot above rank-credited bound");
    Ok(())
}

impl PouwV2Backend for PouwBackend {
    fn verify(&self, h: &PouwHeader, bound_nbits: u32, public_data: &[u8], zk_proof: &[u8]) -> Result<(), BackendError> {
        catch_unwind(AssertUnwindSafe(|| self.verify_inner(h, bound_nbits, public_data, zk_proof))).unwrap_or(Err(BackendError::Proof))
    }
}

pub const DEVNET_M: usize = 128;
pub const DEVNET_N: usize = 128;
pub const DEVNET_K: u32 = 4096;
pub const DEVNET_RANK: u16 = 128;
const TILE_PATTERN: [u32; 8] = [0, 1, 8, 9, 64, 65, 72, 73];

pub fn devnet_mining_config() -> anyhow::Result<MiningConfiguration> {
    Ok(MiningConfiguration {
        common_dim: DEVNET_K,
        rank: DEVNET_RANK,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        cols_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        moe: None,
    })
}

pub struct PouwProver {
    cache: Mutex<CircuitCache>,
}

impl PouwProver {
    pub fn new() -> Self {
        Self { cache: Mutex::new(CircuitCache::default()) }
    }

    pub fn seal(&self, header: &mut Header) -> anyhow::Result<Certificate> {
        let bound = header.target;
        self.seal_bound(header, bound)
    }

    pub fn seal_bound(&self, header: &mut Header, bound: Target) -> anyhow::Result<Certificate> {
        let job = job_for(header, bound)?;
        let plain = zk_pow::v2::mine::mine_bound(
            DEVNET_M,
            DEVNET_N,
            DEVNET_K as usize,
            job.header,
            devnet_mining_config()?,
            job.bound_nbits,
            SEED,
        )?;
        self.prove_plain(header, &plain)
    }

    pub fn seal_plain_bound(&self, header: &mut Header, bound: Target) -> anyhow::Result<Certificate> {
        let job = job_for(header, bound)?;
        let hit = zk_pow::v2::mine::mine_bound(
            DEVNET_M,
            DEVNET_N,
            DEVNET_K as usize,
            job.header,
            devnet_mining_config()?,
            job.bound_nbits,
            SEED,
        )?;
        plain::seal_plain(header, &hit)
    }

    pub fn prove_plain(&self, header: &mut Header, plain: &zk_pow::v2::ffi::plain_proof::PlainProof) -> anyhow::Result<Certificate> {
        let ph = to_zkpow_header(&pouw_header(header));
        let mut cache = self.cache.lock().map_err(|_| anyhow::anyhow!("prover cache poisoned"))?;
        let r = prove::zk_prove_plain_proof(ph, plain, &mut cache, true, SEED)?;
        let pd: [u8; PUBLIC_DATA_LEN] = r
            .public_data
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("public data is {} bytes, expected {PUBLIC_DATA_LEN}", r.public_data.len()))?;
        header.statement_commitment = statement_commitment(CERT_POUW_V2_PQ, &pd);
        Ok(encode_certificate(&pd, &r.proof_data))
    }
}

pub fn job_for(header: &Header, bound: Target) -> anyhow::Result<mining::Job> {
    ensure!(bound >= header.target && round_to_compact(bound) == bound, "bound must be ≥ block target and compact-exact");
    Ok(mining::Job { header: to_zkpow_header(&pouw_header(header)), bound_nbits: target_to_compact(bound) })
}

impl Default for PouwProver {
    fn default() -> Self {
        Self::new()
    }
}

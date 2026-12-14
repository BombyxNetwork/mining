use std::panic::{AssertUnwindSafe, catch_unwind};

use anyhow::{Context, Result, ensure};
use bombyx_pouw::plain::{LEAF_LEN, PlainShare, PlainShareBackend, TILE_PATTERN, leaf_indices, total_leaves};
use bombyx_pouw::{PUBLIC_DATA_LEN, PouwHeader};
use pearl_blake3::MerkleProof;
use zk_pow::v2::api::plain_proof::parse_plain_proof;
use zk_pow::v2::api::proof::{MMAType, MiningConfiguration, PeriodicPattern, PublicProofParams};
use zk_pow::v2::api::proof_utils::compute_jackpot_hash;
use zk_pow::v2::api::prove;
use zk_pow::v2::circuit::pearl_noise::compute_noise_for_indices;
use zk_pow::v2::circuit::pearl_program::{JACKPOT_SIZE, LROT_PER_TILE};
use zk_pow::v2::ffi::plain_proof::{MatrixMerkleProof, PlainProof};
use zk_pow::v2::mine::compute_job_key;

use crate::{PouwProver, SEED, check_rank_credit, to_zkpow_header};

const CIRCUIT_MIN: i8 = -64;
const CIRCUIT_MAX: i8 = 64;

fn share_config(share: &PlainShare) -> Result<MiningConfiguration> {
    Ok(MiningConfiguration {
        common_dim: share.k,
        rank: share.rank,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        cols_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        moe: None,
    })
}

fn opening(o: &bombyx_pouw::plain::Opening, rows: &[u64], dim: u32, k: u32, job_key: [u8; 32]) -> Result<MatrixMerkleProof> {
    let leaves = leaf_indices(rows, k);
    ensure!(leaves.len() == o.leaves.len(), "leaf count");
    let as_usize = |v: u64| usize::try_from(v).context("index exceeds usize");
    let mut proof = MerkleProof {
        leaf_data: o.leaves.iter().map(|l| l.to_vec()).collect(),
        leaf_indices: leaves.iter().map(|&i| as_usize(i)).collect::<Result<_>>()?,
        total_leaves: as_usize(total_leaves(dim, k))?,
        root: [0; 32],
        siblings: o.siblings.clone(),
    };
    proof.root = proof.compute_root(job_key).context("merkle opening does not reconstruct a root")?;
    Ok(MatrixMerkleProof { proof, row_indices: rows.iter().map(|&r| as_usize(r)).collect::<Result<_>>()? })
}

pub fn to_plain_proof(header: &PouwHeader, share: &PlainShare) -> Result<PlainProof> {
    debug_assert_eq!(LEAF_LEN, pearl_blake3::BLAKE3_CHUNK_LEN);
    let job_key = compute_job_key(&to_zkpow_header(header), &share_config(share)?);
    Ok(PlainProof {
        m: share.m as usize,
        n: share.n as usize,
        k: share.k as usize,
        noise_rank: usize::from(share.rank),
        a: opening(&share.a, &share.a_rows(), share.m, share.k, job_key)?,
        bt: opening(&share.bt, &share.bt_rows(), share.n, share.k, job_key)?,
        moe: None,
    })
}

pub fn evaluate_params(header: &PouwHeader, share: &PlainShare) -> Result<PublicProofParams> {
    let plain = to_plain_proof(header, share)?;
    let (private, mut public) = parse_plain_proof(to_zkpow_header(header), &plain, SEED)?;
    public.sanity_check()?;
    public.sanity_check_private_params(&private)?;
    ensure!(
        private.s_a.iter().chain(&private.s_b).flatten().all(|&v| (CIRCUIT_MIN..=CIRCUIT_MAX).contains(&v)),
        "tile value outside the circuit range [-64, 64]"
    );
    let (c, _, _) = public.compile();
    let noise = compute_noise_for_indices(c.k, c.r, c.commitment_hash, &c.a_rows_indices, &c.b_cols_indices);
    let mut acc = vec![vec![0i32; c.w]; c.h];
    let mut jackpot = [0u32; JACKPOT_SIZE];
    for ll in (c.r..=c.k).step_by(c.r) {
        for (u, row) in acc.iter_mut().enumerate() {
            for (v, cell) in row.iter_mut().enumerate() {
                for l in ll - c.r..ll {
                    *cell += (i32::from(private.s_a[u][l]) + i32::from(noise.a[u][l])) * (i32::from(private.s_b[v][l]) + i32::from(noise.b[v][l]));
                }
            }
        }
        let x = acc.iter().flatten().fold(0u32, |a, &x| a ^ x as u32);
        let tid = (ll / c.r - 1) % JACKPOT_SIZE;
        jackpot[tid] = jackpot[tid].rotate_left(LROT_PER_TILE) ^ x;
    }
    *public.hash_jackpot_mut() = compute_jackpot_hash(&jackpot, c.commitment_hash.1);
    Ok(public)
}

pub fn evaluate(header: &PouwHeader, share: &PlainShare) -> Result<[u8; PUBLIC_DATA_LEN]> {
    let pd = evaluate_params(header, share)?.to_wire_bytes()?;
    pd.as_slice().try_into().map_err(|_| anyhow::anyhow!("public data is {} bytes", pd.len()))
}

pub fn meets(header: &PouwHeader, public_data: &[u8; PUBLIC_DATA_LEN], bound_nbits: u32) -> Result<()> {
    let pp = PublicProofParams::from_wire_bytes(to_zkpow_header(header), SEED, public_data)?;
    pp.sanity_check()?;
    zk_pow::v2::api::sanity_checks::check_jackpot_against_nbits(&pp, Some(bound_nbits))?;
    check_rank_credit(&pp.mining_config, &pp.hash_jackpot(), bound_nbits)
}

pub fn from_plain_proof(p: &PlainProof) -> Result<PlainShare> {
    ensure!(p.moe.is_none(), "MoE plain shares are not supported");
    let off = |rows: &[usize]| -> Result<u32> {
        let t = u32::try_from(*rows.first().context("empty tile")?)?;
        ensure!(rows.len() == 8 && rows.iter().zip(TILE_PATTERN).all(|(&r, d)| r as u64 == u64::from(t) + u64::from(d)), "tile is not the fixed pattern");
        Ok(t)
    };
    let conv = |m: &MatrixMerkleProof| -> Result<bombyx_pouw::plain::Opening> {
        Ok(bombyx_pouw::plain::Opening {
            leaves: m.proof.leaf_data.iter().map(|l| l.as_slice().try_into().context("leaf length")).collect::<Result<_>>()?,
            siblings: m.proof.siblings.clone(),
        })
    };
    let share = PlainShare {
        m: u32::try_from(p.m)?,
        n: u32::try_from(p.n)?,
        k: u32::try_from(p.k)?,
        rank: u16::try_from(p.noise_rank)?,
        t_rows: off(&p.a.row_indices)?,
        t_cols: off(&p.bt.row_indices)?,
        a: conv(&p.a)?,
        bt: conv(&p.bt)?,
    };
    PlainShare::decode(&share.encode()).map_err(|e| anyhow::anyhow!("not a canonical plain share: {e}"))
}

pub fn seal_plain(header: &mut bombyx_consensus::Header, hit: &PlainProof) -> Result<bombyx_consensus::Certificate> {
    let share = from_plain_proof(hit)?;
    let pd = evaluate(&bombyx_pouw::pouw_header(header), &share)?;
    header.statement_commitment = bombyx_pouw::statement_commitment(bombyx_pouw::CERT_POUW_V2_PQ, &pd);
    Ok(bombyx_consensus::Certificate { version: bombyx_pouw::plain::SHARE_PLAIN, proof: share.encode() })
}

pub struct PlainBackend {
    prover: PouwProver,
}

impl PlainBackend {
    pub fn new() -> Self {
        Self { prover: PouwProver::new() }
    }
}

impl Default for PlainBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err(anyhow::anyhow!("proof library panicked")))
}

impl PlainShareBackend for PlainBackend {
    fn evaluate(&self, header: &PouwHeader, share: &PlainShare) -> Result<[u8; PUBLIC_DATA_LEN], &'static str> {
        guarded(|| evaluate(header, share)).map_err(|_| "plain witness rejected")
    }

    fn meets(&self, header: &PouwHeader, public_data: &[u8; PUBLIC_DATA_LEN], bound_nbits: u32) -> bool {
        guarded(|| meets(header, public_data, bound_nbits)).is_ok()
    }

    fn prove(&self, header: &PouwHeader, share: &PlainShare) -> Result<([u8; PUBLIC_DATA_LEN], Vec<u8>), String> {
        guarded(|| {
            let plain = to_plain_proof(header, share)?;
            let mut cache = self.prover.cache.lock().map_err(|_| anyhow::anyhow!("prover cache poisoned"))?;
            let r = prove::zk_prove_plain_proof(to_zkpow_header(header), &plain, &mut cache, true, SEED)?;
            let pd: [u8; PUBLIC_DATA_LEN] = r.public_data.as_slice().try_into().context("public data length")?;
            Ok((pd, r.proof_data))
        })
        .map_err(|e| format!("{e:#}"))
    }
}

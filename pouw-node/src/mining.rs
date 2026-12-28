use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, ensure};
use primitive_types::U256;
use rayon::prelude::*;
use zk_pow::v2::api::proof::{IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern};
use zk_pow::v2::api::proof_utils::compute_jackpot_hash;
use zk_pow::v2::api::sanity_checks::extract_difficulty_bound;
use zk_pow::v2::circuit::pearl_noise::{
    SEED_LABEL_A, SEED_LABEL_B, generate_permutation_matrix, generate_uniform_random_matrix,
};
use zk_pow::v2::circuit::pearl_program::{JACKPOT_SIZE, LROT_PER_TILE};
pub use zk_pow::v2::ffi::plain_proof::{MatrixMerkleProof, PlainProof};
use pearl_blake3::{BLAKE3_CHUNK_LEN, blake3_digest};
use zk_pow::v2::mine::compute_job_key;

use crate::{SEED, check_rank_credit};

#[cfg(all(gpu, target_os = "macos"))]
use bombyx_metal as gpu;
#[cfg(all(gpu, target_os = "linux"))]
pub use bombyx_cuda as gpu;

pub const RANK_SMALL: usize = 64;
pub const RANK_LARGE: usize = 128;

pub fn rank_for_k(k: usize) -> usize {
    if k < 16 * RANK_LARGE { RANK_SMALL } else { RANK_LARGE }
}
pub const TILE_PATTERN: [u32; 8] = [0, 1, 8, 9, 64, 65, 72, 73];
pub const INT7_MIN: i8 = -64;
pub const INT7_MAX: i8 = 63;

pub fn mining_config(k: usize) -> Result<MiningConfiguration> {
    Ok(MiningConfiguration {
        common_dim: u32::try_from(k).context("k")?,
        rank: u16::try_from(rank_for_k(k)).context("rank")?,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        cols_pattern: PeriodicPattern::from_list(&TILE_PATTERN)?,
        moe: None,
    })
}

pub fn minable(m: usize, n: usize, k: usize) -> bool {
    let max_off = *TILE_PATTERN.last().unwrap_or(&0) as usize;
    let r = rank_for_k(k);
    k.is_multiple_of(64) && k >= (16 * r).max(1024) && k <= (4 * r * r).min(1 << 16) && m > max_off && n > max_off
}

pub fn full_tiles(pattern: &PeriodicPattern, dim: usize) -> Vec<Vec<usize>> {
    let base: Vec<usize> = pattern.to_list().iter().map(|&i| i as usize).collect();
    let max = base.iter().copied().max().unwrap_or(0);
    (0..dim)
        .filter(|&o| o + max < dim && pattern.offset_is_valid(o as u32))
        .map(|o| base.iter().map(|&d| o + d).collect())
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    pub a_rows: Vec<usize>,
    pub b_cols: Vec<usize>,
    pub jackpot: [u32; JACKPOT_SIZE],
    pub jackpot_hash: [u8; 32],
    pub hit: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub header: IncompleteBlockHeader,
    pub bound_nbits: u32,
}

pub struct GemmOutcome {
    pub c: Vec<i32>,
    pub tiles: Vec<Tile>,
    pub hits: Vec<PlainProof>,
}

pub struct Weights {
    bt: Vec<i8>,
    n: usize,
    k: usize,
    noise: Mutex<Option<Arc<BNoise>>>,
    #[cfg(gpu)]
    gpu: std::sync::OnceLock<Option<gpu::Weights>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

#[cfg(all(gpu, target_os = "macos"))]
const GPU_KIND: &str = "Metal";
#[cfg(all(gpu, target_os = "linux"))]
const GPU_KIND: &str = "CUDA";

#[cfg(gpu)]
fn device() -> Option<&'static gpu::Device> {
    static DEVICE: std::sync::OnceLock<Option<gpu::Device>> = std::sync::OnceLock::new();
    DEVICE
        .get_or_init(|| {
            if std::env::var("BOMBYX_DEVICE").as_deref() == Ok("cpu") {
                return None;
            }
            gpu::Device::new().map_err(|e| eprintln!("[mining] {GPU_KIND} unavailable, using the CPU: {e}")).ok()
        })
        .as_ref()
}

pub fn backend() -> Backend {
    #[cfg(gpu)]
    if device().is_some() {
        return Backend::Gpu;
    }
    Backend::Cpu
}

pub fn device_name() -> String {
    #[cfg(gpu)]
    if let Some(d) = device() {
        return format!("{}:{}", GPU_KIND.to_lowercase(), d.name);
    }
    "cpu".into()
}

struct BNoise {
    job_key: [u8; 32],
    raw_hash: [u8; 32],
    seed: [u8; 32],
    e_bl: Vec<u32>,
    e_br_t: Vec<Vec<i8>>,
}

impl Weights {
    pub fn new(bt: Vec<i8>, n: usize, k: usize) -> Result<Self> {
        ensure!(n > 0 && k > 0, "empty weights");
        ensure!(k <= 1 << 16, "k ≤ 65536 keeps i32 accumulation exact");
        ensure!(bt.len() == n.checked_mul(k).context("n*k")?, "Bᵀ must be n×k");
        ensure!(bt.iter().all(is_int7), "weights must be int7");
        Ok(Self {
            bt,
            n,
            k,
            noise: Mutex::new(None),
            #[cfg(gpu)]
            gpu: std::sync::OnceLock::new(),
        })
    }

    fn b_noise(&self, job_key: &[u8; 32]) -> Arc<BNoise> {
        let mut slot = self.noise.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(b) = slot.as_ref().filter(|b| &b.job_key == job_key) {
            return b.clone();
        }
        let raw_hash = blake3_digest(&padded(&self.bt), Some(*job_key));
        let (_, hash_b) = SEED.bind_roots(&raw_hash, &raw_hash, 0, self.n as u32);
        let seed = blake3_digest(&[&job_key[..], &hash_b[..]].concat(), None);
        let e_bl = generate_permutation_matrix(&SEED_LABEL_B, &seed, self.k, rank_for_k(self.k));
        let e_br_t = uniform_rows(&SEED_LABEL_B, &seed, self.n, rank_for_k(self.k));
        let b = Arc::new(BNoise { job_key: *job_key, raw_hash, seed, e_bl, e_br_t });
        *slot = Some(b.clone());
        b
    }

    #[cfg(gpu)]
    fn on_gpu(&self, b: Backend) -> Option<(&'static gpu::Device, &gpu::Weights)> {
        if b != Backend::Gpu {
            return None;
        }
        let d = device()?;
        self.gpu.get_or_init(|| d.weights(&self.bt, self.n, self.k).ok()).as_ref().map(|w| (d, w))
    }

    #[cfg(all(gpu, target_os = "linux"))]
    pub fn cuda(&self) -> Option<(&'static gpu::Device, &gpu::Weights)> {
        self.on_gpu(Backend::Gpu)
    }

    pub fn uses_gpu(&self) -> bool {
        #[cfg(gpu)]
        return self.on_gpu(Backend::Gpu).is_some();
        #[cfg(not(gpu))]
        false
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }
}

fn padded(x: &[i8]) -> Vec<u8> {
    pearl_blake3::pad_to_chunk_boundary(&x.iter().map(|&v| v as u8).collect::<Vec<u8>>())
}

fn uniform_rows(label: &[u8; 32], seed: &[u8; 32], rows: usize, r: usize) -> Vec<Vec<i8>> {
    let idx: Vec<usize> = (0..rows).collect();
    idx.par_chunks(64).flat_map_iter(|c| generate_uniform_random_matrix(label, seed, c, r)).collect()
}

fn is_int7(v: &i8) -> bool {
    (INT7_MIN..=INT7_MAX).contains(v)
}

fn check_a(a: &[i8], m: usize, k: usize) -> Result<()> {
    ensure!(m > 0, "empty GEMM");
    ensure!(a.len() == m.checked_mul(k).context("m*k")?, "A must be m×k");
    ensure!(a.iter().all(is_int7), "activations must be int7");
    Ok(())
}

const COL_BLOCK: usize = 16;

pub const GPU_PLAIN_MIN_M: usize = if cfg!(target_os = "linux") { 1 } else { 32 };

fn plain_backend(b: Backend, m: usize) -> Backend {
    if m < GPU_PLAIN_MIN_M { Backend::Cpu } else { b }
}

pub fn plain_gemm(a: &[i8], w: &Weights, m: usize) -> Result<Vec<i32>> {
    plain_gemm_on(plain_backend(backend(), m), a, w, m)
}

pub fn plain_gemm_on(b: Backend, a: &[i8], w: &Weights, m: usize) -> Result<Vec<i32>> {
    check_a(a, m, w.k)?;
    #[cfg(gpu)]
    if let Some((d, g)) = w.on_gpu(b) {
        return d.plain(a, m, g).map_err(anyhow::Error::msg);
    }
    let _ = b;
    let (n, k) = (w.n, w.k);
    let mut ct = vec![0i32; n * m];
    ct.par_chunks_mut(COL_BLOCK * m).enumerate().for_each(|(blk, out)| {
        for (jj, col) in out.chunks_mut(m).enumerate() {
            let j = blk * COL_BLOCK + jj;
            let b = &w.bt[j * k..(j + 1) * k];
            for (i, o) in col.iter_mut().enumerate() {
                *o = dot_i8(&a[i * k..(i + 1) * k], b);
            }
        }
    });
    let mut c = vec![0i32; m * n];
    for (j, col) in ct.chunks(m).enumerate() {
        for (i, &v) in col.iter().enumerate() {
            c[i * n + j] = v;
        }
    }
    Ok(c)
}

fn dot_i8(x: &[i8], y: &[i8]) -> i32 {
    x.iter().zip(y).map(|(&p, &q)| i32::from(p) * i32::from(q)).sum()
}

fn dot_i64(x: &[i64], y: &[i8]) -> i64 {
    x.iter().zip(y).map(|(&p, &q)| p * i64::from(q)).sum()
}

#[allow(clippy::too_many_arguments)]
pub fn noised_transcript(
    a_noised: &[i8],
    b_noised_t: &[i8],
    m: usize,
    n: usize,
    k: usize,
    r: usize,
    row_tiles: &[Vec<usize>],
    col_tiles: &[Vec<usize>],
) -> (Vec<i32>, Vec<[u32; JACKPOT_SIZE]>) {
    assert!(a_noised.len() == m * k && b_noised_t.len() == n * k && r > 0 && k <= 1 << 16);
    let mut in_tile = vec![false; m];
    row_tiles.iter().flatten().for_each(|&i| in_tile[i] = true);
    let singles: Vec<[usize; 1]> = (0..m).filter(|&i| !in_tile[i]).map(|i| [i]).collect();
    let groups: Vec<(Option<usize>, &[usize])> = row_tiles
        .iter()
        .enumerate()
        .map(|(t, rows)| (Some(t), rows.as_slice()))
        .chain(singles.iter().map(|s| (None, s.as_slice())))
        .collect();

    let chunks = k / r;
    let results: Vec<(Vec<i32>, Vec<[u32; JACKPOT_SIZE]>)> = groups
        .par_iter()
        .map(|&(tile_row, rows)| {
            let mut acc = vec![0i32; rows.len() * n];
            let add = |lo: usize, hi: usize, acc: &mut [i32]| {
                for (u, &i) in rows.iter().enumerate() {
                    let ar = &a_noised[i * k + lo..i * k + hi];
                    for (j, out) in acc[u * n..(u + 1) * n].iter_mut().enumerate() {
                        *out += dot_i8(ar, &b_noised_t[j * k + lo..j * k + hi]);
                    }
                }
            };
            let mut jackpots = vec![[0u32; JACKPOT_SIZE]; if tile_row.is_some() { col_tiles.len() } else { 0 }];
            for ch in 0..chunks {
                add(ch * r, (ch + 1) * r, &mut acc);
                let tid = ch % JACKPOT_SIZE;
                for (jp, cols) in jackpots.iter_mut().zip(col_tiles) {
                    let mut x = 0u32;
                    for u in 0..rows.len() {
                        for &j in cols {
                            x ^= acc[u * n + j] as u32;
                        }
                    }
                    jp[tid] = jp[tid].rotate_left(LROT_PER_TILE) ^ x;
                }
            }
            add(chunks * r, k, &mut acc);
            (acc, jackpots)
        })
        .collect();

    let mut c = vec![0i32; m * n];
    let mut tiles = vec![[0u32; JACKPOT_SIZE]; row_tiles.len() * col_tiles.len()];
    for (&(tile_row, rows), (acc, jps)) in groups.iter().zip(results) {
        for (u, &i) in rows.iter().enumerate() {
            c[i * n..(i + 1) * n].copy_from_slice(&acc[u * n..(u + 1) * n]);
        }
        if let Some(t) = tile_row {
            tiles[t * col_tiles.len()..(t + 1) * col_tiles.len()].copy_from_slice(&jps);
        }
    }
    (c, tiles)
}

pub fn mine_gemm(job: &Job, a: &[i8], w: &Weights, m: usize, max_proofs: usize) -> Result<GemmOutcome> {
    mine_gemm_on(backend(), job, a, w, m, max_proofs)
}

type Scored = ([u32; JACKPOT_SIZE], [u8; 32], bool);

pub fn mine_gemm_on(b: Backend, job: &Job, a: &[i8], w: &Weights, m: usize, max_proofs: usize) -> Result<GemmOutcome> {
    let (bt, n, k) = (w.bt.as_slice(), w.n, w.k);
    if !minable(m, n, k) {
        return Ok(GemmOutcome { c: plain_gemm_on(plain_backend(b, m), a, w, m)?, tiles: Vec::new(), hits: Vec::new() });
    }
    check_a(a, m, k)?;
    let config = mining_config(k)?;
    let r = rank_for_k(k);
    let job_key = compute_job_key(&job.header, &config);
    let row_tiles = full_tiles(&config.rows_pattern, m);
    let col_tiles = full_tiles(&config.cols_pattern, n);
    let bound = extract_difficulty_bound(job.bound_nbits, &config);

    #[cfg(gpu)]
    let gpu = w.on_gpu(b);
    #[cfg(not(gpu))]
    let gpu: Option<((), ())> = None;
    let (c, scored): (Vec<i32>, Vec<Scored>) = match gpu {
        #[cfg(gpu)]
        Some((d, g)) => {
            let mut le = [0u8; 32];
            bound.to_little_endian(&mut le);
            let o = d.mine(&job_key, &le, a, m, g, r, &row_tiles, &col_tiles).map_err(anyhow::Error::msg)?;
            ensure!(o.jackpots.len() == row_tiles.len() * col_tiles.len(), "GPU returned the wrong tile count");
            (o.c, o.jackpots.into_iter().zip(o.hashes).zip(o.hits).map(|((j, h), x)| (j, h, x)).collect())
        }
        _ => cpu_core(&job_key, bound, a, w, m, &row_tiles, &col_tiles)?,
    };

    let mut tiles = Vec::with_capacity(scored.len());
    for (t, (jackpot, jackpot_hash, below)) in scored.into_iter().enumerate() {
        let (rt, ct) = (t / col_tiles.len(), t % col_tiles.len());
        let hit = below && check_rank_credit(&config, &jackpot_hash, job.bound_nbits).is_ok();
        tiles.push(Tile { a_rows: row_tiles[rt].clone(), b_cols: col_tiles[ct].clone(), jackpot, jackpot_hash, hit });
    }

    let picked: Vec<&Tile> = tiles.iter().filter(|t| t.hit).take(max_proofs).collect();
    let hits = if picked.is_empty() {
        Vec::new()
    } else {
        let a_tree = pearl_blake3::MerkleTree::new(&padded(a), job_key);
        let b_tree = pearl_blake3::MerkleTree::new(&padded(bt), job_key);
        let open = |tree: &pearl_blake3::MerkleTree, idx: &[usize], rows: usize| -> Result<MatrixMerkleProof> {
            let leaves = pearl_blake3::MerkleTree::compute_leaf_indices_from_rows(idx, (rows, k), BLAKE3_CHUNK_LEN)?;
            Ok(MatrixMerkleProof { proof: tree.get_multileaf_proof(&leaves), row_indices: idx.to_vec() })
        };
        picked
            .iter()
            .map(|t| {
                Ok(PlainProof { m, n, k, noise_rank: r, a: open(&a_tree, &t.a_rows, m)?, bt: open(&b_tree, &t.b_cols, n)?, moe: None })
            })
            .collect::<Result<_>>()?
    };
    Ok(GemmOutcome { c, tiles, hits })
}

fn cpu_core(
    job_key: &[u8; 32],
    bound: U256,
    a: &[i8],
    w: &Weights,
    m: usize,
    row_tiles: &[Vec<usize>],
    col_tiles: &[Vec<usize>],
) -> Result<(Vec<i32>, Vec<Scored>)> {
    let (bt, n, k) = (w.bt.as_slice(), w.n, w.k);
    let r = rank_for_k(k);
    let bn = w.b_noise(job_key);
    let (e_bl, e_br_t) = (&bn.e_bl, &bn.e_br_t);
    let (hash_a, _) = SEED.bind_roots(&blake3_digest(&padded(a), Some(*job_key)), &bn.raw_hash, m as u32, n as u32);
    let a_seed = blake3_digest(&[&bn.seed[..], &hash_a[..]].concat(), None);
    let e_al = uniform_rows(&SEED_LABEL_A, &a_seed, m, r);
    let e_ar_t = generate_permutation_matrix(&SEED_LABEL_A, &a_seed, k, r);

    let mut a_noised = vec![0i8; m * k];
    let p: Vec<Vec<i64>> = a_noised
        .par_chunks_mut(k)
        .enumerate()
        .map(|(i, out)| {
            let (row, al) = (&a[i * k..(i + 1) * k], &e_al[i]);
            let mut v = vec![0i64; r];
            for (((o, &x), &f), &g) in out.iter_mut().zip(row).zip(&e_ar_t).zip(e_bl) {
                *o = x + al[f as usize];
                v[g as usize] += i64::from(x);
            }
            v
        })
        .collect();
    let mut b_noised_t = vec![0i8; n * k];
    let q_t: Vec<Vec<i64>> = b_noised_t
        .par_chunks_mut(k)
        .enumerate()
        .map(|(j, out)| {
            let (col, br) = (&bt[j * k..(j + 1) * k], &e_br_t[j]);
            let mut v = vec![0i64; r];
            for (((o, &x), &f), &g) in out.iter_mut().zip(col).zip(e_bl).zip(&e_ar_t) {
                *o = x + br[f as usize];
                v[g as usize] += i64::from(*o);
            }
            v
        })
        .collect();

    let (c_noised, jackpots) = noised_transcript(&a_noised, &b_noised_t, m, n, k, r, row_tiles, col_tiles);

    let mut c = vec![0i32; m * n];
    c.par_chunks_mut(n).enumerate().try_for_each(|(i, row)| -> Result<()> {
        for (j, out) in row.iter_mut().enumerate() {
            let t1 = dot_i64(&p[i], &e_br_t[j]);
            let t2 = dot_i64(&q_t[j], &e_al[i]);
            let v = i64::from(c_noised[i * n + j]) - t1 - t2;
            *out = i32::try_from(v).context("denoised value out of i32 range (internal error)")?;
        }
        Ok(())
    })?;
    let scored = jackpots
        .into_iter()
        .map(|jackpot| {
            let h = compute_jackpot_hash(&jackpot, a_seed);
            (jackpot, h, U256::from_little_endian(&h) <= bound)
        })
        .collect();
    Ok((c, scored))
}

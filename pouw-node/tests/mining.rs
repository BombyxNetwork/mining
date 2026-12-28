#![allow(clippy::unwrap_used, clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Instant;

use bombyx_chain::{Chain, MinedOutcome};
use bombyx_consensus::{ConsensusParams, MEntry};
use bombyx_crypto::{Address, Keypair, SpendPolicy, VoteKeypair};
use bombyx_pouw_node::mining::{self, INT7_MAX, INT7_MIN, Job, Weights, full_tiles, mine_gemm, mining_config, plain_gemm};
use bombyx_pouw_node::{PouwBackend, PouwProver, SEED, job_for};
use bombyx_pouw::PouwV2Work;
use bombyx_primitives::Hash48;
use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
use zk_pow::v2::mine::{build_matrix_proof, compute_job_key, reference_tile_jackpots, threads_partition};

const NOW: u64 = 4_000_000_000;

fn w(bt: &[i8], n: usize, k: usize) -> Weights {
    Weights::new(bt.to_vec(), n, k).unwrap()
}

fn int7(len: usize, seed: u64) -> Vec<i8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (i64::from(INT7_MIN) + (z % 128) as i64) as i8
        })
        .collect()
}

fn rows(x: &[i8], k: usize) -> Vec<Vec<i8>> {
    x.chunks(k).map(<[i8]>::to_vec).collect()
}

fn chain() -> Chain {
    Chain::open_in_memory(ConsensusParams::devnet_pouw(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap()
}

fn payee() -> Address {
    SpendPolicy::MlDsa65(Keypair::from_seed(&[7; 32]).public_key().clone()).address()
}

fn genesis_m(c: &Chain) -> Hash48 {
    c.tip().unwrap().1.last_mined
}

fn template(c: &Chain, parent: &Hash48, h: u64) -> MEntry {
    let p = ConsensusParams::devnet_pouw();
    let vote_pk = VoteKeypair::from_seed(&[8; 32]).public_key().clone();
    let (header, coinbase) = c.mined_template(&c.tip().unwrap().0, parent, payee(), vote_pk.key_id(), p.genesis_timestamp + 120 * h).unwrap();
    MEntry { header, coinbase, vote_pk }
}

fn job(c: &Chain, nbits: Option<u32>) -> Job {
    let b = template(c, &genesis_m(c), 1);
    let j = job_for(&b.header, b.header.target).unwrap();
    Job { bound_nbits: nbits.unwrap_or(j.bound_nbits), ..j }
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn tiles_match_upstream_oracle() {
    let c = chain();
    let (mut hits, mut misses) = (0, 0);
    for (m, n, k, seed, nbits) in [
        (128, 128, 2048, 1u64, None),
        (256, 128, 2048, 2, Some(0x2000_ffff)),
        (128, 256, 2112, 3, Some(0x1f00_ffff)),
        (128, 128, 2048, 4, Some(0x1e00_ffff)),
        (128, 128, 1024, 5, None),
        (256, 128, 1536, 6, Some(0x1f00_ffff)),
    ] {
        let (a, bt) = (int7(m * k, seed), int7(n * k, seed + 100));
        let j = job(&c, nbits);
        let got = mine_gemm(&j, &a, &w(&bt, n, k), m, 2).unwrap();
        let cfg = mining_config(k).unwrap();
        let want = reference_tile_jackpots(&rows(&a, k), &rows(&bt, k), j.header, cfg, SEED, Some(j.bound_nbits));
        assert_eq!(got.tiles.len(), want.len(), "{m}x{n}x{k}");
        for (g, w) in got.tiles.iter().zip(&want) {
            assert_eq!((&g.a_rows, &g.b_cols, g.jackpot, g.jackpot_hash), (&w.a_rows, &w.b_cols, w.jackpot, w.jackpot_hash));
            assert_eq!(g.hit, w.hit, "hit decision {m}x{n}x{k}");
        }
        let n_hit = got.tiles.iter().filter(|t| t.hit).count();
        assert_eq!(got.hits.len(), n_hit.min(2));
        let key = compute_job_key(&j.header, &cfg);
        let same = |x: &MatrixMerkleProof, y: &MatrixMerkleProof| {
            (&x.row_indices, &x.proof.leaf_data, &x.proof.leaf_indices, x.proof.total_leaves, x.proof.root, &x.proof.siblings)
                == (&y.row_indices, &y.proof.leaf_data, &y.proof.leaf_indices, y.proof.total_leaves, y.proof.root, &y.proof.siblings)
        };
        for (p, t) in got.hits.iter().zip(got.tiles.iter().filter(|t| t.hit)) {
            assert!(same(&p.a, &build_matrix_proof(&rows(&a, k), &key, &t.a_rows, k)));
            assert!(same(&p.bt, &build_matrix_proof(&rows(&bt, k), &key, &t.b_cols, k)));
            assert_eq!((p.m, p.n, p.k, p.noise_rank), (m, n, k, mining::rank_for_k(k)));
        }
        hits += n_hit;
        misses += got.tiles.len() - n_hit;
        println!("MINING oracle {m}x{n}x{k} nbits={:08x}: {} tiles, {n_hit} hits", j.bound_nbits, got.tiles.len());
    }
    assert!(hits > 0 && misses > 0, "oracle comparison must cover both outcomes (hits {hits}, misses {misses})");
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn reused_weights_match_upstream_across_jobs() {
    let c = chain();
    let (m, n, k) = (128, 256, 2048);
    let bt = int7(n * k, 40);
    let weights = w(&bt, n, k);
    let cfg = mining_config(k).unwrap();
    let jobs: Vec<Job> = (1..=2)
        .map(|h| {
            let b = template(&c, &genesis_m(&c), h);
            let j = job_for(&b.header, b.header.target).unwrap();
            Job { bound_nbits: 0x2000_ffff, ..j }
        })
        .collect();
    assert_ne!(compute_job_key(&jobs[0].header, &cfg), compute_job_key(&jobs[1].header, &cfg));
    for (step, (ji, seed)) in [(0usize, 41u64), (0, 42), (1, 43), (0, 44)].into_iter().enumerate() {
        let (j, a) = (&jobs[ji], int7(m * k, seed));
        let got = mine_gemm(j, &a, &weights, m, 0).unwrap();
        let want = reference_tile_jackpots(&rows(&a, k), &rows(&bt, k), j.header, mining_config(k).unwrap(), SEED, Some(j.bound_nbits));
        assert_eq!(got.tiles.len(), want.len());
        for (g, w) in got.tiles.iter().zip(&want) {
            assert_eq!((g.jackpot, g.jackpot_hash, g.hit), (w.jackpot, w.jackpot_hash, w.hit), "step {step}");
        }
        assert_eq!(got.c, plain_gemm(&a, &weights, m).unwrap(), "step {step}");
    }
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn full_tiles_match_threads_partition() {
    let cfg = mining_config(2048).unwrap();
    for dim in [128usize, 256, 512] {
        assert_eq!(full_tiles(&cfg.rows_pattern, dim), threads_partition(&cfg.rows_pattern, dim), "{dim}");
    }
    let t = full_tiles(&cfg.rows_pattern, 200);
    let mut seen = [false; 200];
    for tile in &t {
        assert_eq!(tile.len(), 8);
        for &i in tile {
            assert!(i < 200 && !seen[i]);
            seen[i] = true;
        }
    }
    println!("MINING full tiles in 200 rows: {}", t.len());
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn denoised_output_is_bit_exact() {
    let c = chain();
    let j = job(&c, None);
    for (m, n, k, seed) in [
        (128, 128, 2048, 10u64),
        (200, 300, 2048, 11),
        (130, 96, 2112, 12),
        (80, 77, 6144, 13),
        (64, 64, 1024, 14),
        (96, 80, 1024, 15),
        (128, 96, 1984, 16),
        (128, 128, 960, 17),
    ] {
        let (a, bt) = (int7(m * k, seed), int7(n * k, seed + 100));
        let got = mine_gemm(&j, &a, &w(&bt, n, k), m, 1).unwrap();
        assert_eq!(got.c, plain_gemm(&a, &w(&bt, n, k), m).unwrap(), "{m}x{n}x{k}");
        assert_eq!(got.tiles.is_empty(), !mining::minable(m, n, k));
    }
    let (m, n, k) = (128, 128, 2048);
    for (va, vb) in [(INT7_MIN, INT7_MIN), (INT7_MAX, INT7_MIN), (INT7_MAX, INT7_MAX)] {
        let (a, bt) = (vec![va; m * k], vec![vb; n * k]);
        assert_eq!(mine_gemm(&j, &a, &w(&bt, n, k), m, 0).unwrap().c, plain_gemm(&a, &w(&bt, n, k), m).unwrap());
    }
    assert!(mine_gemm(&j, &vec![64i8; m * k], &w(&vec![0i8; n * k], n, k), m, 0).is_err());
}

#[test]
#[ignore = "requires the upstream proof library and embedding cache; runs only inside Docker"]
fn inference_gemm_hit_becomes_accepted_block() {
    let c = chain();
    let prover = PouwProver::new();
    let mut parent = genesis_m(&c);
    for (h, (m, n, k)) in [(1u64, (128usize, 128usize, 2048usize)), (2, (128, 128, 6144)), (3, (128, 128, 1024))] {
        let mut b = template(&c, &parent, h);
        let j = job_for(&b.header, b.header.target).unwrap();
        let (a, bt) = (int7(m * k, h * 7), int7(n * k, h * 7 + 1));
        let t = Instant::now();
        let out = mine_gemm(&j, &a, &w(&bt, n, k), m, 1).unwrap();
        let gemm_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let plain = plain_gemm(&a, &w(&bt, n, k), m).unwrap();
        let plain_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(out.c, plain);
        let hit = out.hits.first().expect("devnet start target is saturated: tiles must hit");
        let t = Instant::now();
        let cert = prover.prove_plain(&mut b.header, hit).unwrap();
        let prove_s = t.elapsed().as_secs_f64();
        assert_eq!(c.accept_mined(&b, &cert, NOW).unwrap(), MinedOutcome::Accepted);
        parent = b.id();
        println!(
            "MINING block h={h} {m}x{n}x{k}: mined_gemm_ms={gemm_ms:.1} plain_gemm_ms={plain_ms:.1} tiles={} hits={} prove_s={prove_s:.2}",
            out.tiles.len(),
            out.tiles.iter().filter(|t| t.hit).count()
        );
    }

    let mut other = template(&c, &parent, 9);
    let j = job_for(&template(&c, &parent, 4).header, other.header.target).unwrap();
    let (m, n, k) = (128, 128, 2048);
    let out = mine_gemm(&j, &int7(m * k, 77), &w(&int7(n * k, 78), n, k), m, 1).unwrap();
    let hit = out.hits.first().unwrap();
    match prover.prove_plain(&mut other.header, hit) {
        Err(_) => {}
        Ok(cert) => {
            assert!(c.accept_mined(&other, &cert, NOW).is_err(), "proof for a different header must not be accepted");
        }
    }
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn rank_credit_bounds() {
    use bombyx_pouw_node::check_rank_credit;
    use primitive_types::U256;
    use zk_pow::v2::api::proof::MiningConfiguration;
    use zk_pow::v2::api::sanity_checks::extract_difficulty_bound;

    let nbits = 0x1d00_ffff;
    let base = mining_config(1024).unwrap();
    assert_eq!(base.rank, 64);
    let base_bound = extract_difficulty_bound(nbits, &base);
    let target = base_bound / U256::from(64u64 * 1024);
    assert!(!target.is_zero());
    assert_eq!(target * U256::from(64u64 * 1024), base_bound, "base bound must be target × tile × k");

    let ok = |cfg: &MiningConfiguration, x: U256| {
        let mut h = [0u8; 32];
        x.to_little_endian(&mut h);
        check_rank_credit(cfg, &h, nbits).is_ok()
    };
    for (k, r, factor) in [
        (1024u32, 64u16, 64u64 * 16 * 64),
        (1088, 64, 64 * 17 * 64),
        (2048, 64, 64 * 32 * 64),
        (2048, 128, 64 * 16 * 128),
        (2112, 128, 64 * 16 * 128),
        (4096, 128, 64 * 32 * 128),
        (4096, 256, 64 * 16 * 128),
    ] {
        let cfg = MiningConfiguration { common_dim: k, rank: r, ..mining_config(k as usize).unwrap() };
        let bound = target * U256::from(factor);
        assert!(ok(&cfg, bound), "k={k} r={r}: bound must be accepted");
        assert!(!ok(&cfg, bound + 1), "k={k} r={r}: bound + 1 must be rejected");
    }
    let cfg = MiningConfiguration { rank: 32, ..mining_config(1024).unwrap() };
    assert!(!ok(&cfg, U256::zero()));
    println!("MINING rank credit target_log2={}", target.bits());
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn x7_noise_vectors() {
    use bombyx_primitives::tagged_hash;
    use zk_pow::v2::circuit::pearl_noise::{
        SEED_LABEL_A, SEED_LABEL_B, compute_noise_for_indices, generate_permutation_matrix, generate_uniform_random_matrix,
        get_random_hash,
    };

    let a_seed: [u8; 32] = std::array::from_fn(|i| i as u8);
    let b_seed: [u8; 32] = std::array::from_fn(|i| 32 + i as u8);
    let tile = [0usize, 1, 8, 9, 64, 65, 72, 73];
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    assert_eq!(
        hex(&get_random_hash(0, &SEED_LABEL_A, &a_seed, 1)),
        "19f5cb56301d6494db72b6e8814bfa5bb5f10c51e23da9856609b61dba7b33b4"
    );
    for (k, r, e_ar_head, e_bl_head, digest) in [
        (
            1024usize,
            64usize,
            [34u32, 37, 2, 57, 59, 47, 52, 35],
            [0u32, 36, 32, 56, 28, 10, 51, 39],
            "8fb4e29c0ca322491a70e2851f9907f1d1dc9a254f297568fdcbf1496401e80359704be096c13de968a65aa07952d743",
        ),
        (
            2112,
            128,
            [34, 68, 2, 57, 59, 47, 52, 108],
            [0, 36, 32, 112, 64, 10, 51, 39],
            "d612bdd68dbaa6fdaf6413aee8f45c32484ea0160cb7b12c5e10db59601abc18273c9c13d55e88f946689b13c18addef",
        ),
    ] {
        let e_al = generate_uniform_random_matrix(&SEED_LABEL_A, &a_seed, &tile, r);
        assert_eq!(e_al[0][..8], [-61i8, -23, -3, 45, -25, 16, -59, 52]);
        assert_eq!(generate_permutation_matrix(&SEED_LABEL_A, &a_seed, k, r)[..8], e_ar_head);
        assert_eq!(generate_permutation_matrix(&SEED_LABEL_B, &b_seed, k, r)[..8], e_bl_head);
        let n = compute_noise_for_indices(k, r, (b_seed, a_seed), &tile, &tile);
        let bytes: Vec<u8> = n.a.iter().chain(&n.b).flatten().map(|&x| x as u8).collect();
        assert_eq!(tagged_hash(b"bombyx/test/x7-noise", &bytes).to_string(), digest, "k={k} r={r}");
    }
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn x3_transcript_vectors() {
    use bombyx_primitives::tagged_hash;

    fn noised(len: usize, seed: u64) -> Vec<i8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = x;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z % 255) as i64 - 128) as i8
            })
            .collect()
    }

    for (m, n, k, r, sa, sb, tiles, c00, digest) in [
        (80usize, 96usize, 1024usize, 64usize, 1u64, 2u64, (4usize, 8usize), -70_877i32,
         "98d4cdb0c077a18f75862968a90ddf082eba96e3dec62431db451406b0f09f7f6abcbb8a7e8d025fc511c98c39868403"),
        (76, 130, 2112, 128, 3, 4, (2, 16), 363_262,
         "11d0ef8459554f7a71d263aef44ed967ea907c8fba5d0b27e8bd8d021487a368a960bbe05d61b92f8f177f698624d3a5"),
    ] {
        let (a, bt) = (noised(m * k, sa), noised(n * k, sb));
        let cfg = mining_config(k).unwrap();
        assert_eq!(usize::from(cfg.rank), r, "rank_for_k({k})");
        let (rt, ct) = (full_tiles(&cfg.rows_pattern, m), full_tiles(&cfg.cols_pattern, n));
        assert_eq!((rt.len(), ct.len()), tiles);
        let (c, jps) = mining::noised_transcript(&a, &bt, m, n, k, r, &rt, &ct);
        assert_eq!(c[0], c00);
        let mut bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.extend(jps.iter().flatten().flat_map(|v| v.to_le_bytes()));
        assert_eq!(tagged_hash(b"bombyx/test/x3-transcript", &bytes).to_string(), digest, "{m}x{n}x{k}");
    }
}

#[test]
fn plain_gemm_equals_naive_on_every_shape() {
    let naive = |a: &[i8], bt: &[i8], m: usize, n: usize, k: usize| -> Vec<i32> {
        let mut c = vec![0i32; m * n];
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k).map(|t| i32::from(a[i * k + t]) * i32::from(bt[j * k + t])).sum();
            }
        }
        c
    };
    for (m, n, k, seed) in [(1, 1, 1, 30u64), (1, 33, 64, 31), (3, 17, 5, 32), (4, 6144 / 64, 2048, 33), (5, 16, 31, 34), (74, 100, 96, 35)] {
        let (a, bt) = (int7(m * k, seed), int7(n * k, seed + 100));
        assert_eq!(plain_gemm(&a, &w(&bt, n, k), m).unwrap(), naive(&a, &bt, m, n, k), "{m}x{n}x{k}");
    }
    for (va, vb) in [(INT7_MIN, INT7_MIN), (INT7_MAX, INT7_MIN)] {
        let (m, n, k) = (2, 19, 65536);
        let (a, bt) = (vec![va; m * k], vec![vb; n * k]);
        assert_eq!(plain_gemm(&a, &w(&bt, n, k), m).unwrap(), naive(&a, &bt, m, n, k));
    }
    assert!(Weights::new(vec![64; 8], 2, 4).is_err());
    assert!(Weights::new(vec![0; 8], 3, 4).is_err());
    assert!(Weights::new(Vec::new(), 0, 4).is_err());
    assert!(Weights::new(vec![0; 1 << 17], 1, 1 << 17).is_err());
    let ws = w(&[1; 8], 2, 4);
    assert!(plain_gemm(&[0; 7], &ws, 2).is_err());
    assert!(plain_gemm(&[-65; 4], &ws, 1).is_err());
    assert!(plain_gemm(&[], &ws, 0).is_err());
}

#[test]
#[ignore = "timing; requires the upstream proof library and embedding cache; runs only inside Docker"]
fn proof_speed() {
    let c = chain();
    let prover = PouwProver::new();
    let parent = genesis_m(&c);
    let runs: usize = std::env::var("PROOF_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    for (h, (m, n, k)) in [(1u64, (128usize, 128usize, 2048usize)), (2, (128, 128, 6144))] {
        let b = template(&c, &parent, h);
        let j = job_for(&b.header, b.header.target).unwrap();
        let (a, bt) = (int7(m * k, h * 7), int7(n * k, h * 7 + 1));
        let out = mine_gemm(&j, &a, &w(&bt, n, k), m, 1).unwrap();
        let hit = out.hits.first().expect("devnet start target is saturated: tiles must hit");
        let mut header = b.header;
        prover.prove_plain(&mut header, hit).unwrap();
        let mut secs: Vec<f64> = (0..runs)
            .map(|_| {
                let mut header = b.header;
                let t = Instant::now();
                prover.prove_plain(&mut header, hit).unwrap();
                t.elapsed().as_secs_f64()
            })
            .collect();
        secs.sort_by(f64::total_cmp);
        let at = |q: usize| secs[(secs.len() * q / 100).min(secs.len() - 1)];
        println!("PROOF k={k} runs={runs} p50={:.2} p95={:.2} max={:.2} min={:.2}", at(50), at(95), secs[secs.len() - 1], secs[0]);
    }
}

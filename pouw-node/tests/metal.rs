#![cfg(gpu)]
#![allow(clippy::unwrap_used, clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::float_arithmetic)]

use bombyx_chain::Chain;
use bombyx_consensus::ConsensusParams;
use bombyx_crypto::{Keypair, SpendPolicy, VoteKeypair};
use bombyx_pouw::PouwV2Work;
use bombyx_pouw_node::mining::{Backend, GemmOutcome, INT7_MIN, Job, Weights, mine_gemm_on, plain_gemm_on};
use bombyx_pouw_node::{PouwBackend, job_for};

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

fn jobs() -> Vec<Job> {
    let c = Chain::open_in_memory(ConsensusParams::devnet_pouw(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap();
    let p = ConsensusParams::devnet_pouw();
    let payee = SpendPolicy::MlDsa87(Keypair::from_seed(&[7; 32]).public_key().clone()).address();
    let vote = VoteKeypair::from_seed(&[8; 32]).public_key().clone();
    let parent = c.tip().unwrap().1.last_mined;
    (1..=2)
        .flat_map(|h| {
            let (header, _) = c.mined_template(&c.tip().unwrap().0, &parent, payee, vote.key_id(), p.genesis_timestamp + 120 * h).unwrap();
            let j = job_for(&header, header.target).unwrap();
            [j, Job { bound_nbits: 0x2000_ffff, ..j }]
        })
        .collect()
}

fn same(cpu: &GemmOutcome, gpu: &GemmOutcome, what: &str) {
    assert_eq!(cpu.c, gpu.c, "{what}: product");
    assert_eq!(cpu.tiles, gpu.tiles, "{what}: tiles");
    assert_eq!(cpu.hits.len(), gpu.hits.len(), "{what}: proofs");
    for (x, y) in cpu.hits.iter().zip(&gpu.hits) {
        assert_eq!((x.m, x.n, x.k, x.noise_rank), (y.m, y.n, y.k, y.noise_rank), "{what}");
        assert_eq!((&x.a.row_indices, x.a.proof.root, &x.a.proof.siblings), (&y.a.row_indices, y.a.proof.root, &y.a.proof.siblings), "{what}");
        assert_eq!((&x.bt.row_indices, x.bt.proof.root, &x.bt.proof.siblings), (&y.bt.row_indices, y.bt.proof.root, &y.bt.proof.siblings), "{what}");
    }
}

#[test]
fn metal_mining_matches_cpu() {
    let jobs = jobs();
    let (mut hits, mut misses) = (0, 0);
    for (i, (m, n, k)) in [(74, 74, 1024), (75, 79, 1088), (128, 128, 2048), (76, 130, 2112), (200, 2048, 2048), (96, 2048, 6144), (128, 6144, 2048)]
        .into_iter()
        .enumerate()
    {
        let bt = int7(n * k, 1000 + i as u64);
        let w = Weights::new(bt, n, k).unwrap();
        for (s, job) in jobs.iter().enumerate() {
            let a = int7(m * k, (i * 10 + s) as u64);
            let cpu = mine_gemm_on(Backend::Cpu, job, &a, &w, m, 2).unwrap();
            let gpu = mine_gemm_on(Backend::Gpu, job, &a, &w, m, 2).unwrap();
            assert!(!cpu.tiles.is_empty());
            same(&cpu, &gpu, &format!("{m}x{n}x{k} job {s}"));
            let h = cpu.tiles.iter().filter(|t| t.hit).count();
            hits += h;
            misses += cpu.tiles.len() - h;
        }
        assert!(w.uses_gpu(), "{m}x{n}x{k} must run on the GPU");
    }
    assert!(hits > 0 && misses > 0, "hits {hits}, misses {misses}");
}

#[test]
fn metal_extremes_match_cpu() {
    let job = jobs()[1];
    for (m, n, k, v) in [(74, 74, 65536, -64i8), (80, 96, 1024, 63)] {
        let w = Weights::new(vec![v; n * k], n, k).unwrap();
        let a = vec![v; m * k];
        let cpu = mine_gemm_on(Backend::Cpu, &job, &a, &w, m, 1).unwrap();
        same(&cpu, &mine_gemm_on(Backend::Gpu, &job, &a, &w, m, 1).unwrap(), &format!("{m}x{n}x{k} all {v}"));
    }
}

#[test]
fn metal_plain_matches_cpu() {
    let job = jobs()[0];
    for (n, k) in [(2048, 2048), (6144, 2048), (2048, 6144), (77, 1088)] {
        let w = Weights::new(int7(n * k, n as u64), n, k).unwrap();
        for m in [1, 2, 3, 4, 17, 73, 74] {
            let a = int7(m * k, (m * k) as u64);
            let cpu = plain_gemm_on(Backend::Cpu, &a, &w, m).unwrap();
            assert_eq!(cpu, plain_gemm_on(Backend::Gpu, &a, &w, m).unwrap(), "plain {m}x{n}x{k}");
            assert_eq!(cpu, mine_gemm_on(Backend::Gpu, &job, &a, &w, m, 1).unwrap().c, "mine {m}x{n}x{k}");
        }
        assert!(w.uses_gpu());
    }
    let w = Weights::new(int7(16 * 96, 5), 16, 96).unwrap();
    let a = int7(3 * 96, 6);
    assert!(!w.uses_gpu());
    assert_eq!(plain_gemm_on(Backend::Cpu, &a, &w, 3).unwrap(), plain_gemm_on(Backend::Gpu, &a, &w, 3).unwrap());
}

#[test]
#[ignore = "timing; run with --ignored --nocapture"]
fn metal_speed() {
    let job = jobs()[0];
    let time = |f: &dyn Fn()| {
        f();
        let t = std::time::Instant::now();
        for _ in 0..5 {
            f();
        }
        t.elapsed().as_secs_f64() * 200.0
    };
    for (n, k) in [(6144, 2048), (2048, 6144), (2048, 2048)] {
        let w = Weights::new(int7(n * k, 1), n, k).unwrap();
        for m in [1, 4, 16, 32, 74, 128, 256, 512] {
            let a = int7(m * k, 2);
            let pc = time(&|| drop(plain_gemm_on(Backend::Cpu, &a, &w, m).unwrap()));
            let pg = time(&|| drop(plain_gemm_on(Backend::Gpu, &a, &w, m).unwrap()));
            let (mc, mg) = if m >= 74 {
                (time(&|| drop(mine_gemm_on(Backend::Cpu, &job, &a, &w, m, 0).unwrap())), time(&|| drop(mine_gemm_on(Backend::Gpu, &job, &a, &w, m, 0).unwrap())))
            } else {
                (0.0, 0.0)
            };
            println!("SPEED {n}x{k} m={m:<4} plain cpu {pc:7.2} ms gpu {pg:7.2} ms | mine cpu {mc:7.2} ms gpu {mg:7.2} ms");
        }
    }
}

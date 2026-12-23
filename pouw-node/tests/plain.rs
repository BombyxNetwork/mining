#![allow(clippy::unwrap_used, clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Instant;

use bombyx_chain::Chain;
use bombyx_consensus::{ConsensusParams, Header, MEntry};
use bombyx_crypto::{Keypair, SpendPolicy, VoteKeypair};
use bombyx_pouw_node::mining::{INT7_MIN, Job, Weights, mine_gemm};
use bombyx_pouw_node::plain::{PlainBackend, evaluate, from_plain_proof, meets, seal_plain, to_plain_proof};
use bombyx_pouw_node::{PouwBackend, job_for};
use bombyx_pouw::plain::{PlainShare, PlainShareBackend, leaf_indices, sibling_count, tile_indices, total_leaves, verify_plain_share};
use bombyx_pouw::{CERT_POUW_V2_PQ, PUBLIC_DATA_LEN, PouwV2Work, PublicData, pouw_header, statement_commitment};
use bombyx_primitives::compact_to_target;
use zk_pow::v2::ffi::plain_proof::PlainProof;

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

fn template(h: u64) -> MEntry {
    let p = ConsensusParams::devnet_pouw();
    let c = Chain::open_in_memory(p.clone(), Box::new(PouwV2Work::new(PouwBackend::new().unwrap()))).unwrap();
    let payee = SpendPolicy::MlDsa87(Keypair::from_seed(&[7; 32]).public_key().clone()).address();
    let vote_pk = VoteKeypair::from_seed(&[8; 32]).public_key().clone();
    let (tip, t) = c.tip().unwrap();
    let (header, coinbase) = c.mined_template(&tip, &t.last_mined, payee, vote_pk.key_id(), p.genesis_timestamp + 120 * h).unwrap();
    MEntry { header, coinbase, vote_pk }
}

fn hits(header: &Header, m: usize, n: usize, k: usize, seed: u64, nbits: u32) -> (Job, Vec<(PlainProof, [u8; 32])>) {
    let j = Job { bound_nbits: nbits, ..job_for(header, header.target).unwrap() };
    let (a, bt) = (int7(m * k, seed), int7(n * k, seed + 100));
    let out = mine_gemm(&j, &a, &w(&bt, n, k), m, usize::MAX).unwrap();
    let hit_tiles: Vec<_> = out.tiles.iter().filter(|t| t.hit).collect();
    assert_eq!(hit_tiles.len(), out.hits.len());
    let v = out.hits.into_iter().zip(hit_tiles).map(|(p, t)| (p, t.jackpot_hash)).collect();
    (j, v)
}

const LOOSE: u32 = 0x2000_ffff;

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn sibling_counts_match_upstream_merkle() {
    let mut checked = 0;
    for (dim, k) in [(128usize, 1024u32), (136, 1536), (200, 1536), (256, 2048), (300, 4096), (777, 1088), (1000, 3072)] {
        let data: Vec<u8> = (0..dim * k as usize).map(|i| (i * 31 % 251) as u8).collect();
        let tree = pearl_blake3::MerkleTree::new(&pearl_blake3::pad_to_chunk_boundary(&data), [9; 32]);
        for off in (0..dim as u32).filter(|o| o & 0x49 == 0 && o + 73 < dim as u32) {
            let rows = tile_indices(off);
            let lv = leaf_indices(&rows, k);
            let rows_us: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
            let upstream_lv = pearl_blake3::MerkleTree::compute_leaf_indices_from_rows(&rows_us, (dim, k as usize), 1024).unwrap();
            assert_eq!(lv.iter().map(|&x| x as usize).collect::<Vec<_>>(), upstream_lv);
            let proof = tree.get_multileaf_proof(&upstream_lv);
            assert_eq!(proof.total_leaves as u64, total_leaves(dim as u32, k));
            assert_eq!(sibling_count(&lv, total_leaves(dim as u32, k)), proof.siblings.len(), "dim {dim} k {k} off {off}");
            checked += 1;
        }
    }
    println!("checked {checked} openings");
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn evaluation_matches_miner_tiles_and_bounds() {
    let b = template(1);
    let ph = pouw_header(&b.header);
    let mut total = 0;
    for (m, n, k, seed) in [(128, 128, 1024, 1u64), (256, 128, 1536, 2), (128, 128, 2048, 3), (128, 256, 4096, 4)] {
        let (j, v) = hits(&b.header, m, n, k, seed, LOOSE);
        assert!(!v.is_empty(), "no hits for {m}x{n}x{k}");
        for (p, jackpot_hash) in &v {
            let share = from_plain_proof(p).unwrap();
            assert_eq!(PlainShare::decode(&share.encode()).unwrap(), share);
            let back = to_plain_proof(&ph, &share).unwrap();
            assert_eq!((back.a.proof.root, back.bt.proof.root), (p.a.proof.root, p.bt.proof.root));
            let pd = evaluate(&ph, &share).unwrap();
            let parsed = PublicData::parse(&pd).unwrap();
            assert_eq!(&parsed.hash_jackpot, jackpot_hash);
            assert_eq!((parsed.m, parsed.n, parsed.common_dim), (m as u32, n as u32, k as u32));
            assert!(meets(&ph, &pd, j.bound_nbits).is_ok());
            total += 1;
        }
    }
    let (m, n, k, seed) = (128, 128, 1024, 9);
    let (_, v) = hits(&b.header, m, n, k, seed, LOOSE);
    let block_job = job_for(&b.header, b.header.target).unwrap();
    let strict = mine_gemm(&block_job, &int7(m * k, seed), &w(&int7(n * k, seed + 100), n, k), m, 0).unwrap();
    for (p, jh) in &v {
        let pd = evaluate(&ph, &from_plain_proof(p).unwrap()).unwrap();
        let tile = strict.tiles.iter().find(|t| &t.jackpot_hash == jh).unwrap();
        assert_eq!(meets(&ph, &pd, block_job.bound_nbits).is_ok(), tile.hit);
    }
    println!("evaluated {total} hits");
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker"]
fn tampering_and_replay_change_or_reject() {
    let b = template(1);
    let ph = pouw_header(&b.header);
    let (_, v) = hits(&b.header, 128, 128, 1536, 5, LOOSE);
    let share = from_plain_proof(&v[0].0).unwrap();
    let pd = evaluate(&ph, &share).unwrap();
    let commit = statement_commitment(CERT_POUW_V2_PQ, &pd);

    let mut t = share.clone();
    t.a.leaves[0][3] = t.a.leaves[0][3].wrapping_add(1) & 0x3F;
    assert_ne!(statement_commitment(CERT_POUW_V2_PQ, &evaluate(&ph, &t).unwrap()), commit);
    let mut t = share.clone();
    t.bt.siblings[0][0] ^= 1;
    assert_ne!(statement_commitment(CERT_POUW_V2_PQ, &evaluate(&ph, &t).unwrap()), commit);
    assert_eq!(share.t_rows % 2, 0);
    for (v, ok) in [(65i8, false), (-65, false), (100, false), (64, true), (-64, true)] {
        let mut t = share.clone();
        t.a.leaves[0][0] = v as u8;
        assert_eq!(evaluate(&ph, &t).is_ok(), ok, "A value {v}");
        let mut t = share.clone();
        let last = t.bt.leaves.len() - 1;
        let end = (u64::from(t.t_cols) + 74) * u64::from(t.k) - 1;
        let leaf = leaf_indices(&tile_indices(t.t_cols), t.k).iter().position(|&l| l == end / 1024).unwrap();
        assert_eq!(leaf, last);
        t.bt.leaves[leaf][(end % 1024) as usize] = v as u8;
        assert_eq!(evaluate(&ph, &t).is_ok(), ok, "Bt value {v}");
    }
    let mut t = share.clone();
    t.t_cols = if share.t_cols == 0 { 2 } else { 0 };
    if let Ok(pd2) = evaluate(&ph, &t) {
        assert_ne!(pd2, pd);
    }
    let other = template(2);
    let pd_other = evaluate(&pouw_header(&other.header), &share).unwrap();
    assert_ne!(statement_commitment(CERT_POUW_V2_PQ, &pd_other), commit);

    let backend = PlainBackend::new();
    let mut h = b.header;
    h.statement_commitment = commit;
    let share_target = compact_to_target(LOOSE).unwrap();
    assert!(share_target >= b.header.target);
    let verdict = verify_plain_share(&backend, &h, &share.encode(), share_target).unwrap();
    assert_eq!(verdict.public_data, pd);
    let mut wrong = h;
    wrong.statement_commitment = statement_commitment(CERT_POUW_V2_PQ, &pd_other);
    assert!(verify_plain_share(&backend, &wrong, &share.encode(), b.header.target).is_err());
    let mut odd = v[0].0.clone();
    odd.a.row_indices[7] += 1;
    assert!(from_plain_proof(&odd).is_err());
}

#[test]
#[ignore = "requires the upstream proof library; runs only inside Docker; includes one ZK proof (about 6 s)"]
fn pool_proof_public_data_equals_plain_evaluation() {
    let b = template(1);
    let ph = pouw_header(&b.header);
    let (_, v) = hits(&b.header, 128, 128, 1536, 6, LOOSE);
    let share = from_plain_proof(&v[0].0).unwrap();
    let t = Instant::now();
    let pd = evaluate(&ph, &share).unwrap();
    let eval_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (zk_pd, zk) = PlainBackend::new().prove(&ph, &share).unwrap();
    println!("plain evaluate {eval_ms:.2} ms, prove {:.2} s, zk {} B, share {} B", t.elapsed().as_secs_f64(), zk.len(), share.encode().len());
    assert_eq!(zk_pd, pd);
    assert_eq!(pd.len(), PUBLIC_DATA_LEN);
    let mut h = b.header;
    let env = seal_plain(&mut h, &v[0].0).unwrap();
    assert_eq!(env.proof, share.encode());
    assert_eq!(h.statement_commitment, statement_commitment(CERT_POUW_V2_PQ, &pd));
    let cert = bombyx_pouw::encode_certificate(&pd, &zk);
    let work = PouwV2Work::new(PouwBackend::new().unwrap());
    let nbits_target = compact_to_target(LOOSE).unwrap();
    use bombyx_consensus::WorkVerifier;
    assert_eq!(work.verify_bound(&h, &cert, nbits_target), Ok(()));
}

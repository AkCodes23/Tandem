//! Checks the paged attention kernels against an exact softmax, for both KV formats.

use tandem::ops::{AttentionOps, AttentionTile, KvTables, Reach};
use tandem::model::KvDType;
use tandem::{CudaContext, DeviceOrdinal};

const SLOTS_PER_BLOCK: usize = 16;
const HEADS: Heads = Heads { query: 4, kv: 2 };
const NUM_BLOCKS: usize = 40;
/// One block short of a boundary, on it, past it, and long enough to give every warp work.
const SEQ_LENS: [usize; 7] = [1, 15, 16, 17, 130, 257, 640];
/// Outputs are stored as FP16, which rounds values below 2 by up to 1e-3.
const TOLERANCE: f64 = 1.5e-3;

#[derive(Debug, Clone, Copy)]
struct Heads {
    query: usize,
    kv: usize,
}

/// SplitMix64, for reproducible test data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A finite FP16 value in ±[2^-3, 2), as bits.
    fn f16_bits(&mut self) -> u16 {
        let r = self.next();
        let sign = (r & 1) as u16;
        let exponent = 12 + (r >> 1) as u16 % 4;
        (sign << 15) | (exponent << 10) | ((r >> 8) as u16 & 0x3FF)
    }
}

/// Decodes a normal FP16 number or zero.
fn f16_value(bits: u16) -> f64 {
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f64::from(bits & 0x3FF);
    let magnitude = match exponent {
        0 => fraction * 2f64.powi(-24),
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    if bits >> 15 == 1 { -magnitude } else { magnitude }
}

/// A cache pool in device layout `[block, kv_head, slot, head_dim]` with the values it encodes.
struct Pool {
    bytes: Vec<u8>,
    values: Vec<f64>,
}

fn random_pool(rng: &mut Rng, dtype: KvDType, elements: usize) -> Pool {
    let mut pool = Pool { bytes: Vec::new(), values: Vec::with_capacity(elements) };
    while pool.values.len() < elements {
        match dtype {
            KvDType::F16 => {
                let bits = rng.f16_bits();
                pool.bytes.extend(bits.to_le_bytes());
                pool.values.push(f16_value(bits));
            }
            KvDType::Q8_0 => {
                let scale = 0x2000 | (rng.next() as u16 & 0x3FF); // about 2^-7
                pool.bytes.extend(scale.to_le_bytes());
                for _ in 0..32 {
                    let q = (rng.next() % 255) as i32 - 127;
                    pool.bytes.push(q as i8 as u8);
                    pool.values.push(f16_value(scale) * f64::from(q));
                }
            }
        }
    }
    pool
}

fn pool_of_large_values(rng: &mut Rng, largest_bits: u16, elements: usize, head_dim: usize) -> Pool {
    let bits: Vec<u16> = (0..elements)
        .map(|i| {
            let sign = (i % head_dim % 3 == 1) as u16;
            (sign << 15) | (largest_bits - (rng.next() & 31) as u16)
        })
        .collect();
    Pool { bytes: bits.iter().flat_map(|b| b.to_le_bytes()).collect(), values: bits.into_iter().map(f16_value).collect() }
}

const F16_128: u16 = 0x5800;
const F16_512: u16 = 0x6000;

fn cancel_first_slice(k: &mut Pool, head_dim: usize) {
    for (i, value) in k.values.iter_mut().enumerate().filter(|(i, _)| i % head_dim < 32) {
        let bits = if i % head_dim < 16 { F16_128 } else { F16_128 | 0x8000 };
        k.bytes[i * 2..][..2].copy_from_slice(&bits.to_le_bytes());
        *value = f16_value(bits);
    }
}

fn exact_attention(q: &[f64], k: &[f64], v: &[f64], slot_starts: &[usize], scale: f64) -> Vec<f64> {
    let dim = q.len();
    let scores: Vec<f64> = slot_starts
        .iter()
        .map(|&s| q.iter().zip(&k[s..s + dim]).map(|(a, b)| a * b).sum::<f64>() * scale)
        .collect();
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    (0..dim)
        .map(|d| slot_starts.iter().zip(&weights).map(|(&s, w)| w * v[s + d]).sum::<f64>() / total)
        .collect()
}

/// Rows of one launch: the sequence length and block table of each, and the tiles that cover them.
/// Without tiles every row attends on its own.
struct Rows {
    lens: Vec<usize>,
    tables: Vec<u32>,
    tiles: Vec<AttentionTile>,
    one_sequence: bool,
    blocks: usize,
    extreme: Option<Extreme>,
}

#[derive(Debug, Clone, Copy)]
enum Extreme {
    EvenAttentionTo(u16),
    CancellingScores,
}

fn separate_rows() -> Rows {
    let tables = (0..SEQ_LENS.len() as u32).map(|r| r % 2).collect();
    Rows { lens: SEQ_LENS.to_vec(), tables, tiles: Vec::new(), one_sequence: false, blocks: NUM_BLOCKS, extreme: None }
}

fn rows_of_one_sequence(lens: Vec<usize>, blocks: usize) -> Rows {
    Rows { tables: vec![1; lens.len()], lens, tiles: Vec::new(), one_sequence: true, blocks, extreme: None }
}

/// A full tile in the middle of a prompt, a partial one at the start of another, and one row.
fn tiled_rows() -> Rows {
    let mut rows =
        Rows { lens: Vec::new(), tables: Vec::new(), tiles: Vec::new(), one_sequence: false, blocks: NUM_BLOCKS, extreme: None };
    for (table, lens) in [(0, 101..165), (1, 1..18), (0, 640..641)] {
        rows.tiles.push(AttentionTile {
            first_row: rows.lens.len() as u32,
            rows: lens.len() as u32,
            table,
            max_len: lens.end as u32 - 1,
        });
        rows.tables.extend(std::iter::repeat_n(table, lens.len()));
        rows.lens.extend(lens);
    }
    rows
}

fn poison_unused_slots(pool: &mut Pool, dtype: KvDType, used: &[bool], head_dim: usize) {
    let slot_bytes = pool.bytes.len() / used.len();
    for slot in (0..used.len()).filter(|&s| !used[s]) {
        let bytes = &mut pool.bytes[slot * slot_bytes..][..slot_bytes];
        match dtype {
            KvDType::F16 => bytes.fill(0xFF),
            KvDType::Q8_0 => bytes.chunks_exact_mut(34).for_each(|b| b[..2].fill(0xFF)),
        }
        pool.values[slot * head_dim..][..head_dim].fill(f64::NAN);
    }
}

fn check(dtype: KvDType, head_dim: usize, rows: Rows) {
    check_heads(dtype, head_dim, HEADS, rows);
}

fn check_heads(dtype: KvDType, head_dim: usize, num: Heads, rows: Rows) {
    let worst = worst_error(dtype, head_dim, num, rows);
    assert!(worst < TOLERANCE, "{dtype:?} head_dim {head_dim} {num:?}: error {worst}");
}

struct Launch {
    q: Vec<f64>,
    k: Pool,
    v: Pool,
    tables: Vec<Vec<u32>>,
    out_bits: Vec<u16>,
}

fn launch(dtype: KvDType, head_dim: usize, num: Heads, rows: &Rows, rows_per_launch: usize) -> Launch {
    let Rows { lens, tables: row_table, tiles, one_sequence, blocks, extreme } = rows;
    let (one_sequence, blocks) = (*one_sequence, *blocks);
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let stream = ctx.create_stream().expect("stream");
    let attn = AttentionOps::new(&ctx).expect("attention kernels");
    let upload = |bytes: &[u8]| {
        let mut buffer = ctx.alloc(bytes.len()).expect("alloc");
        buffer.copy_from_host(bytes).expect("upload");
        buffer
    };
    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let mut rng = Rng(head_dim as u64);
    let elements = blocks * num.kv * SLOTS_PER_BLOCK * head_dim;
    let mut k = random_pool(&mut rng, dtype, elements);
    let mut v = match extreme {
        Some(Extreme::EvenAttentionTo(bits)) => pool_of_large_values(&mut rng, *bits, elements, head_dim),
        _ => random_pool(&mut rng, dtype, elements),
    };
    if let Some(Extreme::CancellingScores) = extreme {
        cancel_first_slice(&mut k, head_dim);
    }
    // Two sequences walk the same blocks in different orders, and rows alternate between them.
    let tables: Vec<Vec<u32>> =
        [7, 11].iter().map(|m| (0..blocks as u32).map(|b| (b * m + 3) % blocks as u32).collect()).collect();
    let rows = lens.len();
    let mut used = vec![false; blocks * num.kv * SLOTS_PER_BLOCK];
    for (&len, &table) in lens.iter().zip(row_table) {
        for (t, kv_head) in (0..len).flat_map(|t| (0..num.kv).map(move |h| (t, h))) {
            let block = tables[table as usize][t / SLOTS_PER_BLOCK] as usize;
            used[(block * num.kv + kv_head) * SLOTS_PER_BLOCK + t % SLOTS_PER_BLOCK] = true;
        }
    }
    poison_unused_slots(&mut k, dtype, &used, head_dim);
    poison_unused_slots(&mut v, dtype, &used, head_dim);
    let mut q_bits: Vec<u16> = (0..rows * num.query * head_dim).map(|_| rng.f16_bits()).collect();
    match extreme {
        Some(Extreme::EvenAttentionTo(_)) => q_bits.fill(0),
        Some(Extreme::CancellingScores) => q_bits.chunks_exact_mut(head_dim).for_each(|q| q[..32].fill(F16_512)),
        None => {}
    }
    let q: Vec<f64> = q_bits.iter().map(|&b| f16_value(b)).collect();
    let scale = 1.0 / (head_dim as f32).sqrt();

    let (d_k, d_v) = (upload(&k.bytes), upload(&v.bytes));
    let d_q = upload(&q_bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>());
    let d_tables = upload(&words(&tables.concat()));
    let d_row_table = upload(&words(row_table));
    let d_lens = upload(&words(&lens.iter().map(|&n| n as u32).collect::<Vec<_>>()));
    let d_out = ctx.alloc(q_bits.len() * 2).expect("alloc");
    let kv = KvTables::batched(d_tables.ptr(), d_row_table.ptr(), blocks as u32, rows as u32)
        .with_one_sequence(one_sequence);
    let (heads, kv_heads, dim) = (num.query as i32, num.kv as i32, head_dim as i32);
    let d_tiles = upload(&words(&tiles.iter().flat_map(AttentionTile::words).chain([0]).collect::<Vec<_>>()));
    let decode = match dtype {
        KvDType::F16 => AttentionOps::paged_gqa_decode_f16,
        KvDType::Q8_0 => AttentionOps::paged_gqa_decode_q8_0,
    };
    if tiles.is_empty() {
        for first in (0..rows).step_by(rows_per_launch) {
            let count = rows_per_launch.min(rows - first);
            let skip = first * num.query * head_dim * 2;
            let kv = kv
                .slice_rows(first as u32, count as u32)
                .with_reach(Reach::of(lens[first..first + count].iter().copied()));
            decode(
                &attn, &stream, d_q.ptr().byte_add(skip), d_k.ptr(), d_v.ptr(), kv,
                d_lens.ptr().byte_add(first * 4), d_out.ptr().byte_add(skip), heads, kv_heads, dim, scale, 0.0,
            )
            .expect("launch");
        }
    } else {
        attn.paged_gqa_tiles(
            &stream, dtype, d_q.ptr(), d_k.ptr(), d_v.ptr(), kv, d_tiles.ptr(), tiles.len() as u32,
            d_lens.ptr(), d_out.ptr(), heads, kv_heads, dim, scale,
        )
        .expect("launch");
    }
    stream.synchronize().expect("sync");
    let mut out = vec![0u8; q_bits.len() * 2];
    d_out.copy_to_host(&mut out).expect("download");
    let out_bits = out.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    Launch { q, k, v, tables, out_bits }
}

fn worst_error(dtype: KvDType, head_dim: usize, num: Heads, rows: Rows) -> f64 {
    let Launch { q, k, v, tables, out_bits } = launch(dtype, head_dim, num, &rows, rows.lens.len());
    let Rows { lens, tables: row_table, .. } = rows;
    let out: Vec<f64> = out_bits.into_iter().map(f16_value).collect();
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut worst_of_all = 0.0f64;
    for (row, &len) in lens.iter().enumerate() {
        for head in 0..num.query {
            let kv_head = head * num.kv / num.query;
            let slot_starts: Vec<usize> = (0..len)
                .map(|t| {
                    let block = tables[row_table[row] as usize][t / SLOTS_PER_BLOCK] as usize;
                    ((block * num.kv + kv_head) * SLOTS_PER_BLOCK + t % SLOTS_PER_BLOCK) * head_dim
                })
                .collect();
            let at = (row * num.query + head) * head_dim;
            let expected =
                exact_attention(&q[at..at + head_dim], &k.values, &v.values, &slot_starts, f64::from(scale));
            let error = expected
                .iter()
                .zip(&out[at..at + head_dim])
                .map(|(e, a)| (e - a).abs())
                .fold(0.0, |worst: f64, e| if e.is_nan() { f64::INFINITY } else { worst.max(e) });
            worst_of_all = worst_of_all.max(error);
        }
    }
    worst_of_all
}

#[test]
fn f16_cache_matches_exact_attention() {
    [16, 64, 96, 128, 256].into_iter().for_each(|dim| check(KvDType::F16, dim, separate_rows()));
}

#[test]
fn q8_0_cache_matches_exact_attention() {
    [32, 64, 96, 128, 256].into_iter().for_each(|dim| check(KvDType::Q8_0, dim, separate_rows()));
}

#[test]
fn f16_cache_tiles_match_exact_attention() {
    [16, 64, 96, 128].into_iter().for_each(|dim| check(KvDType::F16, dim, tiled_rows()));
}

#[test]
fn q8_0_cache_tiles_match_exact_attention() {
    [32, 64, 96, 128].into_iter().for_each(|dim| check(KvDType::Q8_0, dim, tiled_rows()));
}

const FORMATS: [KvDType; 2] = [KvDType::F16, KvDType::Q8_0];

#[test]
fn drafted_rows_match_exact_attention_for_every_head_ratio() {
    for (query, kv) in [(2, 2), (8, 2), (14, 2), (16, 2), (32, 8)] {
        for (dtype, dim) in FORMATS.into_iter().flat_map(|t| [(t, 64), (t, 128)]) {
            for rows in [1, 2, 3, 5, 16, 32] {
                let lens = (0..rows).map(|r| 601 + r).collect();
                check_heads(dtype, dim, Heads { query, kv }, rows_of_one_sequence(lens, NUM_BLOCKS));
            }
        }
    }
}

#[test]
fn drafted_rows_may_sit_at_distant_positions() {
    for dtype in FORMATS {
        for dim in [32, 64, 96, 128] {
            let lens = vec![1, 640, 16, 17, 15, 333, 2, 512, 33];
            check_heads(dtype, dim, Heads { query: 16, kv: 2 }, rows_of_one_sequence(lens, NUM_BLOCKS));
        }
    }
}

#[test]
fn f16_heads_need_not_be_a_multiple_of_32() {
    for dim in [16, 48, 80, 112] {
        check_heads(KvDType::F16, dim, Heads { query: 16, kv: 2 }, rows_of_one_sequence(vec![1, 640, 77], NUM_BLOCKS));
    }
}

#[test]
fn one_row_matches_exact_attention_at_every_block_count() {
    for dtype in FORMATS {
        for len in [1, 2, 15, 16, 17, 31, 33, 64, 65, 127, 129, 255, 257, 511, 640] {
            check_heads(dtype, 128, Heads { query: 16, kv: 2 }, rows_of_one_sequence(vec![len], NUM_BLOCKS));
        }
    }
}

#[test]
fn many_separate_users_match_exact_attention() {
    for dtype in FORMATS {
        let lens: Vec<usize> = (0..32).map(|r| 1 + r * 20).collect();
        let tables = (0..32).map(|r| r % 2).collect();
        let rows = Rows { lens, tables, tiles: Vec::new(), one_sequence: false, blocks: NUM_BLOCKS, extreme: None };
        check_heads(dtype, 128, Heads { query: 16, kv: 2 }, rows);
    }
}

#[test]
fn long_contexts_match_exact_attention() {
    for dtype in FORMATS {
        for rows in [1, 16] {
            let lens = (0..rows).map(|r| 9_000 + r).collect();
            let num = Heads { query: 16, kv: 2 };
            let error = worst_error(dtype, 128, num, rows_of_one_sequence(lens, 600));
            println!("{dtype:?} {rows} rows at 9,000: worst error {error:.2e}");
            assert!(error < TOLERANCE / 4.0, "{dtype:?} {rows} rows: error {error}");
        }
    }
}

fn check_same_bits_alone(dtype: KvDType, num: Heads, head_dim: usize, lens: Vec<usize>) {
    let blocks = lens.iter().max().unwrap().div_ceil(SLOTS_PER_BLOCK) + 1;
    let bits = |per_launch| {
        launch(dtype, head_dim, num, &rows_of_one_sequence(lens.clone(), blocks), per_launch).out_bits
    };
    let (together, alone) = (bits(lens.len()), bits(1));
    let row_values = num.query * head_dim;
    for (row, &len) in lens.iter().enumerate() {
        let span = row * row_values..(row + 1) * row_values;
        assert!(
            together[span.clone()] == alone[span],
            "{dtype:?} {num:?} row {row} of {} at length {len} differs from the row alone",
            lens.len()
        );
    }
}

#[test]
fn rows_of_one_user_have_the_same_bits_together_and_alone() {
    let edge = Reach::NEAR_LEN;
    for dtype in FORMATS {
        for (num, dim) in [(Heads { query: 16, kv: 2 }, 128), (Heads { query: 14, kv: 2 }, 64), (Heads { query: 32, kv: 8 }, 128)] {
            for rows in [2, 5, 16, 32] {
                for last in [rows, 16 + rows / 2, 128 + rows / 2, edge, edge + rows / 2, edge + 16 + rows / 2, 2_048 + rows / 2] {
                    check_same_bits_alone(dtype, num, dim, (last - rows + 1..=last).collect());
                }
            }
        }
    }
}

fn extreme_error(extreme: Extreme, head_dim: usize, rows: Rows) -> f64 {
    let kernel = if rows.tiles.is_empty() { "split" } else { "tiles" };
    let error = worst_error(KvDType::F16, head_dim, HEADS, Rows { extreme: Some(extreme), ..rows });
    println!("{kernel} head_dim {head_dim} {extreme:?}: worst error {error:.2e}");
    error
}

fn tiled_and_drafted_rows() -> [Rows; 2] {
    [tiled_rows(), rows_of_one_sequence((101..133).collect(), NUM_BLOCKS)]
}

#[test]
fn even_attention_to_large_values_stays_finite() {
    const NEAR_4_000: u16 = 0x6BD0;
    const NEAR_60_000: u16 = 0x7B53;
    for largest in [NEAR_4_000, NEAR_60_000] {
        for head_dim in [64, 128] {
            for rows in tiled_and_drafted_rows() {
                let error = extreme_error(Extreme::EvenAttentionTo(largest), head_dim, rows);
                assert!(error < TOLERANCE * f16_value(largest));
            }
        }
    }
}

#[test]
fn large_score_terms_may_cancel() {
    const F32_ROUNDING_NEAR_A_MILLION: f64 = 1e-2;
    for head_dim in [64, 128] {
        for rows in tiled_and_drafted_rows() {
            let limit = if rows.tiles.is_empty() { F32_ROUNDING_NEAR_A_MILLION } else { TOLERANCE };
            assert!(extreme_error(Extreme::CancellingScores, head_dim, rows) < limit);
        }
    }
}

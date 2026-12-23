use tandem::cpu::f16_to_f32;
use tandem::cuda::DeviceBuffer;
use tandem::ops::{FusedOps, HeadKvOut, HeadProjection, HeadShape, KvTables, Rope, RopeLayout};
use tandem::{CudaContext, DeviceOrdinal};

const BLOCK_SLOTS: usize = 16;
const PHYSICAL_BLOCKS: usize = 6;
const TABLE_LEN: usize = 4;
const UNTOUCHED: u8 = 0xAB;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000.0;

#[derive(Debug, Clone, Copy)]
struct Case {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    layout: RopeLayout,
    bias: bool,
    norm: bool,
    rows: usize,
}

struct Expected {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

struct Inputs {
    heads: Vec<f32>,
    bias: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    positions: Vec<u32>,
    tables: Vec<i32>,
}

impl Case {
    fn row_len(&self) -> usize {
        (self.q_heads + 2 * self.kv_heads) * self.head_dim
    }

    fn inputs(&self) -> Inputs {
        let wave = |len: usize, step: f32, scale: f32| -> Vec<f32> {
            (0..len).map(|i| (i as f32 * step).sin() * scale).collect()
        };
        Inputs {
            heads: wave(self.rows * self.row_len(), 0.37, 1.7),
            bias: wave(self.row_len(), 0.21, 0.6),
            q_norm: wave(self.head_dim, 0.11, 0.4).iter().map(|v| v + 1.0).collect(),
            k_norm: wave(self.head_dim, 0.17, 0.3).iter().map(|v| v + 0.8).collect(),
            positions: (0..self.rows as u32).map(|row| 19 + 13 * row).collect(),
            tables: (0..self.rows)
                .flat_map(|row| (0..TABLE_LEN).map(move |i| ((row * 2 + i + 1) % PHYSICAL_BLOCKS) as i32))
                .collect(),
        }
    }

    fn head(&self, inputs: &Inputs, row: usize, position: usize, norm: Option<&[f32]>) -> Vec<f32> {
        let first = position * self.head_dim;
        let row_heads = &inputs.heads[row * self.row_len()..][first..first + self.head_dim];
        let biased: Vec<f32> = row_heads
            .iter()
            .zip(&inputs.bias[first..])
            .map(|(x, b)| if self.bias { x + b } else { *x })
            .collect();
        let Some(norm) = norm.filter(|_| self.norm) else {
            return biased;
        };
        let mean_square = biased.iter().map(|x| x * x).sum::<f32>() / self.head_dim as f32;
        let scale = 1.0 / (mean_square + EPS).sqrt();
        biased.iter().zip(norm).map(|(x, w)| x * scale * w).collect()
    }

    fn rotate(&self, head: &[f32], position: u32) -> Vec<f32> {
        let half = self.head_dim / 2;
        let mut out = head.to_vec();
        for i in 0..half {
            let angle = position as f32 * THETA.powf(-2.0 * i as f32 / self.head_dim as f32);
            let (a, b) = match self.layout {
                RopeLayout::NeoX => (i, i + half),
                RopeLayout::Interleaved => (2 * i, 2 * i + 1),
            };
            out[a] = head[a] * angle.cos() - head[b] * angle.sin();
            out[b] = head[a] * angle.sin() + head[b] * angle.cos();
        }
        out
    }

    fn expected(&self, inputs: &Inputs) -> Expected {
        let mut out = Expected { q: Vec::new(), k: Vec::new(), v: Vec::new() };
        for row in 0..self.rows {
            let position = inputs.positions[row];
            for head in 0..self.q_heads {
                let q = self.head(inputs, row, head, Some(&inputs.q_norm));
                out.q.extend(self.rotate(&q, position));
            }
            for head in 0..self.kv_heads {
                let k = self.head(inputs, row, self.q_heads + head, Some(&inputs.k_norm));
                out.k.extend(self.rotate(&k, position));
                out.v.extend(self.head(inputs, row, self.q_heads + self.kv_heads + head, None));
            }
        }
        out
    }

    fn cache_start(&self, inputs: &Inputs, row: usize, head: usize) -> usize {
        let position = inputs.positions[row] as usize;
        let block = inputs.tables[row * TABLE_LEN + position / BLOCK_SLOTS] as usize;
        ((block * self.kv_heads + head) * BLOCK_SLOTS + position % BLOCK_SLOTS) * self.head_dim
    }
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for layout in [RopeLayout::NeoX, RopeLayout::Interleaved] {
        for (bias, norm) in [(false, false), (true, false), (false, true), (true, true)] {
            for (q_heads, kv_heads, head_dim, rows) in
                [(4, 2, 64, 1), (3, 3, 128, 1), (6, 2, 64, 3), (2, 1, 256, 2), (2, 2, 32, 2), (2, 1, 80, 2)]
            {
                cases.push(Case { q_heads, kv_heads, head_dim, layout, bias, norm, rows });
            }
        }
    }
    cases
}

fn upload<T: Copy, const N: usize>(ctx: &CudaContext, values: &[T], bytes: fn(T) -> [u8; N]) -> DeviceBuffer {
    let raw: Vec<u8> = values.iter().flat_map(|&v| bytes(v)).collect();
    let mut buffer = ctx.alloc(raw.len()).unwrap();
    buffer.copy_from_host(&raw).unwrap();
    buffer
}

fn untouched(ctx: &CudaContext, bytes: usize) -> DeviceBuffer {
    let mut buffer = ctx.alloc(bytes).unwrap();
    buffer.copy_from_host(&vec![UNTOUCHED; bytes]).unwrap();
    buffer
}

fn download(buffer: &DeviceBuffer, bytes: usize) -> Vec<u8> {
    let mut raw = vec![0u8; bytes];
    buffer.copy_to_host(&mut raw).unwrap();
    raw
}

fn halves(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn assert_close(what: &str, case: &Case, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what} length for {case:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-3 * w.abs().max(1.0), "{what}[{i}] is {g}, expected {w}, for {case:?}");
    }
}

struct Outputs {
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
}

fn run(ctx: &CudaContext, fused: &FusedOps, case: &Case, inputs: &Inputs, cached: bool) -> Outputs {
    let heads = upload(ctx, &inputs.heads, f32::to_le_bytes);
    let bias = upload(ctx, &inputs.bias, f32::to_le_bytes);
    let q_norm = upload(ctx, &inputs.q_norm, f32::to_le_bytes);
    let k_norm = upload(ctx, &inputs.k_norm, f32::to_le_bytes);
    let positions = upload(ctx, &inputs.positions, u32::to_le_bytes);
    let tables = upload(ctx, &inputs.tables, i32::to_le_bytes);
    let row_table: Vec<u32> = (0..case.rows as u32).collect();
    let row_table = upload(ctx, &row_table, u32::to_le_bytes);

    let q_bytes = case.rows * case.q_heads * case.head_dim * 2;
    let kv_bytes = if cached {
        PHYSICAL_BLOCKS * case.kv_heads * BLOCK_SLOTS * case.head_dim * 2
    } else {
        case.rows * case.kv_heads * case.head_dim * 4
    };
    let (q, k, v) = (untouched(ctx, q_bytes + 64), untouched(ctx, kv_bytes + 64), untouched(ctx, kv_bytes + 64));
    let stream = ctx.create_stream().unwrap();
    fused
        .fused_heads(
            &stream,
            &HeadProjection {
                heads: heads.ptr(),
                bias: case.bias.then(|| bias.ptr()),
                q_norm: case.norm.then(|| q_norm.ptr()),
                k_norm: case.norm.then(|| k_norm.ptr()),
                eps: EPS,
                q_out: q.ptr(),
                kv_out: if cached {
                    HeadKvOut::CacheF16 { k_cache: k.ptr(), v_cache: v.ptr() }
                } else {
                    HeadKvOut::RowsF32 { k: k.ptr(), v: v.ptr() }
                },
                tables: if case.rows == 1 {
                    KvTables::single(tables.ptr())
                } else {
                    KvTables::batched(tables.ptr(), row_table.ptr(), TABLE_LEN as u32, case.rows as u32)
                },
                positions: positions.ptr(),
                shape: HeadShape {
                    num_q_heads: case.q_heads as u32,
                    num_kv_heads: case.kv_heads as u32,
                    head_dim: case.head_dim as u32,
                },
                rope: Rope { theta: THETA, layout: case.layout },
            },
        )
        .unwrap();
    stream.synchronize().unwrap();

    let take = |buffer: &DeviceBuffer, bytes: usize| {
        let mut raw = download(buffer, bytes + 64);
        assert!(raw[bytes..].iter().all(|&b| b == UNTOUCHED), "wrote past the end for {case:?}");
        raw.truncate(bytes);
        raw
    };
    Outputs { q: take(&q, q_bytes), k: take(&k, kv_bytes), v: take(&v, kv_bytes) }
}

fn setup() -> (CudaContext, FusedOps) {
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("cuda context");
    let fused = FusedOps::new(&ctx).unwrap();
    (ctx, fused)
}

#[test]
fn heads_reach_the_cache_slot_of_their_row_and_nothing_else_changes() {
    let (ctx, fused) = setup();
    for case in cases() {
        let inputs = case.inputs();
        let want = case.expected(&inputs);
        let got = run(&ctx, &fused, &case, &inputs, true);
        assert_close("q", &case, &halves(&got.q), &want.q);

        for (what, raw, want) in [("k", &got.k, &want.k), ("v", &got.v, &want.v)] {
            let mut written = vec![false; raw.len() / 2];
            for row in 0..case.rows {
                for head in 0..case.kv_heads {
                    let start = case.cache_start(&inputs, row, head);
                    let from = (row * case.kv_heads + head) * case.head_dim;
                    let slot = &raw[start * 2..(start + case.head_dim) * 2];
                    assert_close(what, &case, &halves(slot), &want[from..from + case.head_dim]);
                    written[start..start + case.head_dim].fill(true);
                }
            }
            for (i, value) in raw.chunks_exact(2).enumerate() {
                assert!(written[i] || value == [UNTOUCHED; 2], "{what} slot {i} changed for {case:?}");
            }
        }
    }
}

#[test]
fn heads_reach_row_buffers_for_the_quantized_cache() {
    let (ctx, fused) = setup();
    for case in cases() {
        let inputs = case.inputs();
        let want = case.expected(&inputs);
        let got = run(&ctx, &fused, &case, &inputs, false);
        assert_close("q", &case, &halves(&got.q), &want.q);
        assert_close("k", &case, &floats(&got.k), &want.k);
        assert_close("v", &case, &floats(&got.v), &want.v);
    }
}

#[test]
fn a_row_without_a_cache_block_writes_no_keys_or_values() {
    let (ctx, fused) = setup();
    let case = Case {
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        layout: RopeLayout::NeoX,
        bias: true,
        norm: false,
        rows: 1,
    };
    let inputs = Inputs { tables: vec![-1; TABLE_LEN], ..case.inputs() };
    let got = run(&ctx, &fused, &case, &inputs, true);
    assert_close("q", &case, &halves(&got.q), &case.expected(&inputs).q);
    assert!(got.k.iter().chain(&got.v).all(|&b| b == UNTOUCHED));
}

mod common;

use std::path::PathBuf;

use tandem::{
    BatchRow, CudaContext, DeviceOrdinal, GpuOps, InferenceEngine, LoadedModel, RowOutput,
};

const COLS: usize = 1000;
const NAN_TOKEN: u32 = u32::MAX;

fn context() -> CudaContext {
    CudaContext::new(DeviceOrdinal(0)).expect("cuda context")
}

fn greedy(ctx: &CudaContext, rows: &[Vec<f32>]) -> Vec<u32> {
    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let mut logits = ctx.alloc(bytes.len()).unwrap();
    logits.copy_from_host(&bytes).unwrap();
    let mut out = ctx.alloc_pinned((rows.len() + 1) * 4).unwrap();
    out.as_mut_slice().fill(0xAB);
    let stream = ctx.create_stream().unwrap();
    GpuOps::new(ctx)
        .unwrap()
        .greedy_tokens_f32(
            &stream,
            logits.ptr(),
            out.device_ptr(),
            rows.len() as u32,
            rows[0].len() as u32,
        )
        .unwrap();
    stream.synchronize().unwrap();
    let words: Vec<u32> = out
        .as_slice()
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(words[rows.len()], 0xABAB_ABAB, "wrote past the last row");
    words[..rows.len()].to_vec()
}

fn row(fill: f32, set: &[(usize, f32)]) -> Vec<f32> {
    let mut row = vec![fill; COLS];
    for &(i, value) in set {
        row[i] = value;
    }
    row
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &value) in row.iter().enumerate() {
        if value > row[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn picks_the_largest_logit_and_the_lowest_token_on_a_tie() {
    let ctx = context();
    let cases = [
        (row(-1.0, &[(0, 2.0)]), 0),
        (row(-1.0, &[(COLS - 1, 2.0)]), COLS as u32 - 1),
        (row(-9.0, &[(700, -0.5)]), 700),
        (row(0.0, &[(300, 5.0), (301, 5.0), (44, 5.0), (999, 5.0)]), 44),
        (row(0.0, &[(256, 5.0), (512, 5.0)]), 256),
        (row(1.5, &[]), 0),
        (row(-1.0, &[(10, -0.0), (600, 0.0)]), 10),
        (row(-1.0, &[(10, 0.0), (600, -0.0)]), 10),
        (row(f32::NEG_INFINITY, &[]), 0),
        (row(f32::NEG_INFINITY, &[(812, f32::MIN)]), 812),
        (row(f32::MAX, &[(5, f32::INFINITY), (900, f32::INFINITY)]), 5),
        (row(-f32::MIN_POSITIVE, &[(77, f32::MIN_POSITIVE)]), 77),
        (row(1.0, &[(998, f32::NAN)]), NAN_TOKEN),
        (row(1.0, &[(0, -f32::NAN), (3, f32::INFINITY)]), NAN_TOKEN),
    ];
    let rows: Vec<Vec<f32>> = cases.iter().map(|(row, _)| row.clone()).collect();
    let expected: Vec<u32> = cases.iter().map(|&(_, token)| token).collect();
    assert_eq!(greedy(&ctx, &rows), expected);
}

#[test]
fn matches_a_host_scan_for_every_vocabulary_size() {
    let ctx = context();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) % 4001) as f32 * 0.01 - 20.0
    };
    for cols in [1usize, 2, 31, 33, 255, 256, 257, 4096, 32_000, 151_936] {
        let rows: Vec<Vec<f32>> = (0..7).map(|_| (0..cols).map(|_| next()).collect()).collect();
        let expected: Vec<u32> = rows.iter().map(|r| argmax(r)).collect();
        assert_eq!(greedy(&ctx, &rows), expected, "{cols} columns");
    }
}

#[test]
fn split_greedy_handles_large_vocab_ties_and_nan_across_batch_sizes() {
    let ctx = context();
    let cols = 151_936usize;
    for row_count in [1usize, 4, 16] {
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(row_count);
        let mut expected: Vec<u32> = Vec::with_capacity(row_count);
        for r in 0..row_count {
            let mut v = vec![-2.0f32; cols];
            match r % 4 {
                0 => {
                    // Tie across stage-1 partition boundaries; lowest index wins.
                    v[100_000] = 7.5;
                    v[17] = 7.5;
                    v[cols - 1] = 7.5;
                    expected.push(17);
                }
                1 => {
                    // Single NaN in late partition must propagate as NAN_TOKEN.
                    v[10] = 99.0;
                    v[cols - 123] = f32::NAN;
                    expected.push(NAN_TOKEN);
                }
                2 => {
                    // Maximum at the very last vocab element.
                    v[cols - 1] = 4.25;
                    expected.push((cols - 1) as u32);
                }
                _ => {
                    // Negative zero vs positive zero tie; lowest index wins.
                    v.fill(-1.0);
                    v[50_000] = 0.0;
                    v[12_345] = -0.0;
                    expected.push(12_345);
                }
            }
            rows.push(v);
        }
        assert_eq!(greedy(&ctx, &rows), expected, "rows={row_count}");
    }
}

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
}

fn batch(outputs: &[RowOutput]) -> Vec<BatchRow> {
    outputs
        .iter()
        .enumerate()
        .map(|(i, &output)| BatchRow { seq: i as u64, token: 1000 + 37 * i as u32, pos: 0, output })
        .collect()
}

#[test]
fn engine_reports_the_same_token_with_and_without_logits() {
    use RowOutput::{GreedyToken, Logits, Nothing};
    let path = model_path();
    if !common::has_model(&path) {
        return;
    }
    let ctx = context();
    let model = LoadedModel::load(&ctx, &path, Some(1024), None).unwrap();
    let mut engine = InferenceEngine::new(ctx, model).unwrap();
    for seq in 0..5 {
        engine.kv_mut().allocate_sequence(seq, 16).unwrap();
    }

    engine.forward_rows(&batch(&[Logits; 5])).unwrap();
    let expected: Vec<Vec<f32>> = (0..5).map(|i| engine.logits(i).to_vec()).collect();
    for (i, logits) in expected.iter().enumerate() {
        assert_eq!(engine.greedy_token(i).unwrap(), argmax(logits), "row {i}");
    }

    engine.forward_rows(&batch(&[GreedyToken, Logits, Nothing, GreedyToken, Logits])).unwrap();
    for (output, source) in [(0, 0), (1, 1), (2, 3), (3, 4)] {
        assert_eq!(engine.greedy_token(output).unwrap(), argmax(&expected[source]));
    }
    assert!(engine.logits(1) == expected[1]);
    assert!(engine.logits(3) == expected[4]);

    engine.forward_rows(&batch(&[GreedyToken])).unwrap();
    assert_eq!(engine.greedy_token(0).unwrap(), argmax(&expected[0]));
    let unread = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.logits(0).len()));
    assert!(unread.is_err(), "logits of a greedy row must not be readable");
}

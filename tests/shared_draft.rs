mod common;

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use tandem::kv_cache::KV_BLOCK_SIZE;
use tandem::model::KvDType;
use tandem::model::dflash::{DraftAsk, DraftBlock, DraftFile, DraftModel};
use tandem::{BatchRow, CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel, RowOutput};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const TARGET: &str = "qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
const DRAFTER: &str = "qwen3-8b-dflash2/qwen3-8b-dflash2-Q4_K_M.gguf";
const CONTEXT_TOKENS: usize = 4096;
const REPEATS: usize = 61;
const WARM_UP_SECONDS: u64 = 25;
const MIB: f64 = 1048576.0;
const TEXTS: [&str; 5] = [
    "The capital of France is",
    "fn main() {\n    let numbers = vec![1, 2, 3];\n    for number in &numbers {\n        println!(",
    "Once upon a time, a lighthouse keeper found a bottle on the beach. Inside it was a letter that said",
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,",
    "To make bread, mix flour, water, salt and yeast. Then knead the dough until it is smooth and let it",
];

fn model_path(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join(name);
    common::has_model(&path).then_some(path)
}

fn load_pair(context_tokens: usize) -> Option<InferenceEngine> {
    let (target, drafter) = (model_path(TARGET)?, model_path(DRAFTER)?);
    let ctx = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context");
    let file = DraftFile::open(&drafter).expect("draft file");
    let model = LoadedModel::load_beside(&ctx, &target, Some(context_tokens), None, KvDType::F16, None, Some(&file))
        .expect("target");
    let draft = DraftModel::load(&ctx, &file, &model).expect("drafter");
    println!("target {:.0} MiB, drafter {:.1} MiB", model.planned_vram_bytes() as f64 / MIB, draft.vram_bytes() as f64 / MIB);
    let before = ctx.mem_info().expect("memory").free_bytes;
    let engine = InferenceEngine::with_drafter(ctx, model, Some(draft), 0).expect("engine");
    println!("the engine took {:.1} MiB outside the plan", (before as f64 - free_bytes(&engine)) / MIB);
    Some(engine)
}

fn free_bytes(engine: &InferenceEngine) -> f64 {
    let total = CudaContext::new(DeviceOrdinal(0)).expect("CUDA context").mem_info().expect("memory").total_bytes;
    (total - engine.device_used_bytes().expect("memory")) as f64
}

fn read_text(engine: &mut InferenceEngine, seq: u64, copies: usize, spare_slots: usize) -> DraftAsk {
    let text = TEXTS[seq as usize % TEXTS.len()].repeat(copies);
    let tokens = engine.tokenizer().encode(&text, false);
    engine.kv_mut().allocate_sequence(seq, tokens.len() + spare_slots).expect("kv");
    engine.prefill(seq, &tokens, 0).expect("prefill");
    let next = engine.logits(0).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("logits").0;
    DraftAsk { seq, token: next as u32, pos: tokens.len() }
}

fn bits(block: &DraftBlock) -> (Vec<u32>, Vec<u32>) {
    (block.tokens.clone(), block.chances.iter().map(|chance| chance.to_bits()).collect())
}

fn alone(engine: &mut InferenceEngine, ask: &DraftAsk) -> (Vec<u32>, Vec<u32>) {
    bits(&engine.try_draft_block(ask.seq, ask.token, ask.pos).expect("draft").expect("room"))
}

#[test]
fn drafts_of_a_shared_pass_equal_the_drafts_of_single_passes() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair(CONTEXT_TOKENS) else { return };
    let asks: Vec<DraftAsk> = [1, 9, 3, 30, 2].iter().zip(0..).map(|(&copies, seq)| read_text(&mut engine, seq, copies, 0)).collect();
    let singles: Vec<_> = asks.iter().map(|ask| alone(&mut engine, ask)).collect();
    let held: Vec<usize> = asks.iter().map(|ask| engine.kv().block_table(ask.seq).expect("table").len()).collect();
    for order in [vec![0, 1], vec![1, 0], vec![2, 3, 1], vec![3, 0, 2, 1], vec![1, 2, 3, 4], vec![4, 3, 2, 1, 0]] {
        let picked: Vec<DraftAsk> = order.iter().map(|&user| asks[user]).collect();
        let blocks = engine.try_draft_blocks(&picked);
        assert_eq!(blocks.len(), order.len());
        for (&user, block) in order.iter().zip(blocks) {
            let block = block.expect("draft").expect("room");
            assert_eq!(bits(&block), singles[user], "user {user} in {order:?}");
        }
    }
    let after: Vec<usize> = asks.iter().map(|ask| engine.kv().block_table(ask.seq).expect("table").len()).collect();
    assert_eq!(held, after, "drafting must give its KV slots back");
}

#[test]
fn a_user_without_a_draft_leaves_the_drafts_of_the_others_alone() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair(512) else { return };
    let asks: Vec<DraftAsk> = [1, 4, 2].iter().zip(0..).map(|(&copies, seq)| read_text(&mut engine, seq, copies, 0)).collect();
    let singles: Vec<_> = asks.iter().map(|ask| alone(&mut engine, ask)).collect();
    let at_the_end = DraftAsk { pos: 512 - 4, ..asks[1] };
    let unknown_token = DraftAsk { token: engine.config().vocab_size as u32, ..asks[1] };
    for (bad, is_error) in [(at_the_end, false), (unknown_token, true)] {
        let mut blocks = engine.try_draft_blocks(&[asks[0], bad, asks[2]]).into_iter();
        let mut next = || blocks.next().expect("one answer per user");
        assert_eq!(bits(&next().expect("draft").expect("room")), singles[0]);
        match next() {
            Err(_) => assert!(is_error),
            Ok(block) => assert!(block.is_none() && !is_error),
        }
        assert_eq!(bits(&next().expect("draft").expect("room")), singles[2]);
    }
}

#[test]
fn a_nearly_full_cache_gives_every_user_the_draft_it_gets_alone() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair(512) else { return };
    let asks: Vec<DraftAsk> = [1, 4, 2].iter().zip(0..).map(|(&copies, seq)| read_text(&mut engine, seq, copies, 0)).collect();
    let singles: Vec<_> = asks.iter().map(|ask| alone(&mut engine, ask)).collect();
    let free = engine.free_kv_blocks();
    for spare in [0, 1, 2] {
        engine.kv_mut().allocate_sequence(99, (free - spare) * KV_BLOCK_SIZE).expect("most of the cache");
        for ((ask, single), block) in asks.iter().zip(&singles).zip(engine.try_draft_blocks(&asks)) {
            let missing = (ask.pos + 16).div_ceil(KV_BLOCK_SIZE) - ask.pos.div_ceil(KV_BLOCK_SIZE);
            let block = block.expect("a full cache is no error").map(|block| bits(&block));
            assert_eq!(block.as_ref(), (missing <= spare).then_some(single), "{spare} spare blocks, {ask:?}");
        }
        engine.kv_mut().release_sequence(99);
    }
}

fn ms_of(run: impl FnOnce()) -> f64 {
    let started = Instant::now();
    run();
    started.elapsed().as_secs_f64() * 1000.0
}

fn rows_for(asks: &[DraftAsk], rows: usize) -> Vec<BatchRow> {
    let share = |user: usize| rows / asks.len() + usize::from(user < rows % asks.len());
    asks.iter()
        .enumerate()
        .flat_map(|(user, ask)| {
            (0..share(user)).map(move |i| BatchRow { seq: ask.seq, token: 100 + i as u32, pos: ask.pos + i, output: RowOutput::GreedyToken })
        })
        .collect()
}

fn warm_up(engine: &mut InferenceEngine, asks: &[DraftAsk]) {
    let started = Instant::now();
    while started.elapsed().as_secs() < WARM_UP_SECONDS {
        engine.forward_rows(&rows_for(asks, 16)).expect("warm up");
        engine.try_draft_blocks(asks).into_iter().for_each(|block| assert!(block.expect("draft").is_some()));
    }
}

fn print_in_turns<T>(label: &str, cases: &[(String, T)], mut run: impl FnMut(&T)) {
    let mut times = vec![Vec::with_capacity(REPEATS); cases.len()];
    for repeat in 0..REPEATS + 2 {
        for ((_, case), times) in cases.iter().zip(&mut times) {
            let ms = ms_of(|| run(case));
            if repeat >= 2 {
                times.push(ms);
            }
        }
    }
    println!("{label}");
    for ((name, _), mut times) in cases.iter().zip(times) {
        times.sort_by(f64::total_cmp);
        let at = |share: usize| times[(REPEATS - 1) * share / 10];
        println!("  {name}: median {:.2} ms, 10% {:.2}, 90% {:.2}, range {:.2} to {:.2}", at(5), at(1), at(9), at(0), at(10));
    }
}

#[test]
#[ignore = "timing run, needs an idle GPU"]
fn shared_pass_costs() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut engine) = load_pair(CONTEXT_TOKENS) else { return };
    let mut is_warm = false;
    for copies in [8, 24] {
        let asks: Vec<DraftAsk> = (0..4).map(|seq| read_text(&mut engine, seq, copies, 64)).collect();
        if !is_warm {
            warm_up(&mut engine, &asks);
            is_warm = true;
        }
        let positions: Vec<usize> = asks.iter().map(|ask| ask.pos).collect();
        let users: Vec<(String, usize)> = (1..=4).map(|users| (format!("{users} users"), users)).collect();
        print_in_turns(&format!("drafter pass, positions {positions:?}"), &users, |&users| {
            engine.try_draft_blocks(&asks[..users]).into_iter().for_each(|block| assert!(block.expect("draft").is_some()));
        });
        let sizes: Vec<(String, Vec<BatchRow>)> =
            [4, 8, 12, 16, 20, 24, 28, 32].map(|rows| (format!("{rows} rows"), rows_for(&asks, rows))).into();
        print_in_turns("main pass, 4 users", &sizes, |rows| engine.forward_rows(rows).expect("forward"));
        for seq in 0..4 {
            engine.kv_mut().release_sequence(seq);
        }
    }
}

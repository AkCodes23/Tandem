//! The inference engine. A forward pass takes a batch of token rows from any mix of sequences and
//! leaves logits for the rows that asked for them.

use std::collections::BTreeSet;
use std::time::Instant;

use crate::cuda::graph::{CudaGraphRunner, DeviceStepState};
use crate::cuda::{CapturedGraph, CudaContext, CudaStream, PinnedHostBuffer};
use crate::error::{Result, TandemError};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
use crate::memory::vram_arena::{configure_l2_persisting_window, reset_l2_persisting_window};
use crate::model::batch_graphs::{BatchGraphs, BatchShape, Stage};
use crate::model::cpu_pass::{CpuPass, CpuRow};
use crate::model::dflash::{DraftBlock, DraftModel, DraftPass};
use crate::model::gpu_pass::{GpuKernels, GpuPass, RowInputs};
use crate::model::scratch::{BatchInputs, MAX_BATCH_ROWS, MAX_BATCH_SEQS, MAX_LOGIT_ROWS};
use crate::model::stream::{STREAM_MIN_ROWS, StreamPass, StreamSlots, TouchedBlocks, WeightLane};
use crate::model::token_table::TableRows;
use crate::model::{KvDType, LoadedModel, ModelConfig, ShortContext};
use crate::ops::{AttentionOps, AttentionTile, GpuOps, KvTables, Reach};
use crate::sampler::Sampler;
use crate::speculative::{PassCosts, PassSize};

const F32_BYTES: usize = size_of::<f32>();
const NAN_LOGITS: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOutput {
    Nothing,
    GreedyToken,
    Logits,
}

impl RowOutput {
    pub fn for_sampler(sampler: &Sampler) -> Self {
        match sampler.picks_largest_logit() {
            true => Self::GreedyToken,
            false => Self::Logits,
        }
    }
}

/// One token to run. Its KV slot must already be allocated in the engine's KV manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchRow {
    pub seq: u64,
    pub token: u32,
    pub pos: usize,
    pub output: RowOutput,
}

impl BatchRow {
    fn uses_head(&self) -> bool {
        self.output != RowOutput::Nothing
    }
}

/// Activation bytes that crossed PCIe for the CPU layers of a hybrid model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PcieTraffic {
    pub weight_bytes: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub rows: u64,
}

impl PcieTraffic {
    pub fn bytes_per_token(&self) -> f64 {
        (self.h2d_bytes + self.d2h_bytes) as f64 / self.rows.max(1) as f64
    }
}

/// Batch rows in launch order: rows without an output grouped by sequence, then the rest.
struct Batch {
    rows: Vec<BatchRow>,
    /// Table slot of each row.
    slots: Vec<u32>,
    /// Sequence that owns each table slot.
    seqs: Vec<u64>,
    /// Tiles over the leading rows without an output.
    tiles: Vec<AttentionTile>,
    outputs: Vec<RowOutput>,
}

impl Batch {
    fn user_step(&self) -> u32 {
        let slots = &self.slots[self.rows.len() - self.outputs.len()..];
        let users: BTreeSet<u32> = slots.iter().copied().collect();
        (users.len() as u32).next_power_of_two()
    }

    fn reach(&self) -> Reach {
        let tiled: usize = self.tiles.iter().map(|t| t.rows as usize).sum();
        match &self.rows[tiled..] {
            [] => Reach::Near,
            rows => Reach::of(rows.iter().map(|r| r.pos + 1)),
        }
    }
}

pub struct InferenceEngine {
    pub(super) ctx: CudaContext,
    pub(super) stream: CudaStream,
    // The graphs launch functions of `kernels`, so they are declared, and dropped, before it.
    graph: CudaGraphRunner,
    far_graph: CudaGraphRunner,
    batch_graphs: BatchGraphs,
    draft_graph: Option<CapturedGraph>,
    kernels: GpuKernels,
    drafter: Option<DraftModel>,
    costs: PassCosts,
    pub(super) model: LoadedModel,
    cpu: Option<CpuPass>,
    weight_lane: Option<WeightLane>,
    table_rows: Option<TableRows>,
    stream_min_rows: usize,
    /// What the device's block tables hold, so unchanged entries are not uploaded again.
    table_shadow: Vec<u32>,
    logits_host: PinnedHostBuffer,
    greedy_host: PinnedHostBuffer,
    outputs: Vec<RowOutput>,
    l2_window_mib: usize,
    l2_window_active: bool,
    pcie: PcieTraffic,
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        if self.l2_window_active {
            let _ = reset_l2_persisting_window(&self.ctx, &self.stream);
        }
    }
}

impl InferenceEngine {
    pub fn new(ctx: CudaContext, model: LoadedModel) -> Result<Self> {
        Self::with_l2_window(ctx, model, 0)
    }

    pub fn with_l2_window(
        ctx: CudaContext,
        model: LoadedModel,
        l2_window_mib: usize,
    ) -> Result<Self> {
        Self::with_drafter(ctx, model, None, l2_window_mib)
    }

    pub fn with_drafter(
        ctx: CudaContext,
        mut model: LoadedModel,
        drafter: Option<DraftModel>,
        l2_window_mib: usize,
    ) -> Result<Self> {
        let kernels = GpuKernels::new(&ctx)?;
        if kernels.attn.check_heads(KvDType::F16, &model.config).is_err() {
            model.stream_slots = None;
        }
        if model.split_plan.gpu_layers > 0 {
            kernels.attn.check_heads(model.kv_dtype, &model.config)?;
        }
        let stream = ctx.create_stream()?;
        let l2_window_active = configure_l2_window(&ctx, &stream, &model, l2_window_mib)?;
        let logits_bytes = MAX_LOGIT_ROWS * model.config.vocab_size * F32_BYTES;
        let table_words = MAX_BATCH_SEQS * model.scratch.inputs.table_stride;
        let mut engine = Self {
            kernels,
            graph: CudaGraphRunner::new(&ctx)?,
            far_graph: CudaGraphRunner::new(&ctx)?,
            batch_graphs: BatchGraphs::default(),
            costs: PassCosts::new(model.is_hybrid()),
            draft_graph: None,
            drafter,
            weight_lane: model.stream_slots.map(|_| WeightLane::new(&ctx)).transpose()?,
            table_rows: TableRows::for_model(&ctx, &model)?,
            stream_min_rows: STREAM_MIN_ROWS,
            cpu: model.is_hybrid().then(|| CpuPass::new(&model.config)).transpose()?,
            table_shadow: vec![u32::MAX; table_words],
            logits_host: ctx.alloc_pinned(logits_bytes)?,
            greedy_host: ctx.alloc_pinned(MAX_LOGIT_ROWS * size_of::<u32>())?,
            outputs: Vec::new(),
            l2_window_mib,
            l2_window_active,
            pcie: PcieTraffic::default(),
            stream,
            model,
            ctx,
        };
        if engine.cpu.is_none() {
            engine.capture_decode_graph(Reach::Near)?;
            engine.capture_decode_graph(Reach::Far)?;
            engine.capture_draft_graph()?;
        }
        Ok(engine)
    }

    pub fn failure(&self) -> Option<&str> {
        self.ctx.failure()
    }

    pub fn is_hybrid(&self) -> bool {
        self.model.is_hybrid()
    }

    pub fn gpu_layer_count(&self) -> usize {
        self.model.split_plan.gpu_layers
    }

    pub fn cpu_layer_count(&self) -> usize {
        self.model.split_plan.cpu_layers
    }

    pub fn set_stream_min_rows(&mut self, rows: usize) {
        self.stream_min_rows = rows;
    }

    /// Boundary traffic since the last `reset_pcie_traffic`.
    pub fn pcie_traffic(&self) -> PcieTraffic {
        self.pcie
    }

    pub fn reset_pcie_traffic(&mut self) {
        self.pcie = PcieTraffic::default();
    }

    pub fn config(&self) -> &ModelConfig {
        &self.model.config
    }

    pub fn short_context(&self) -> Option<ShortContext> {
        self.model.short_context
    }

    pub fn tokenizer(&self) -> &crate::tokenizer::Tokenizer {
        &self.model.tokenizer
    }

    pub fn kv(&self) -> &PagedKvManager {
        &self.model.kv_manager
    }

    pub fn kv_mut(&mut self) -> &mut PagedKvManager {
        &mut self.model.kv_manager
    }

    pub fn active_kv_blocks(&self) -> usize {
        self.model.kv_manager.active_blocks()
    }

    pub fn free_kv_blocks(&self) -> usize {
        self.model.kv_manager.free_blocks()
    }

    pub fn mapped_vram_bytes(&self) -> usize {
        self.model.mapped_vram_bytes()
    }

    pub fn total_kv_blocks(&self) -> usize {
        self.model.kv_manager.total_blocks()
    }

    /// Captures of the single-token decode graph.
    pub fn graph_captures(&self) -> u64 {
        self.graph.captures() + self.far_graph.captures()
    }

    /// Replays of the single-token decode graph.
    pub fn graph_replays(&self) -> u64 {
        self.graph.replays() + self.far_graph.replays()
    }

    pub fn l2_window_mib(&self) -> usize {
        self.l2_window_mib
    }

    /// Device memory in use by every process, in bytes.
    pub fn device_used_bytes(&self) -> Result<usize> {
        let info = self.ctx.mem_info()?;
        Ok(info.total_bytes.saturating_sub(info.free_bytes))
    }

    /// The token `sampler` picks for the `index`-th row with an output in the last batch.
    ///
    /// # Panics
    /// If the row was not run with `RowOutput::for_sampler(sampler)`.
    pub fn sample_row(&self, index: usize, sampler: &mut Sampler, history: &[u32]) -> Result<u32> {
        match sampler.picks_largest_logit() {
            true => self.greedy_token(index),
            false => sampler.sample(self.logits(index), history),
        }
    }

    /// The token with the largest logit in the `index`-th row with an output in the last batch,
    /// lowest token first on a tie.
    ///
    /// # Panics
    /// If that batch had `index` outputs or fewer.
    pub fn greedy_token(&self, index: usize) -> Result<u32> {
        assert!(index < self.outputs.len(), "output {index} of {}", self.outputs.len());
        // SAFETY: the buffer holds MAX_LOGIT_ROWS tokens, and `forward_rows` synced the stream
        // after the kernel that wrote them.
        let token = unsafe { self.greedy_host.as_ptr().cast::<u32>().add(index).read_volatile() };
        match token {
            NAN_LOGITS => Err(TandemError::invalid_input(
                "InferenceEngine::greedy_token",
                format!("the logits of output {index} contain NaN"),
            )),
            token => Ok(token),
        }
    }

    /// Logits of the `index`-th row with an output in the last batch.
    ///
    /// # Panics
    /// If that row did not ask for `RowOutput::Logits`.
    pub fn logits(&self, index: usize) -> &[f32] {
        assert_eq!(self.outputs.get(index), Some(&RowOutput::Logits), "output {index}");
        let vocab = self.model.config.vocab_size;
        let bytes = self.logits_host.as_slice();
        // SAFETY: the buffer is page-aligned, holds MAX_LOGIT_ROWS * vocab floats, and every bit
        // pattern is a valid f32.
        let floats = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / F32_BYTES)
        };
        &floats[index * vocab..(index + 1) * vocab]
    }

    /// Runs `rows` through the model and stores their K/V. Rows of one sequence see each other in
    /// position order, whatever their order in the slice. Every earlier position of a row's sequence
    /// must be in `rows` or already stored, because the row attends to all of them.
    pub fn forward_rows(&mut self, rows: &[BatchRow]) -> Result<()> {
        let started = Instant::now();
        self.outputs.clear();
        let batch = self.plan_batch(rows)?;
        self.upload_tables(&batch.seqs)?;
        let tokens: Vec<u32> = batch.rows.iter().map(|row| row.token).collect();
        let ran = self.send_table_rows(&tokens).and_then(|()| match (&batch.rows[..], self.cpu.is_some()) {
            ([row], false) => self.replay_decode_graph(*row),
            _ => self.run_batch(&batch),
        });
        // Sync even after a failed launch, so no kernel outlives the buffers it uses.
        let synced = self.stream.synchronize();
        ran.and(synced)?;
        self.read_logits(batch.outputs)?;
        let tokens_of = |seq: &u64| batch.rows.iter().filter(|row| row.seq == *seq).map(|row| row.pos + 1).max();
        let size = PassSize {
            rows: rows.len(),
            sequence_tokens: batch.seqs.iter().filter_map(tokens_of).sum(),
            row_tokens: rows.iter().map(|row| row.pos + 1).sum(),
        };
        self.costs.saw_pass(size, started.elapsed().as_secs_f32() * 1000.0);
        Ok(())
    }

    pub fn kv_dtype(&self) -> KvDType {
        self.model.kv_dtype
    }

    pub fn pass_costs(&self) -> PassCosts {
        self.costs
    }

    fn plan_batch(&self, rows: &[BatchRow]) -> Result<Batch> {
        let invalid = |reason: String| {
            Err(TandemError::invalid_input("InferenceEngine::forward_rows", reason))
        };
        let logit_rows = rows.iter().filter(|r| r.uses_head()).count();
        if rows.is_empty() || rows.len() > MAX_BATCH_ROWS || logit_rows > MAX_LOGIT_ROWS {
            return invalid(format!(
                "batch of {} rows with {logit_rows} logit rows, limits are {MAX_BATCH_ROWS} and {MAX_LOGIT_ROWS}",
                rows.len()
            ));
        }
        let mut rows = rows.to_vec();
        // Stable, so the rows with an output keep the caller's order.
        rows.sort_by_key(|r| (r.uses_head(), if r.uses_head() { 0 } else { r.seq }));

        let mut seqs: Vec<u64> = Vec::new();
        let mut slots = Vec::with_capacity(rows.len());
        for row in &rows {
            if row.token as usize >= self.model.config.vocab_size {
                return invalid(format!("token {} is outside the vocabulary", row.token));
            }
            let blocks = self.model.kv_manager.block_table(row.seq).map_or(0, <[_]>::len);
            if row.pos >= blocks * KV_BLOCK_SIZE {
                return invalid(format!("sequence {} has no KV slot for position {}", row.seq, row.pos));
            }
            let slot = seqs.iter().position(|&s| s == row.seq).unwrap_or_else(|| {
                seqs.push(row.seq);
                seqs.len() - 1
            });
            slots.push(slot as u32);
        }
        let mut kv_slots: Vec<(u64, usize)> = rows.iter().map(|r| (r.seq, r.pos)).collect();
        kv_slots.sort_unstable();
        if let Some(pair) = kv_slots.windows(2).find(|pair| pair[0] == pair[1]) {
            return invalid(format!("sequence {} has two rows for position {}", pair[0].0, pair[0].1));
        }
        if seqs.len() > MAX_BATCH_SEQS {
            return invalid(format!("{} sequences, limit is {MAX_BATCH_SEQS}", seqs.len()));
        }
        let tiles = match AttentionOps::supports_tiles(self.model.config.head_dim) {
            true => attention_tiles(&rows[..rows.len() - logit_rows], &slots),
            false => Vec::new(),
        };
        let outputs = rows[rows.len() - logit_rows..].iter().map(|r| r.output).collect();
        Ok(Batch { rows, slots, seqs, tiles, outputs })
    }

    /// Brings the device's block tables up to date, sending only the span that changed.
    fn upload_tables(&mut self, seqs: &[u64]) -> Result<()> {
        let inputs = self.model.scratch.inputs;
        for (slot, &seq) in seqs.iter().enumerate() {
            let blocks = self.model.kv_manager.block_table(seq).unwrap_or_default();
            let start = slot * inputs.table_stride;
            let shadow = &mut self.table_shadow[start..start + blocks.len()];
            let differs = |i: &usize| shadow[*i] != blocks[*i].0;
            let Some(first) = (0..blocks.len()).find(differs) else {
                continue;
            };
            let last = (first..blocks.len()).rfind(differs).unwrap_or(first);
            let changed: Vec<u32> = blocks[first..=last].iter().map(|b| b.0).collect();
            let offset = inputs.byte_offset(BatchInputs::TABLES_WORD + start + first);
            self.model.arena.copy_from_host_at(&self.ctx, offset, &le_bytes(&changed))?;
            shadow[first..=last].copy_from_slice(&changed);
        }
        Ok(())
    }

    fn send_table_rows(&mut self, tokens: &[u32]) -> Result<()> {
        match self.table_rows.as_mut() {
            Some(rows) => rows.send(&self.ctx, &self.stream, &mut self.model, tokens),
            None => Ok(()),
        }
    }

    fn capture_decode_graph(&mut self, reach: Reach) -> Result<()> {
        let graph = if reach == Reach::Near { &mut self.graph } else { &mut self.far_graph };
        let state = graph.step_state_ptr();
        let rows = RowInputs {
            count: 1,
            token_ids: GpuOps::token_id_ptr_from_step_state(state)?,
            positions: GpuOps::pos_ptr_from_step_state(state)?,
            seq_lens: GpuOps::seq_len_ptr_from_step_state(state)?,
            tables: KvTables::single(self.model.scratch.inputs.tables()).with_reach(reach),
            tiles: self.model.scratch.inputs.tiles(),
            tile_count: 0,
            tiled_rows: 0,
        };
        let (kernels, model, drafter) = (&self.kernels, &self.model, self.drafter.as_ref());
        let greedy_out = self.greedy_host.device_ptr();
        graph.capture(&self.stream, |stream| {
            let pass = GpuPass { kernels, stream, model, rows, greedy_out };
            run_whole_pass(&pass, drafter, 1)
        })
    }

    fn capture_draft_graph(&mut self) -> Result<()> {
        let Some(draft) = self.drafter.as_ref() else {
            return Ok(());
        };
        let (kernels, target) = (&self.kernels, &self.model);
        let graph = self.stream.capture(|stream| DraftPass { kernels, stream, target, draft }.draft_block())?;
        self.draft_graph = Some(graph);
        Ok(())
    }

    pub fn draft_block_size(&self) -> Option<usize> {
        self.drafter.as_ref().map(DraftModel::block_size)
    }

    pub fn try_draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<Option<DraftBlock>> {
        let Some(size) = self.draft_block_size().filter(|size| pos + size <= self.config().max_context_length) else {
            return Ok(None);
        };
        let kv = self.kv_mut();
        let held = kv.block_table(seq).map_or(0, <[_]>::len);
        let needed = PagedKvManager::blocks_for_tokens(pos + size);
        let has_room = (held..needed).all(|block| kv.append_token_slot(seq, block * KV_BLOCK_SIZE + 1).is_ok());
        let block = has_room.then(|| self.draft_block(seq, token, pos)).transpose();
        self.kv_mut().truncate_sequence(seq, held * KV_BLOCK_SIZE)?;
        block
    }

    pub fn draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<DraftBlock> {
        let started = Instant::now();
        let invalid = |reason: String| TandemError::invalid_input("InferenceEngine::draft_block", reason);
        let size = self.draft_block_size().ok_or_else(|| invalid("no draft model is loaded".to_string()))?;
        let slots = self.model.kv_manager.block_table(seq).map_or(0, <[_]>::len) * KV_BLOCK_SIZE;
        if pos + size > slots || token as usize >= self.model.config.vocab_size {
            return Err(invalid(format!(
                "token {token} at position {pos} needs {size} KV slots, sequence {seq} has {slots}"
            )));
        }
        self.upload_tables(&[seq])?;
        let tokens = self.drafter.as_ref().map(|drafter| drafter.block_tokens(token)).unwrap_or_default();
        let sent = self.send_table_rows(&tokens);
        let (Some(drafter), Some(graph)) = (self.drafter.as_mut(), self.draft_graph.as_ref()) else {
            return Err(invalid("no draft model is loaded".to_string()));
        };
        drafter.write_request(token, pos as u32);
        // SAFETY: the graph refers to buffers and modules that `self` owns, and the stream is synced below.
        let ran = sent.and_then(|()| unsafe { graph.launch(&self.stream) });
        let synced = self.stream.synchronize();
        ran.and(synced)?;
        let block = drafter.read_block();
        self.costs.saw_block(started.elapsed().as_secs_f32() * 1000.0);
        block
    }

    fn replay_decode_graph(&mut self, row: BatchRow) -> Result<()> {
        let reach = Reach::of([row.pos + 1]);
        let inputs = &self.model.scratch.inputs;
        let state = DeviceStepState {
            token_id: row.token,
            pos: row.pos as u32,
            seq_len: row.pos as u32 + 1,
            batch_size: 1,
            block_table_ptr: inputs.tables().as_raw(),
            block_table_stride: inputs.table_stride as u32,
            _pad: 0,
        };
        let graph = if reach == Reach::Near { &mut self.graph } else { &mut self.far_graph };
        graph.update_step_state(&self.stream, &state)?;
        // SAFETY: the graph refers to buffers and modules that `self` owns, and `forward_rows`
        // syncs the stream before it returns.
        unsafe { graph.replay(&self.stream) }
    }

    fn run_batch(&mut self, batch: &Batch) -> Result<()> {
        let inputs = self.model.scratch.inputs;
        let columns = batch_columns(batch);
        self.model.arena.copy_from_host_at(&self.ctx, inputs.byte_offset(0), &le_bytes(&columns))?;

        let count = batch.rows.len() as u32;
        let stride = inputs.table_stride as u32;
        let rows = RowInputs {
            count,
            token_ids: inputs.token_ids(),
            positions: inputs.positions(),
            seq_lens: inputs.seq_lens(),
            tables: KvTables::batched(inputs.tables(), inputs.row_table(), stride, count)
                .with_users(batch.user_step())
                .with_reach(batch.reach()),
            tiles: inputs.tiles(),
            tile_count: batch.tiles.len() as u32,
            tiled_rows: batch.tiles.iter().map(|t| t.rows).sum(),
        };
        match self.cpu.is_some() {
            true => self.run_hybrid(batch, rows),
            false => self.replay_batch_graph(batch, rows),
        }
    }

    fn replay_batch_graph(&mut self, batch: &Batch, rows: RowInputs) -> Result<()> {
        let logit_rows = batch.outputs.len() as u32;
        let shape = BatchShape {
            stage: Stage::WholePass,
            rows: rows.count,
            logit_rows,
            tile_count: rows.tile_count,
            tiled_rows: rows.tiled_rows,
            user_step: batch.user_step(),
            reach: batch.reach(),
        };
        let (kernels, model, drafter) = (&self.kernels, &self.model, self.drafter.as_ref());
        let greedy_out = self.greedy_host.device_ptr();
        let record = |stream: &CudaStream| {
            run_whole_pass(&GpuPass { kernels, stream, model, rows, greedy_out }, drafter, logit_rows)
        };
        // SAFETY: the launches read only `shape` and what `self` owns at fixed addresses, and the
        // stream is synced before `forward_rows` returns.
        unsafe { self.batch_graphs.launch(&self.stream, shape, record) }
    }

    fn run_hybrid(&mut self, batch: &Batch, rows: RowInputs) -> Result<()> {
        let logit_rows = batch.outputs.len() as u32;
        let slots = self.model.stream_slots.filter(|_| batch.rows.len() >= self.stream_min_rows);
        if let Some(slots) = slots {
            self.gpu_pass(rows).embed_and_run_layers()?;
            self.stream_cpu_layers(batch, rows, slots)?;
            return match logit_rows {
                0 => Ok(()),
                _ => self.gpu_pass(rows).compute_logits(rows.count - logit_rows, logit_rows, true),
            };
        }
        let shape = BatchShape {
            stage: Stage::GpuLayers,
            rows: rows.count,
            logit_rows: 0,
            tile_count: rows.tile_count,
            tiled_rows: rows.tiled_rows,
            user_step: batch.user_step(),
            reach: batch.reach(),
        };
        let has_gpu_layers = !self.model.weights.layers.is_empty();
        self.replay_stage(shape, rows, |pass| {
            pass.embed_and_run_layers()?;
            if has_gpu_layers { pass.finish_residual() } else { Ok(()) }
        })?;
        self.stream.synchronize()?;
        self.run_cpu_layers(batch)?;
        if logit_rows == 0 {
            return Ok(());
        }
        let shape = BatchShape { stage: Stage::Logits, logit_rows, tile_count: 0, tiled_rows: 0, user_step: 1, reach: Reach::Near, ..shape };
        self.replay_stage(shape, rows, |pass| pass.compute_logits(rows.count - logit_rows, logit_rows, false))
    }

    fn gpu_pass(&self, rows: RowInputs) -> GpuPass<'_> {
        GpuPass {
            kernels: &self.kernels,
            stream: &self.stream,
            model: &self.model,
            rows,
            greedy_out: self.greedy_host.device_ptr(),
        }
    }

    fn replay_stage(
        &mut self,
        shape: BatchShape,
        rows: RowInputs,
        launches: impl FnOnce(&GpuPass<'_>) -> Result<()>,
    ) -> Result<()> {
        let (kernels, model) = (&self.kernels, &self.model);
        let greedy_out = self.greedy_host.device_ptr();
        let record = |stream: &CudaStream| launches(&GpuPass { kernels, stream, model, rows, greedy_out });
        // SAFETY: the launches read only `shape` and what `self` owns at fixed addresses, and the
        // stream is synced before the next stage and before `forward_rows` returns.
        unsafe { self.batch_graphs.launch(&self.stream, shape, record) }
    }

    fn stream_cpu_layers(&mut self, batch: &Batch, rows: RowInputs, slots: StreamSlots) -> Result<()> {
        let blocks = self.touched_blocks(batch);
        let (Some(cpu), Some(lane)) = (&self.cpu, &mut self.weight_lane) else {
            return Err(TandemError::invalid_input("InferenceEngine::stream_cpu_layers", "no CPU layers"));
        };
        cpu.pool().set_width(cpu.pool().num_threads());
        let sent = StreamPass {
            ctx: &self.ctx,
            kernels: &self.kernels,
            compute: &self.stream,
            lane,
            pool: cpu.pool(),
            model: &mut self.model,
            rows,
            greedy_out: self.greedy_host.device_ptr(),
            slots,
            blocks,
        }
        .run()?;
        self.pcie.weight_bytes += sent;
        self.pcie.rows += batch.rows.len() as u64;
        Ok(())
    }

    fn touched_blocks(&self, batch: &Batch) -> TouchedBlocks {
        let manager = &self.model.kv_manager;
        let table = |row: &BatchRow| manager.block_table(row.seq).unwrap_or_default();
        let span = |ids: &mut dyn Iterator<Item = usize>| {
            ids.fold(usize::MAX..0, |span, id| span.start.min(id)..span.end.max(id + 1))
        };
        TouchedBlocks {
            used: span(&mut batch.rows.iter().flat_map(|row| {
                table(row)[..=row.pos / KV_BLOCK_SIZE].iter().map(|block| block.0 as usize)
            })),
            written: span(&mut batch.rows.iter().map(|row| table(row)[row.pos / KV_BLOCK_SIZE].0 as usize)),
        }
    }

    /// Runs the CPU layers on the residual stream in `x_f32`, then returns the rows that need
    /// logits to the GPU.
    fn run_cpu_layers(&mut self, batch: &Batch) -> Result<()> {
        let missing = || TandemError::invalid_input("InferenceEngine::run_cpu_layers", "no CPU layers");
        let cpu = self.cpu.as_mut().ok_or_else(missing)?;
        let kv = self.model.cpu_kv_cache.as_mut().ok_or_else(missing)?;
        let hidden = self.model.config.hidden_dim;
        let offset = self.model.scratch.x_f32_offset;
        let count = batch.rows.len();

        let residual = &mut cpu.residual_mut()[..count * hidden];
        self.model.arena.copy_to_host_at(&self.ctx, offset, f32_bytes_mut(residual))?;
        let manager = &self.model.kv_manager;
        let rows: Vec<CpuRow<'_>> = batch
            .rows
            .iter()
            .map(|row| CpuRow {
                pos: row.pos,
                blocks: manager.block_table(row.seq).unwrap_or_default(),
            })
            .collect();
        cpu.run(&self.model.config, &self.model.cpu_layers, kv, &rows)?;

        let first = (count - batch.outputs.len()) * hidden;
        let returned = f32_bytes_mut(&mut cpu.residual_mut()[first..count * hidden]);
        self.pcie.d2h_bytes += (count * hidden * F32_BYTES) as u64;
        self.pcie.h2d_bytes += returned.len() as u64;
        self.pcie.rows += count as u64;
        self.model.arena.copy_from_host_at(&self.ctx, offset + first * F32_BYTES, returned)
    }

    fn read_logits(&mut self, outputs: Vec<RowOutput>) -> Result<()> {
        let row_bytes = self.model.config.vocab_size * F32_BYTES;
        let mut first = 0usize;
        for run in outputs.chunk_by(|a, b| a == b) {
            let (start, end) = (first * row_bytes, (first + run.len()) * row_bytes);
            first += run.len();
            if run[0] == RowOutput::Logits {
                let host = &mut self.logits_host.as_mut_slice()[start..end];
                let offset = self.model.scratch.logits_offset + start;
                self.model.arena.copy_to_host_at(&self.ctx, offset, host)?;
            }
        }
        self.outputs = outputs;
        Ok(())
    }
}

fn run_whole_pass(pass: &GpuPass<'_>, drafter: Option<&DraftModel>, logit_rows: u32) -> Result<()> {
    let count = pass.rows.count;
    let draft_pass =
        drafter.map(|draft| DraftPass { kernels: pass.kernels, stream: pass.stream, target: pass.model, draft });
    match &draft_pass {
        Some(draft_pass) => pass.embed_and_tap_layers(|layer| draft_pass.capture(layer, count))?,
        None => pass.embed_and_run_layers()?,
    }
    if logit_rows > 0 {
        let has_layers = !pass.model.weights.layers.is_empty();
        pass.compute_logits(count - logit_rows, logit_rows, has_layers)?;
    }
    draft_pass.map_or(Ok(()), |draft_pass| draft_pass.inject(&pass.rows))
}

/// Splits rows that are grouped by sequence into tiles. `slots` holds each row's block table.
fn attention_tiles(rows: &[BatchRow], slots: &[u32]) -> Vec<AttentionTile> {
    let mut tiles = Vec::new();
    let mut first = 0usize;
    for group in rows.chunk_by(|a, b| a.seq == b.seq) {
        for chunk in group.chunks(AttentionTile::MAX_ROWS) {
            tiles.push(AttentionTile {
                first_row: first as u32,
                rows: chunk.len() as u32,
                table: slots[first],
                max_len: chunk.iter().map(|r| r.pos as u32 + 1).max().unwrap_or(0),
            });
            first += chunk.len();
        }
    }
    tiles
}

/// Lays out the row columns and the attention tiles as `BatchInputs` describes.
fn batch_columns(batch: &Batch) -> Vec<u32> {
    let mut columns = vec![0u32; BatchInputs::TABLES_WORD];
    for (i, (row, &slot)) in batch.rows.iter().zip(&batch.slots).enumerate() {
        columns[i] = row.token;
        columns[MAX_BATCH_ROWS + i] = row.pos as u32;
        columns[2 * MAX_BATCH_ROWS + i] = row.pos as u32 + 1;
        columns[3 * MAX_BATCH_ROWS + i] = slot;
    }
    let tiles: Vec<u32> = batch.tiles.iter().flat_map(AttentionTile::words).collect();
    columns[BatchInputs::TILES_WORD..][..tiles.len()].copy_from_slice(&tiles);
    columns
}

fn le_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 has no padding, every bit pattern is valid for both types, and u8 has no
    // alignment requirement.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), size_of_val(values))
    }
}

fn configure_l2_window(
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    window_mib: usize,
) -> Result<bool> {
    let scratch = model.arena.scratch_region();
    let window_bytes = window_mib.saturating_mul(1024 * 1024).min(scratch.byte_len);
    if window_bytes == 0 {
        return Ok(false);
    }
    let base = scratch.ptr.byte_add(scratch.byte_len - window_bytes);
    configure_l2_persisting_window(ctx, stream, base, window_bytes, 1.0)?;
    Ok(true)
}

use std::time::Instant;

use super::InferenceEngine;
use crate::error::{Result, TandemError};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
use crate::model::dflash::{DraftAsk, DraftBlock, DraftModel, DraftPass};

const CONTEXT: &str = "InferenceEngine::draft_blocks";

fn invalid(reason: String) -> TandemError {
    TandemError::invalid_input(CONTEXT, reason)
}

fn no_drafter() -> TandemError {
    invalid("no draft model is loaded".to_string())
}

impl InferenceEngine {
    pub(super) fn capture_draft_graphs(&mut self) -> Result<()> {
        let Some(draft) = self.drafter.as_ref() else {
            return Ok(());
        };
        let (kernels, target) = (&self.kernels, &self.model);
        let capture = |users: usize| {
            self.stream.capture(|stream| DraftPass { kernels, stream, target, draft }.draft_blocks(users as u32))
        };
        self.draft_graphs = (1..=draft.most_users()).map(capture).collect::<Result<_>>()?;
        Ok(())
    }

    pub fn draft_block_size(&self) -> Option<usize> {
        self.drafter.as_ref().map(DraftModel::block_size)
    }

    pub fn most_users_in_a_draft_pass(&self) -> usize {
        self.drafter.as_ref().map_or(0, DraftModel::most_users)
    }

    pub fn try_draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<Option<DraftBlock>> {
        self.try_draft_blocks(&[DraftAsk { seq, token, pos }]).pop().unwrap_or(Ok(None))
    }

    pub fn try_draft_blocks(&mut self, asks: &[DraftAsk]) -> Vec<Result<Option<DraftBlock>>> {
        let most_users = self.most_users_in_a_draft_pass().max(1);
        let mut answers: Vec<_> = asks.chunks(most_users).flat_map(|asks| self.try_one_pass(asks)).collect();
        if asks.len() > 1 {
            for (ask, answer) in asks.iter().zip(&mut answers).filter(|(_, answer)| matches!(answer, Ok(None))) {
                *answer = self.try_draft_block(ask.seq, ask.token, ask.pos);
            }
        }
        answers
    }

    fn try_one_pass(&mut self, asks: &[DraftAsk]) -> Vec<Result<Option<DraftBlock>>> {
        let held: Vec<Result<Option<usize>>> = asks.iter().map(|ask| self.make_room(ask)).collect();
        let ready: Vec<DraftAsk> =
            asks.iter().zip(&held).filter(|(_, held)| matches!(held, Ok(Some(_)))).map(|(ask, _)| *ask).collect();
        let mut blocks = self.draft_blocks(&ready).into_iter();
        asks.iter()
            .zip(held)
            .map(|(ask, held)| {
                let Some(held) = held? else { return Ok(None) };
                let block = blocks.next().unwrap_or_else(|| Err(no_drafter()));
                self.kv_mut().truncate_sequence(ask.seq, held * KV_BLOCK_SIZE)?;
                block.map(Some)
            })
            .collect()
    }

    fn make_room(&mut self, ask: &DraftAsk) -> Result<Option<usize>> {
        let Some(size) = self.draft_block_size().filter(|size| ask.pos + size <= self.config().max_context_length) else {
            return Ok(None);
        };
        self.check_token(ask.token)?;
        let kv = self.kv_mut();
        let held = kv.block_table(ask.seq).map_or(0, <[_]>::len);
        let needed = PagedKvManager::blocks_for_tokens(ask.pos + size);
        if (held..needed).all(|block| kv.append_token_slot(ask.seq, block * KV_BLOCK_SIZE + 1).is_ok()) {
            return Ok(Some(held));
        }
        kv.truncate_sequence(ask.seq, held * KV_BLOCK_SIZE)?;
        Ok(None)
    }

    fn check_token(&self, token: u32) -> Result<()> {
        match (token as usize) < self.model.config.vocab_size {
            true => Ok(()),
            false => Err(invalid(format!("token {token} is outside the vocabulary"))),
        }
    }

    pub fn draft_block(&mut self, seq: u64, token: u32, pos: usize) -> Result<DraftBlock> {
        let size = self.draft_block_size().ok_or_else(no_drafter)?;
        let slots = self.model.kv_manager.block_table(seq).map_or(0, <[_]>::len) * KV_BLOCK_SIZE;
        self.check_token(token)?;
        if pos + size > slots {
            return Err(invalid(format!("position {pos} needs {size} KV slots, sequence {seq} has {slots}")));
        }
        self.draft_blocks(&[DraftAsk { seq, token, pos }]).pop().unwrap_or_else(|| Err(no_drafter()))
    }

    fn draft_blocks(&mut self, asks: &[DraftAsk]) -> Vec<Result<DraftBlock>> {
        if asks.is_empty() {
            return Vec::new();
        }
        let started = Instant::now();
        if let Err(err) = self.launch_draft_pass(asks) {
            return vec![Err(err); asks.len()];
        }
        self.costs.saw_blocks(asks.len(), started.elapsed().as_secs_f32() * 1000.0);
        let Some(drafter) = self.drafter.as_ref() else {
            return asks.iter().map(|_| Err(no_drafter())).collect();
        };
        (0..asks.len()).map(|user| drafter.read_block(user)).collect()
    }

    fn launch_draft_pass(&mut self, asks: &[DraftAsk]) -> Result<()> {
        let seqs: Vec<u64> = asks.iter().map(|ask| ask.seq).collect();
        self.upload_tables(&seqs)?;
        let tokens = self.drafter.as_ref().map(|drafter| drafter.block_tokens(asks)).unwrap_or_default();
        let sent = self.send_table_rows(&tokens);
        let (Some(drafter), Some(graph)) = (self.drafter.as_mut(), self.draft_graphs.get(asks.len() - 1)) else {
            return Err(no_drafter());
        };
        drafter.write_requests(asks);
        // SAFETY: the graph refers to buffers and modules that `self` owns, and the stream is synced below.
        let ran = sent.and_then(|()| unsafe { graph.launch(&self.stream) });
        let synced = self.stream.synchronize();
        ran.and(synced)
    }
}

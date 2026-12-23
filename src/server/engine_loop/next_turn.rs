use std::collections::VecDeque;
use std::time::Instant;

use super::{FINISH_LENGTH, FINISH_STOP, ServeLoop, StepEngine};
use crate::error::{Result, TandemError};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
use crate::model::forward::{BatchRow, RowOutput};
use crate::prefix_store::SavedPrompts;
use crate::scheduler::hash_prefix_chain;
use crate::server::chat::{Delta, OutputParser, THINK_CLOSE, THINK_OPEN, ends_in_open_thinking};
use crate::server::http::{ChatMessage, CompletionRequest, EngineCommand};
use crate::server::prompt::next_prompt_start;
use crate::tokenizer::{TextStream, Tokenizer};

const READ_AHEAD_SEQUENCE: u64 = u64::MAX;
const MAX_WAITING_TURNS: usize = 8;
const LEAST_PASS_ROWS: usize = 48;
const PASS_ROWS: usize = 64;
const EARLY_PASS_ROWS: usize = 128;
const EARLY_TOKENS: usize = 1024;

pub(super) struct NextTurn {
    asked: CompletionRequest,
    history: Vec<u32>,
    written: std::ops::Range<usize>,
    unread: Option<VecDeque<Vec<u32>>>,
}

impl NextTurn {
    pub(super) fn after(
        asked: CompletionRequest,
        history: Vec<u32>,
        prompt_tokens: usize,
        finish_reason: &str,
        tokenizer: &Tokenizer,
    ) -> Option<Self> {
        let ends_on_stop = history.last().is_some_and(|&token| tokenizer.is_stop_token(token));
        let end = match finish_reason {
            FINISH_STOP if ends_on_stop => history.len() - 1,
            FINISH_LENGTH => history.len(),
            _ => return None,
        };
        Some(Self { asked, history, written: prompt_tokens..end, unread: None })
    }

    pub(super) fn is_continued_by(&self, request: &CompletionRequest) -> bool {
        request.messages.starts_with(&self.asked.messages)
    }

    fn answers(&self, tokenizer: &Tokenizer) -> Vec<String> {
        let mut stream = TextStream::new();
        let mut pieces = Vec::new();
        if ends_in_open_thinking(tokenizer, &self.history[..self.written.start]) {
            pieces.extend([(THINK_OPEN.to_string(), true), ("\n".to_string(), false)]);
        }
        let written = self.history[self.written.clone()].iter();
        pieces.extend(written.map(|&token| (stream.push(tokenizer, token), tokenizer.is_marker_token(token))));
        pieces.push((stream.finish(), false));
        if self.asked.chat.is_plain() {
            let text = pieces.into_iter().map(|(text, _)| text).collect();
            return plain_answers(text, &self.asked.messages);
        }
        let mut parser = OutputParser::new(self.asked.chat.tools.iter().map(|tool| tool.name.clone()).collect());
        let mut deltas = Vec::new();
        for (text, is_marker) in &pieces {
            deltas.extend(if *is_marker { parser.push_marker(text) } else { parser.push(text) });
        }
        deltas.extend(parser.finish());
        let content = deltas.into_iter().filter_map(|delta| match delta {
            Delta::Content(text) => Some(text),
            _ => None,
        });
        if parser.calls() > 0 { Vec::new() } else { vec![content.collect()] }
    }

    fn prompts(&self, tokenizer: &Tokenizer, add_bos: bool, max_context: usize) -> VecDeque<Vec<u32>> {
        let answers = self.answers(tokenizer).into_iter();
        let prompts = answers.filter_map(|answer| next_prompt_start(tokenizer, &self.asked, &answer, add_bos).ok());
        prompts.filter(|prompt| prompt.len() < max_context).collect()
    }
}

fn plain_answers(text: String, messages: &[ChatMessage]) -> Vec<String> {
    let thought = text.trim_start().strip_prefix(THINK_OPEN).and_then(|rest| rest.split_once(THINK_CLOSE));
    let Some((_, visible)) = thought else {
        return vec![text];
    };
    let visible = visible.trim_start_matches('\n').to_string();
    let earlier = messages.iter().rfind(|message| message.role == "assistant");
    match earlier.map(|message| message.content.contains(THINK_CLOSE)) {
        Some(true) => vec![text],
        Some(false) => vec![visible],
        None => vec![visible, text],
    }
}

fn shared_blocks(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count() / KV_BLOCK_SIZE
}

fn rows_of_pass(start: usize, unread: usize) -> usize {
    let limit = if start + EARLY_PASS_ROWS <= EARLY_TOKENS { EARLY_PASS_ROWS } else { PASS_ROWS };
    match unread {
        _ if unread < LEAST_PASS_ROWS => 0,
        _ if unread == limit + 2 * KV_BLOCK_SIZE => limit - KV_BLOCK_SIZE,
        _ => unread.min(limit),
    }
}

impl<E: StepEngine, K: SavedPrompts<EngineCommand>> ServeLoop<E, K> {
    pub(super) fn expect_next_turn(&mut self, turn: NextTurn) {
        if self.next_turns.len() == MAX_WAITING_TURNS {
            self.next_turns.pop_front();
        }
        self.next_turns.push_back(turn);
    }

    pub(super) fn read_ahead(&mut self) {
        if !self.is_idle() || self.keeper.as_ref().is_some_and(K::has_work) {
            return;
        }
        let Some(mut turn) = self.next_turns.pop_back() else {
            return;
        };
        let Some(unread) = &mut turn.unread else {
            let prompts = turn.prompts(self.engine.tokenizer(), self.config.add_bos, self.config.max_context);
            self.free_unmatched_reply(&turn.history, &prompts);
            self.next_turns.push_back(NextTurn { unread: Some(prompts), ..turn });
            return;
        };
        let Some(prompt) = unread.front() else {
            return;
        };
        let has_more = self.read_some(prompt).unwrap_or_else(|err| {
            eprintln!("[tandem] could not read an answer ahead of the next question: {err}");
            false
        });
        if !has_more {
            unread.pop_front();
        }
        self.next_turns.push_back(turn);
    }

    fn free_unmatched_reply(&mut self, history: &[u32], prompts: &VecDeque<Vec<u32>>) {
        let Some(shared) = prompts.iter().map(|prompt| shared_blocks(history, prompt)).max() else {
            return;
        };
        let cached = self.batcher.cached_prefix(history, self.engine.kv());
        for &block in cached.iter().skip(shared) {
            self.engine.kv_mut().free_cached_block(block);
        }
    }

    fn read_some(&mut self, prompt: &[u32]) -> Result<bool> {
        let live = self.batcher.cached_prefix(prompt, self.engine.kv()).len();
        let start = live * KV_BLOCK_SIZE;
        let unread = (prompt.len() / KV_BLOCK_SIZE - live).min(self.engine.kv().free_blocks()) * KV_BLOCK_SIZE;
        let end = start + rows_of_pass(start, unread);
        if end == start {
            return Ok(false);
        }
        let started = Instant::now();
        let read = self.run_pass(&prompt[..end], live);
        self.engine.kv_mut().release_sequence(READ_AHEAD_SEQUENCE);
        read?;
        self.counters.ahead_rows += (end - start) as u64;
        self.counters.ahead_us += started.elapsed().as_micros() as u64;
        Ok(self.batcher.cached_prefix(&prompt[..end], self.engine.kv()).len() > live)
    }

    fn run_pass(&mut self, prompt: &[u32], live: usize) -> Result<()> {
        claim_blocks(self.engine.kv_mut(), prompt, live)?;
        let row = |pos: usize| BatchRow { seq: READ_AHEAD_SEQUENCE, token: prompt[pos], pos, output: RowOutput::Nothing };
        let rows: Vec<BatchRow> = (live * KV_BLOCK_SIZE..prompt.len()).map(row).collect();
        self.engine.forward_rows(&rows)?;
        let kv = self.engine.kv_mut();
        let table = kv.block_table(READ_AHEAD_SEQUENCE).unwrap_or_default().to_vec();
        self.batcher.publish_prefix(prompt, &table, kv);
        Ok(())
    }
}

fn claim_blocks(kv: &mut PagedKvManager, prompt: &[u32], live: usize) -> Result<()> {
    kv.allocate_sequence(READ_AHEAD_SEQUENCE, 0)?;
    for &hash in &hash_prefix_chain(prompt)[..live] {
        if kv.attach_prefix_block(READ_AHEAD_SEQUENCE, hash)?.is_none() {
            return Err(TandemError::invalid_input("claim_blocks", "a cached block is gone"));
        }
    }
    for block in live + 1..=prompt.len() / KV_BLOCK_SIZE {
        kv.append_token_slot(READ_AHEAD_SEQUENCE, block * KV_BLOCK_SIZE)?;
    }
    Ok(())
}

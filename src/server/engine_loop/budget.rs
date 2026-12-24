use crate::error::Result;
use crate::sampler::Sampler;
use crate::server::chat::{THINK_CLOSE, THINK_OPEN};
use crate::tokenizer::Tokenizer;

const ANSWER_TOKENS: usize = 512;
const ANSWER_SHARE: usize = 4;
const CLOSING_WORDS: &str = "\n\nI have to stop thinking here and give my answer now.\n";

pub(super) struct ThinkingBudget {
    open: u32,
    close: u32,
    closing: Vec<u32>,
    written: usize,
    closes_at: usize,
    is_open: bool,
}

impl ThinkingBudget {
    pub fn new(tokenizer: &Tokenizer, is_open: bool, max_tokens: usize) -> Option<Self> {
        let (open, close) = (tokenizer.token_id(THINK_OPEN)?, tokenizer.token_id(THINK_CLOSE)?);
        let plain = |text: &str| tokenizer.encode_plain(text, false);
        let closing = [plain(CLOSING_WORDS), vec![close], plain("\n\n")].concat();
        let kept_for_answer = ANSWER_TOKENS.min(max_tokens / ANSWER_SHARE);
        let closes_at = max_tokens.checked_sub(kept_for_answer + closing.len())?;
        Some(Self { open, close, closing, written: 0, closes_at, is_open })
    }

    pub fn choose(
        &mut self,
        generated: usize,
        sampler: &mut Sampler,
        model: impl FnOnce(&mut Sampler) -> Result<u32>,
    ) -> Result<u32> {
        if let Some(token) = self.due(generated)
            && sampler.accept(token)?
        {
            self.written += 1;
            self.is_open = false;
            return Ok(token);
        }
        let token = model(sampler)?;
        self.is_open = token == self.open || (self.is_open && token != self.close);
        Ok(token)
    }

    fn due(&self, generated: usize) -> Option<u32> {
        let is_due = self.written > 0 || (self.is_open && generated >= self.closes_at);
        self.closing.get(self.written).copied().filter(|_| is_due)
    }
}

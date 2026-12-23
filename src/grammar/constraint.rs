use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::error::{Result, TandemError};
use crate::tokenizer::Tokenizer;

use super::automaton::{Automaton, DEAD, StateId};
use super::mask::Mask;
use super::node::{Grammar, MARKER};
use super::vocab::TokenVocab;

pub(super) const MAX_CACHED_GRAMMARS: usize = 8;
pub(super) const MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MOST_CREDIT: usize = 2_000_000;
const MOST_WORK_PER_STEP: usize = 500_000;
const CREDIT_PER_TOKEN: usize = 100_000;
const MAX_FORCED_BYTES: usize = 256;

type SharedAutomaton = Arc<Mutex<Automaton>>;

fn lock(automaton: &SharedAutomaton) -> MutexGuard<'_, Automaton> {
    automaton.lock().unwrap_or_else(PoisonError::into_inner)
}

pub struct Constraint {
    pub(super) automaton: SharedAutomaton,
    vocab: Arc<TokenVocab>,
    state: StateId,
    pub(super) credit: Cell<usize>,
    work: Cell<usize>,
    step_work: Arc<AtomicUsize>,
    is_over_budget: Cell<bool>,
}

impl Constraint {
    pub fn new(grammar: Arc<Grammar>, vocab: Arc<TokenVocab>, thinks_first: bool) -> Result<Self> {
        Self::on(Arc::new(Mutex::new(Automaton::new(grammar, vocab))), Arc::default(), thinks_first)
    }

    fn on(automaton: SharedAutomaton, step_work: Arc<AtomicUsize>, thinks_first: bool) -> Result<Self> {
        let vocab = Arc::clone(lock(&automaton).vocab());
        let start = Self {
            automaton,
            vocab,
            state: DEAD,
            credit: Cell::new(MOST_CREDIT),
            work: Cell::new(0),
            step_work,
            is_over_budget: Cell::new(false),
        };
        let state = start.charge(&mut lock(&start.automaton), |automaton| automaton.start(thinks_first))?;
        Ok(Self { state, ..start })
    }

    fn within_credit<T>(&self, work: impl FnOnce(&mut Automaton, StateId) -> T) -> Result<T> {
        let mut automaton = lock(&self.automaton);
        if !automaton.is_full() {
            return self.charge(&mut automaton, |automaton| work(automaton, self.state));
        }
        let (mut private, state) = automaton.fork(self.state);
        drop(automaton);
        self.charge(&mut private, |automaton| work(automaton, state))
    }

    fn charge<T>(&self, automaton: &mut Automaton, work: impl FnOnce(&mut Automaton) -> T) -> Result<T> {
        let credit = self.credit.get();
        automaton.allow(credit);
        let done = work(automaton);
        let spent = credit - automaton.allowance();
        self.work.set(self.work.get().saturating_add(spent));
        self.step_work.fetch_add(spent, Ordering::Relaxed);
        self.credit.set(automaton.allowance());
        self.is_over_budget.set(automaton.left().is_err());
        automaton.left().map_err(|reason| TandemError::invalid_input("output grammar", reason))?;
        Ok(done)
    }

    pub fn work(&self) -> usize {
        self.work.get()
    }

    pub fn is_over_budget(&self) -> bool {
        self.is_over_budget.get()
    }

    pub fn vocab(&self) -> &TokenVocab {
        &self.vocab
    }

    pub fn accept(&mut self, token: u32) -> Result<bool> {
        self.leave_full_automaton();
        let next = self.charge(&mut lock(&self.automaton), |automaton| automaton.accepts(self.state, token))?;
        let Some(next) = next else {
            return Ok(false);
        };
        self.state = next;
        self.credit.set((self.credit.get() + CREDIT_PER_TOKEN).min(MOST_CREDIT));
        Ok(true)
    }

    fn leave_full_automaton(&mut self) {
        let automaton = lock(&self.automaton);
        if !automaton.is_full() {
            return;
        }
        let (private, state) = automaton.fork(self.state);
        drop(automaton);
        self.automaton = Arc::new(Mutex::new(private));
        self.state = state;
    }

    pub fn would_accept(&self, token: u32) -> Result<bool> {
        self.within_credit(|automaton, state| automaton.accepts(state, token).is_some())
    }

    pub fn mask(&self) -> Result<Arc<Mask>> {
        self.within_credit(|automaton, state| automaton.mask(state))
    }

    pub fn is_finished(&self) -> bool {
        lock(&self.automaton).is_finished(self.state)
    }

    pub fn forced_tokens(&self, tokenizer: &Tokenizer, limit: usize) -> Vec<u32> {
        let mut tokens = Vec::new();
        let Ok((forced, is_finished)) = self.forced_bytes() else {
            return tokens;
        };
        for (at, part) in forced.split(|&byte| byte == MARKER).enumerate() {
            let Ok(mut text) = std::str::from_utf8(part) else {
                return tokens;
            };
            if at > 0 {
                let marker = self.vocab.markers().iter().find(|(name, _)| text.starts_with(name.as_str()));
                let Some((name, id)) = marker else {
                    return tokens;
                };
                tokens.push(*id);
                text = &text[name.len()..];
            }
            tokens.extend(tokenizer.encode_plain(text, false));
        }
        if is_finished {
            tokens.extend(tokenizer.eos_token_id());
        }
        tokens.truncate(limit);
        tokens
    }

    fn forced_bytes(&self) -> Result<(Vec<u8>, bool)> {
        self.within_credit(|automaton, mut state| {
            let mut forced = Vec::new();
            while let Some(byte) = automaton.only_next_byte(state).filter(|_| forced.len() < MAX_FORCED_BYTES) {
                let next = automaton.step(state, byte);
                if next == DEAD {
                    break;
                }
                forced.push(byte);
                state = next;
            }
            (forced, automaton.is_finished(state))
        })
    }
}

#[derive(Default)]
pub struct GrammarCache {
    vocab: Option<Arc<TokenVocab>>,
    pub(super) automata: Vec<(Arc<Grammar>, SharedAutomaton)>,
    step_work: Arc<AtomicUsize>,
}

impl GrammarCache {
    pub fn constrain(
        &mut self,
        grammar: &Arc<Grammar>,
        tokenizer: &Tokenizer,
        thinks_first: bool,
    ) -> Result<Constraint> {
        let vocab = Arc::clone(self.vocab.get_or_insert_with(|| Arc::new(TokenVocab::new(tokenizer))));
        let known = self.automata.iter().position(|(known, _)| known == grammar);
        let entry = match known.map(|at| self.automata.remove(at)) {
            Some(entry) if !lock(&entry.1).is_full() => entry,
            _ => (Arc::clone(grammar), Arc::new(Mutex::new(Automaton::new(Arc::clone(grammar), vocab)))),
        };
        let constraint = Constraint::on(Arc::clone(&entry.1), Arc::clone(&self.step_work), thinks_first)?;
        self.automata.push(entry);
        self.trim();
        Ok(constraint)
    }

    pub fn begin_step(&mut self) {
        self.step_work.store(0, Ordering::Relaxed);
        self.trim();
    }

    pub fn is_step_spent(&self) -> bool {
        self.step_work.load(Ordering::Relaxed) >= MOST_WORK_PER_STEP
    }

    fn trim(&mut self) {
        self.automata.retain(|(_, automaton)| !lock(automaton).is_full());
        let mut kept = self.automata.iter().map(|(_, automaton)| lock(automaton).weight()).collect::<Vec<_>>();
        while kept.len() > 1 && (kept.len() > MAX_CACHED_GRAMMARS || kept.iter().sum::<usize>() > MAX_CACHED_BYTES) {
            kept.remove(0);
            self.automata.remove(0);
        }
    }
}

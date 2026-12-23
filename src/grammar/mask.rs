use super::automaton::{Automaton, DEAD, StateId};
use super::node::MARKER;
use super::vocab::{MAX_PLAIN_CHARACTERS, NO_TOKEN, TokenSet, TokenVocab, Trie};

const WORD_BITS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Nothing,
    PlainUpTo(usize),
    AllText,
}

#[derive(Debug)]
pub struct Mask {
    base: Base,
    tokens: Vec<u32>,
}

impl Mask {
    pub fn compute(automaton: &mut Automaton, state: StateId) -> Self {
        let vocab = std::sync::Arc::clone(automaton.vocab());
        let mut tokens = Vec::new();
        let base = if automaton.is_free_text(state) {
            walk_from(automaton, state, &vocab.rest, MARKER, &mut tokens);
            Base::AllText
        } else if let Some((room, others)) = automaton.string_room(state) {
            let others = automaton.state_of(others);
            walk(automaton, others, &vocab.plain, &mut tokens);
            walk(automaton, state, &vocab.rest, &mut tokens);
            Base::PlainUpTo((room as usize).min(MAX_PLAIN_CHARACTERS))
        } else {
            walk(automaton, state, &vocab.plain, &mut tokens);
            walk(automaton, state, &vocab.rest, &mut tokens);
            Base::Nothing
        };
        if automaton.can_stop(state) {
            tokens.extend_from_slice(vocab.stops());
        }
        tokens.sort_unstable();
        tokens.dedup();
        Self { base, tokens }
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn is_sparse(&self) -> bool {
        self.base == Base::Nothing
    }

    fn base_set<'a>(&self, vocab: &'a TokenVocab) -> Option<&'a TokenSet> {
        match self.base {
            Base::Nothing => None,
            Base::PlainUpTo(count) => Some(&vocab.plain_up_to[count]),
            Base::AllText => Some(&vocab.all_text),
        }
    }

    pub fn allows(&self, vocab: &TokenVocab, token: u32) -> bool {
        self.tokens.binary_search(&token).is_ok() || self.base_set(vocab).is_some_and(|set| set.contains(token))
    }

    pub fn is_empty(&self, vocab: &TokenVocab) -> bool {
        self.tokens.is_empty() && self.base_set(vocab).is_none_or(|set| set.words().iter().all(|&word| word == 0))
    }

    pub fn copy_allowed(&self, vocab: &TokenVocab, logits: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.reserve(logits.len());
        let words = self.base_set(vocab).map_or(&[][..], TokenSet::words);
        let mut words = words.iter().copied().chain(std::iter::repeat(0));
        for block in logits.chunks(WORD_BITS) {
            match words.next().unwrap_or(0) {
                0 => out.resize(out.len() + block.len(), f32::NEG_INFINITY),
                u64::MAX => out.extend_from_slice(block),
                word => out.extend(block.iter().enumerate().map(|(bit, &logit)| {
                    if word >> bit & 1 == 1 { logit } else { f32::NEG_INFINITY }
                })),
            }
        }
        for &token in &self.tokens {
            if let Some(&logit) = logits.get(token as usize) {
                out[token as usize] = logit;
            }
        }
    }
}

fn walk(automaton: &mut Automaton, state: StateId, trie: &Trie, out: &mut Vec<u32>) {
    walk_range(automaton, state, trie, 0..trie.nodes.len(), out);
}

fn walk_from(automaton: &mut Automaton, state: StateId, trie: &Trie, first: u8, out: &mut Vec<u32>) {
    let mut at = 0;
    while let Some(node) = trie.nodes.get(at) {
        if node.byte == first {
            return walk_range(automaton, state, trie, at..node.end as usize, out);
        }
        at = node.end as usize;
    }
}

fn walk_range(
    automaton: &mut Automaton,
    state: StateId,
    trie: &Trie,
    range: std::ops::Range<usize>,
    out: &mut Vec<u32>,
) {
    if state == DEAD {
        return;
    }
    let before = out.len();
    let mut path = vec![state];
    let mut at = range.start;
    while at < range.end {
        let node = trie.nodes[at];
        path.truncate(usize::from(node.depth) + 1);
        let next = automaton.step(path[usize::from(node.depth)], node.byte);
        if next == DEAD {
            at = node.end as usize;
            continue;
        }
        path.push(next);
        if node.token != NO_TOKEN {
            out.push(node.token);
        }
        at += 1;
    }
    let twins: Vec<u32> = trie.twins.iter().filter(|(first, _)| out[before..].contains(first)).map(|&(_, twin)| twin).collect();
    out.extend(twins);
}

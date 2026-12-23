//! SentencePiece encoding, following llama.cpp's score-driven bigram merge.
//!
//! The text starts as one symbol per Unicode scalar value. Every adjacent pair whose
//! concatenation is in the vocabulary becomes a candidate merge, and the highest-scoring
//! candidate is merged first. Merging changes the neighbours, so new candidates are queued as
//! they appear. What is left is emitted, with byte fallback for symbols the vocabulary lacks.
//!
//! This is not the same as picking the segmentation with the best total score: the greedy order
//! is what the reference implementation does, and the two disagree on real vocabularies.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// One run of bytes in the working text, in a doubly linked list over `symbols`.
#[derive(Copy, Clone)]
struct Symbol {
    start: usize,
    /// Byte length. Zero marks a symbol that has been merged away.
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// A candidate merge of two adjacent symbols.
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    /// Combined byte length when queued, used to drop candidates a later merge invalidated.
    len: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    /// Highest score first; equal scores merge left to right.
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// Vocabulary lookups the encoder needs.
pub(crate) struct SpmVocab<'a> {
    pub token_to_id: &'a HashMap<String, u32>,
    pub scores: &'a [f32],
    pub byte_tokens: &'a [Option<u32>; 256],
    pub unk_token_id: Option<u32>,
}

impl SpmVocab<'_> {
    fn lookup(&self, piece: &str) -> Option<(u32, f32)> {
        let id = *self.token_to_id.get(piece)?;
        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
        Some((id, score))
    }
}

/// Encodes `text` and appends the token ids to `out`.
pub(crate) fn encode(text: &str, vocab: &SpmVocab<'_>, out: &mut Vec<u32>) {
    let mut symbols: Vec<Symbol> = Vec::new();
    for (offset, ch) in text.char_indices() {
        let index = symbols.len();
        symbols.push(Symbol {
            start: offset,
            len: ch.len_utf8(),
            prev: index.checked_sub(1),
            next: Some(index + 1),
        });
    }
    if symbols.is_empty() {
        return;
    }
    let last = symbols.len() - 1;
    symbols[last].next = None;

    let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
    for right in 1..symbols.len() {
        push_bigram(&mut queue, &symbols, text, vocab, right - 1, right);
    }

    while let Some(bigram) = queue.pop() {
        let (left, right) = (symbols[bigram.left], symbols[bigram.right]);
        // A merge elsewhere may have consumed or resized either side since this was queued.
        if left.len == 0 || right.len == 0 || left.len + right.len != bigram.len {
            continue;
        }

        symbols[bigram.left].len = left.len + right.len;
        symbols[bigram.left].next = right.next;
        symbols[bigram.right].len = 0;
        if let Some(after) = right.next {
            symbols[after].prev = Some(bigram.left);
        }

        if let Some(before) = symbols[bigram.left].prev {
            push_bigram(&mut queue, &symbols, text, vocab, before, bigram.left);
        }
        if let Some(after) = symbols[bigram.left].next {
            push_bigram(&mut queue, &symbols, text, vocab, bigram.left, after);
        }
    }

    let mut cursor = Some(0usize);
    while let Some(index) = cursor {
        let symbol = symbols[index];
        if symbol.len > 0 {
            emit(&text[symbol.start..symbol.start + symbol.len], vocab, out);
        }
        cursor = symbol.next;
    }
}

fn push_bigram(
    queue: &mut BinaryHeap<Bigram>,
    symbols: &[Symbol],
    text: &str,
    vocab: &SpmVocab<'_>,
    left: usize,
    right: usize,
) {
    let (l, r) = (symbols[left], symbols[right]);
    if l.len == 0 || r.len == 0 {
        return;
    }
    let len = l.len + r.len;
    let Some((_, score)) = vocab.lookup(&text[l.start..l.start + len]) else {
        return;
    };
    queue.push(Bigram {
        left,
        right,
        score,
        len,
    });
}

/// Emits one final symbol, falling back to `<0xXX>` byte tokens when it is not in the vocabulary.
fn emit(piece: &str, vocab: &SpmVocab<'_>, out: &mut Vec<u32>) {
    if let Some((id, _)) = vocab.lookup(piece) {
        out.push(id);
        return;
    }
    for &byte in piece.as_bytes() {
        if let Some(id) = vocab.byte_tokens[byte as usize] {
            out.push(id);
        } else if let Some(unk) = vocab.unk_token_id {
            out.push(unk);
        }
    }
}

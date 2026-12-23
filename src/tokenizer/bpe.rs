use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

const NONE: u32 = u32::MAX;
const LONGEST_CACHED_PIECE: usize = 64;

#[derive(Default)]
struct PairHasher(u64);

impl Hasher for PairHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u32(u32::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.0 = (self.0.rotate_left(26) ^ u64::from(value)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

#[derive(Debug, Clone, Copy)]
struct Merge {
    rank: u32,
    symbol: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct BpeMerges {
    pairs: HashMap<(u32, u32), Merge, BuildHasherDefault<PairHasher>>,
    byte_symbols: [u32; 256],
    vocab_size: u32,
    unlisted: Vec<String>,
}

#[derive(Default)]
struct Work {
    symbols: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: BinaryHeap<Reverse<Candidate>>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: u32,
    right: u32,
    symbols: (u32, u32),
    merged: u32,
}

impl BpeMerges {
    pub fn new(
        merges: &[String],
        token_to_id: &HashMap<String, u32>,
        vocab_size: u32,
        byte_to_unicode: &[char; 256],
    ) -> Self {
        let mut unlisted = Vec::new();
        let mut unlisted_ids = HashMap::new();
        let mut symbol_of = |text: &str| {
            token_to_id.get(text).copied().unwrap_or_else(|| {
                *unlisted_ids.entry(text.to_string()).or_insert_with(|| {
                    unlisted.push(text.to_string());
                    vocab_size + unlisted.len() as u32 - 1
                })
            })
        };
        let byte_symbols = byte_to_unicode.map(|ch| symbol_of(ch.encode_utf8(&mut [0; 4])));
        let mut pairs = HashMap::with_capacity_and_hasher(merges.len(), BuildHasherDefault::default());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((left, right)) = line.split_once(' ') {
                let key = (symbol_of(left), symbol_of(right));
                let merge = Merge { rank: rank as u32, symbol: symbol_of(&format!("{left}{right}")) };
                pairs.entry(key).or_insert(merge);
            }
        }
        Self { pairs, byte_symbols, vocab_size, unlisted }
    }

    pub fn encode<'a>(
        &self,
        pieces: impl IntoIterator<Item = &'a str>,
        emit_unlisted: impl Fn(&str, &mut Vec<u32>),
        out: &mut Vec<u32>,
    ) {
        let mut work = Work::default();
        let mut seen: HashMap<&str, (usize, usize)> = HashMap::new();
        for piece in pieces {
            if let Some(&(start, end)) = seen.get(piece) {
                out.extend_from_within(start..end);
                continue;
            }
            let start = out.len();
            self.merge_piece(piece.as_bytes(), &mut work);
            let mut at = 0;
            while at != NONE {
                let symbol = work.symbols[at as usize];
                match symbol.checked_sub(self.vocab_size) {
                    None => out.push(symbol),
                    Some(index) => emit_unlisted(&self.unlisted[index as usize], out),
                }
                at = work.next[at as usize];
            }
            if piece.len() <= LONGEST_CACHED_PIECE {
                seen.insert(piece, (start, out.len()));
            }
        }
    }

    fn merge_piece(&self, piece: &[u8], work: &mut Work) {
        let count = piece.len() as u32;
        work.heap.clear();
        work.symbols.clear();
        work.symbols.extend(piece.iter().map(|&byte| self.byte_symbols[usize::from(byte)]));
        work.prev.clear();
        work.prev.extend((0..count).map(|i| i.wrapping_sub(1)));
        work.next.clear();
        work.next.extend((1..=count).map(|i| if i < count { i } else { NONE }));
        for left in 1..count {
            self.offer(work, left - 1, left);
        }
        while let Some(Reverse(best)) = work.heap.pop() {
            let (left, right) = (best.left as usize, best.right as usize);
            let current = (work.symbols[left], work.symbols[right]);
            if work.next[left] != best.right || current != best.symbols {
                continue;
            }
            let after = work.next[right];
            work.symbols[left] = best.merged;
            work.symbols[right] = NONE;
            work.next[left] = after;
            if after != NONE {
                work.prev[after as usize] = best.left;
                self.offer(work, best.left, after);
            }
            if work.prev[left] != NONE {
                self.offer(work, work.prev[left], best.left);
            }
        }
    }

    fn offer(&self, work: &mut Work, left: u32, right: u32) {
        let symbols = (work.symbols[left as usize], work.symbols[right as usize]);
        if let Some(&Merge { rank, symbol }) = self.pairs.get(&symbols) {
            work.heap.push(Reverse(Candidate { rank, left, right, symbols, merged: symbol }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_pair_at_a_time(piece: &str, merges: &[String]) -> Vec<String> {
        let mut parts: Vec<String> = piece.chars().map(String::from).collect();
        loop {
            let rank_at = |i: usize| merges.iter().position(|m| *m == format!("{} {}", parts[i], parts[i + 1]));
            let best = (0..parts.len().saturating_sub(1)).filter_map(|i| rank_at(i).map(|rank| (rank, i))).min();
            let Some((_, at)) = best else {
                return parts;
            };
            let right = parts.remove(at + 1);
            parts[at].push_str(&right);
        }
    }

    #[test]
    fn merges_like_the_definition_even_when_a_merged_piece_is_not_in_the_vocabulary() {
        let merges = ["a b", "b a", "ab a", "a a", "ba b", "c ab", "aa aa", "ab ab", "cab c", "b b"].map(String::from);
        let identity: [char; 256] = std::array::from_fn(|byte| char::from_u32(byte as u32).unwrap());
        let mut vocabulary = HashMap::new();
        for text in ["a", "b", "c", "ab", "ba", "aba", "aa", "cab", "aaaa", "abab"] {
            let id = vocabulary.len() as u32;
            vocabulary.insert(text.to_string(), id);
        }
        let table = BpeMerges::new(&merges, &vocabulary, vocabulary.len() as u32, &identity);
        let characters = |text: &str, out: &mut Vec<u32>| {
            out.extend(text.chars().map(|ch| vocabulary[ch.to_string().as_str()]));
        };

        let mut state = 12_345u32;
        let pieces: Vec<String> = (0..600)
            .map(|round| {
                (0..1 + round % 23)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        ['a', 'b', 'c', 'a'][(state >> 24) as usize % 4]
                    })
                    .collect()
            })
            .collect();
        let mut got = Vec::new();
        table.encode(pieces.iter().map(String::as_str), characters, &mut got);

        let mut expected = Vec::new();
        for part in pieces.iter().flat_map(|piece| one_pair_at_a_time(piece, &merges)) {
            match vocabulary.get(&part) {
                Some(&id) => expected.push(id),
                None => characters(&part, &mut expected),
            }
        }
        assert_eq!(got, expected);
    }
}

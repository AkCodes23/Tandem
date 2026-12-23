use crate::tokenizer::Tokenizer;

use super::node::MARKER;

pub const MAX_PLAIN_CHARACTERS: usize = 16;
pub const NO_TOKEN: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct TrieNode {
    pub token: u32,
    pub end: u32,
    pub depth: u16,
    pub byte: u8,
}

#[derive(Debug, Default)]
pub struct Trie {
    pub nodes: Vec<TrieNode>,
    pub twins: Vec<(u32, u32)>,
}

impl Trie {
    fn build(mut entries: Vec<(&[u8], u32)>) -> Self {
        entries.sort_unstable();
        let mut trie = Self::default();
        let mut path: Vec<usize> = Vec::new();
        let mut previous: &[u8] = &[];
        let mut previous_id = NO_TOKEN;
        for (bytes, id) in entries {
            if bytes == previous {
                trie.twins.push((previous_id, id));
                continue;
            }
            let shared = bytes.iter().zip(previous).take_while(|(a, b)| a == b).count();
            trie.close(&mut path, shared);
            for (depth, &byte) in bytes.iter().enumerate().skip(shared) {
                path.push(trie.nodes.len());
                trie.nodes.push(TrieNode { token: NO_TOKEN, end: 0, depth: depth as u16, byte });
            }
            if let Some(last) = trie.nodes.last_mut() {
                last.token = id;
            }
            (previous, previous_id) = (bytes, id);
        }
        trie.close(&mut path, 0);
        trie
    }

    fn close(&mut self, path: &mut Vec<usize>, keep: usize) {
        let end = self.nodes.len() as u32;
        for at in path.drain(keep..) {
            self.nodes[at].end = end;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenSet(Vec<u64>);

impl TokenSet {
    fn empty(vocab_size: usize) -> Self {
        Self(vec![0; vocab_size.div_ceil(64)])
    }

    fn insert(&mut self, token: u32) {
        self.0[token as usize / 64] |= 1 << (token % 64);
    }

    pub fn contains(&self, token: u32) -> bool {
        self.0.get(token as usize / 64).is_some_and(|word| word >> (token % 64) & 1 == 1)
    }

    pub fn words(&self) -> &[u64] {
        &self.0
    }
}

pub struct TokenVocab {
    bytes: Vec<u8>,
    spans: Vec<(u32, u32)>,
    stops: Vec<u32>,
    markers: Vec<(String, u32)>,
    pub plain: Trie,
    pub rest: Trie,
    pub plain_up_to: Vec<TokenSet>,
    pub all_text: TokenSet,
}

impl TokenVocab {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        Self::from_token_bytes(TokenBytes::read(tokenizer))
    }

    pub fn from_token_bytes(TokenBytes { bytes, spans, stops }: TokenBytes) -> Self {
        let size = spans.len();
        let mut markers = Vec::new();
        let mut all_text = TokenSet::empty(size);
        let mut plain_up_to = vec![TokenSet::empty(size); MAX_PLAIN_CHARACTERS + 1];
        let (mut plain, mut rest) = (Vec::with_capacity(size), Vec::new());
        for (id, &(start, end)) in spans.iter().enumerate() {
            let (id, token) = (id as u32, &bytes[start as usize..end as usize]);
            if token.is_empty() {
                continue;
            }
            match token.strip_prefix(&[MARKER]) {
                Some(name) => markers.push((String::from_utf8_lossy(name).into_owned(), id)),
                None => all_text.insert(id),
            }
            match plain_characters(token) {
                Some(count) if count <= MAX_PLAIN_CHARACTERS => {
                    plain_up_to[count..].iter_mut().for_each(|set| set.insert(id));
                    plain.push((token, id));
                }
                _ => rest.push((token, id)),
            }
        }
        let (plain, rest) = (Trie::build(plain), Trie::build(rest));
        Self { bytes, spans, stops, markers, plain, rest, plain_up_to, all_text }
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn token_bytes(&self, token: u32) -> Option<&[u8]> {
        let &(start, end) = self.spans.get(token as usize)?;
        (start < end).then(|| &self.bytes[start as usize..end as usize])
    }

    pub fn markers(&self) -> &[(String, u32)] {
        &self.markers
    }

    pub fn stops(&self) -> &[u32] {
        &self.stops
    }

    pub fn is_stop(&self, token: u32) -> bool {
        self.stops.contains(&token)
    }
}

fn plain_characters(token: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(token).ok()?;
    let is_plain = token.iter().all(|&byte| byte >= 0x20 && byte != b'"' && byte != b'\\');
    is_plain.then(|| text.chars().count())
}

pub struct TokenBytes {
    bytes: Vec<u8>,
    spans: Vec<(u32, u32)>,
    stops: Vec<u32>,
}

impl TokenBytes {
    pub fn read(tokenizer: &Tokenizer) -> Self {
        let size = tokenizer.vocab_size();
        let mut read = Self { bytes: Vec::with_capacity(size * 8), spans: Vec::with_capacity(size), stops: Vec::new() };
        for id in 0..size as u32 {
            let start = read.bytes.len() as u32;
            if tokenizer.is_stop_token(id) {
                read.stops.push(id);
            } else if tokenizer.is_marker_token(id) {
                read.bytes.push(MARKER);
                read.bytes.extend(tokenizer.token_str(id).unwrap_or_default().bytes());
            } else {
                tokenizer.append_text_bytes(id, &mut read.bytes);
                if read.bytes[start as usize..].contains(&MARKER) {
                    read.bytes.truncate(start as usize);
                }
            }
            read.spans.push((start, read.bytes.len() as u32));
        }
        read
    }
}

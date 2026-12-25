use crate::error::{Result, TandemError};
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::prefix_store::checksum::Checksum;

const MAGIC: [u8; 8] = *b"TNDMKV\r\n";
const FORMAT_VERSION: u32 = 5;
#[cfg(test)]
const VERSION_AT: usize = 8;
const CONTEXT: &str = "prefix_store::format";

pub const MAX_SEGMENT_BLOCKS: usize = 64;
const MAX_END_BLOCK: usize = 1 << 16;
const KEY_WORDS: usize = 12;
const CHECKSUM_AT: usize = 8 + 4 + 4 + KEY_WORDS * 8 + 8 + 8;
pub const PREAMBLE_BYTES: usize = CHECKSUM_AT + 8;
const HEAD_ALIGN: usize = 4096;

pub type BlockTokens = [u32; KV_BLOCK_SIZE];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StoreKey {
    pub model_bytes: u64,
    pub model_modified: u64,
    pub model_content: u64,
    pub program: u64,
    pub kv_dtype: u64,
    pub layers: u64,
    pub gpu_layers: u64,
    pub kv_values_per_token: u64,
    pub block_bytes: u64,
    pub drafter_bytes: u64,
    pub drafter_modified: u64,
    pub drafter_content: u64,
}

impl StoreKey {
    fn words(&self) -> [u64; KEY_WORDS] {
        [
            self.model_bytes,
            self.model_modified,
            self.model_content,
            self.program,
            self.kv_dtype,
            self.layers,
            self.gpu_layers,
            self.kv_values_per_token,
            self.block_bytes,
            self.drafter_bytes,
            self.drafter_modified,
            self.drafter_content,
        ]
    }

    fn from_words(words: [u64; KEY_WORDS]) -> Self {
        let [
            model_bytes,
            model_modified,
            model_content,
            program,
            kv_dtype,
            layers,
            gpu_layers,
            kv_values_per_token,
            block_bytes,
            drafter_bytes,
            drafter_modified,
            drafter_content,
        ] = words;
        Self {
            model_bytes,
            model_modified,
            model_content,
            program,
            kv_dtype,
            layers,
            gpu_layers,
            kv_values_per_token,
            block_bytes,
            drafter_bytes,
            drafter_modified,
            drafter_content,
        }
    }

    pub fn of_any_setting(&self) -> Self {
        Self {
            kv_dtype: 0,
            gpu_layers: 0,
            block_bytes: 0,
            drafter_bytes: 0,
            drafter_modified: 0,
            drafter_content: 0,
            ..*self
        }
    }

    pub fn digest(&self) -> u64 {
        let bytes: Vec<u8> = self.words().iter().flat_map(|word| word.to_le_bytes()).collect();
        Checksum::of(&bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentHeader {
    pub key: StoreKey,
    pub first_block: usize,
    pub tokens: Vec<BlockTokens>,
    pub payload_checksum: u64,
}

impl SegmentHeader {
    pub fn blocks(&self) -> usize {
        self.tokens.len() - self.first_block
    }

    pub fn payload_bytes(&self) -> Option<usize> {
        usize::try_from(self.key.block_bytes).ok()?.checked_mul(self.blocks())
    }

    pub fn head_bytes(&self) -> usize {
        head_bytes(self.tokens.len())
    }

    pub fn file_bytes(&self) -> u64 {
        file_bytes(&self.key, self.tokens.len(), self.blocks())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.blocks() == 0 || self.blocks() > MAX_SEGMENT_BLOCKS {
            return Err(damaged(format!("{} blocks in one segment", self.blocks())));
        }
        let mut out = Vec::with_capacity(self.head_bytes());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.blocks() as u32).to_le_bytes());
        for word in self.key.words().into_iter().chain([self.first_block as u64, self.payload_checksum, 0]) {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for token in self.tokens.iter().flatten() {
            out.extend_from_slice(&token.to_le_bytes());
        }
        out.resize(self.head_bytes(), 0);
        let checksum = Checksum::of(&out);
        out[CHECKSUM_AT..PREAMBLE_BYTES].copy_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8], file_bytes: u64) -> Result<Self> {
        let preamble = Preamble::parse(bytes, file_bytes)?;
        let Preamble { key, first_block, blocks, payload_checksum, head_checksum } = preamble;
        let end = first_block + blocks;
        if bytes.len() != head_bytes(end) {
            return Err(damaged(format!("{} header bytes, expected {}", bytes.len(), head_bytes(end))));
        }
        let mut unsigned = bytes.to_vec();
        unsigned[CHECKSUM_AT..PREAMBLE_BYTES].fill(0);
        if Checksum::of(&unsigned) != head_checksum {
            return Err(damaged("header checksum mismatch"));
        }
        let mut fields = Fields { bytes, at: PREAMBLE_BYTES };
        let tokens = (0..end).map(|_| std::array::from_fn(|_| u32::from_le_bytes(fields.take()))).collect();
        Ok(Self { key, first_block, tokens, payload_checksum })
    }
}

pub struct Preamble {
    key: StoreKey,
    first_block: usize,
    blocks: usize,
    payload_checksum: u64,
    head_checksum: u64,
}

impl Preamble {
    pub fn parse(bytes: &[u8], file_bytes: u64) -> Result<Self> {
        if bytes.len() < PREAMBLE_BYTES {
            return Err(damaged(format!("a header of {} bytes", bytes.len())));
        }
        let mut fields = Fields { bytes, at: 0 };
        if fields.take::<8>() != MAGIC {
            return Err(damaged("wrong magic"));
        }
        let version = u32::from_le_bytes(fields.take());
        if version != FORMAT_VERSION {
            return Err(damaged(format!("format version {version}")));
        }
        let blocks = u32::from_le_bytes(fields.take()) as usize;
        if blocks == 0 || blocks > MAX_SEGMENT_BLOCKS {
            return Err(damaged(format!("{blocks} blocks in one segment")));
        }
        let key = StoreKey::from_words(std::array::from_fn(|_| fields.word()));
        let first_block = usize::try_from(fields.word()).map_err(|_| damaged("block index overflow"))?;
        let end_block = first_block.saturating_add(blocks);
        if end_block > MAX_END_BLOCK {
            return Err(damaged(format!("a prompt of {end_block} blocks")));
        }
        let expected = self::file_bytes(&key, end_block, blocks);
        if expected != file_bytes {
            return Err(damaged(format!("file holds {file_bytes} bytes, its header describes {expected}")));
        }
        Ok(Self { key, first_block, blocks, payload_checksum: fields.word(), head_checksum: fields.word() })
    }

    pub fn head_bytes(&self) -> usize {
        head_bytes(self.first_block + self.blocks)
    }
}

pub fn head_bytes(end_block: usize) -> usize {
    let tokens = end_block.saturating_mul(size_of::<BlockTokens>());
    PREAMBLE_BYTES.saturating_add(tokens).checked_next_multiple_of(HEAD_ALIGN).unwrap_or(usize::MAX)
}

fn file_bytes(key: &StoreKey, end_block: usize, blocks: usize) -> u64 {
    key.block_bytes.saturating_mul(blocks as u64).saturating_add(head_bytes(end_block) as u64)
}

struct Fields<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Fields<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let start = self.at;
        self.at += N;
        std::array::from_fn(|i| self.bytes[start + i])
    }

    fn word(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
}

fn damaged(reason: impl Into<String>) -> TandemError {
    TandemError::invalid_input(CONTEXT, reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(first_block: usize, blocks: usize) -> SegmentHeader {
        SegmentHeader {
            key: StoreKey { model_bytes: 11, layers: 3, block_bytes: 4096, ..StoreKey::default() },
            first_block,
            tokens: (0..first_block + blocks).map(|b| std::array::from_fn(|t| (b * 16 + t) as u32)).collect(),
            payload_checksum: 77,
        }
    }

    #[test]
    fn headers_survive_a_round_trip_at_every_size() {
        for (first_block, blocks) in [(0, 1), (28, 7), (0, MAX_SEGMENT_BLOCKS), (2048, MAX_SEGMENT_BLOCKS)] {
            let header = header(first_block, blocks);
            let bytes = header.encode().expect("encode");
            assert_eq!(Preamble::parse(&bytes, header.file_bytes()).unwrap().head_bytes(), bytes.len());
            assert_eq!(SegmentHeader::decode(&bytes, header.file_bytes()).unwrap(), header);
        }
        assert!(header(28, 0).encode().is_err());
        assert!(header(0, MAX_SEGMENT_BLOCKS + 1).encode().is_err());
    }

    #[test]
    fn any_damaged_header_byte_is_refused() {
        let header = header(28, 5);
        let clean = header.encode().expect("encode");
        for at in 0..clean.len() {
            let mut bytes = clean.clone();
            bytes[at] ^= 0x10;
            assert!(SegmentHeader::decode(&bytes, header.file_bytes()).is_err(), "byte {at}");
        }
    }

    #[test]
    fn a_length_that_disagrees_with_the_header_is_refused() {
        let mut header = header(28, 5);
        let (bytes, right) = (header.encode().expect("encode"), header.file_bytes());
        for wrong in [0, bytes.len() as u64, right - 1, right + 1, u64::MAX] {
            assert!(SegmentHeader::decode(&bytes, wrong).is_err(), "{wrong}");
        }
        assert!(SegmentHeader::decode(&bytes[..PREAMBLE_BYTES], right).is_err());
        assert!(SegmentHeader::decode(&bytes[..PREAMBLE_BYTES - 1], right).is_err());
        header.key.block_bytes = u64::MAX / 2;
        assert!(SegmentHeader::decode(&header.encode().expect("encode"), right).is_err());
    }

    #[test]
    fn a_header_that_claims_endless_tokens_is_refused_before_they_are_read() {
        let mut bytes = header(28, 5).encode().expect("encode");
        let right = header(28, 5).file_bytes();
        let first_block_at = CHECKSUM_AT - 16;
        for claimed in [29, u64::MAX, u64::MAX / 64] {
            bytes[first_block_at..first_block_at + 8].copy_from_slice(&claimed.to_le_bytes());
            assert!(Preamble::parse(&bytes, right).is_err() || claimed == 29, "{claimed}");
            assert!(SegmentHeader::decode(&bytes, right).is_err(), "{claimed}");
        }
    }

    #[test]
    fn a_matching_length_never_excuses_an_endless_prompt() {
        let endless = SegmentHeader {
            key: StoreKey { block_bytes: 0, ..StoreKey::default() },
            ..header(28, 5)
        };
        let mut bytes = endless.encode().expect("encode");
        let first_block_at = CHECKSUM_AT - 16;
        for claimed in [MAX_END_BLOCK, 1 << 32, 1 << 40] {
            bytes[first_block_at..first_block_at + 8].copy_from_slice(&(claimed as u64).to_le_bytes());
            let matching = file_bytes(&endless.key, claimed + 5, 5);
            assert!(Preamble::parse(&bytes, matching).is_err(), "{claimed}");
        }
    }

    #[test]
    fn a_prompt_written_in_an_older_format_is_refused() {
        let header = header(28, 5);
        let right = header.file_bytes();
        for version in 1..FORMAT_VERSION {
            let mut bytes = header.encode().expect("encode");
            bytes[VERSION_AT..VERSION_AT + 4].copy_from_slice(&version.to_le_bytes());
            let mut unsigned = bytes.clone();
            unsigned[CHECKSUM_AT..PREAMBLE_BYTES].fill(0);
            let checksum = Checksum::of(&unsigned);
            bytes[CHECKSUM_AT..PREAMBLE_BYTES].copy_from_slice(&checksum.to_le_bytes());

            assert!(Preamble::parse(&bytes, right).is_err(), "version {version}");
            assert!(SegmentHeader::decode(&bytes, right).is_err(), "version {version}");
        }
    }

    #[test]
    fn the_key_digest_depends_on_every_field() {
        let base = StoreKey::default();
        let digests: std::collections::HashSet<u64> = (0..KEY_WORDS)
            .map(|field| {
                let mut words = base.words();
                words[field] = 1;
                StoreKey::from_words(words).digest()
            })
            .chain([base.digest()])
            .collect();
        assert_eq!(digests.len(), KEY_WORDS + 1);
    }
}

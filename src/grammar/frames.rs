use super::node::{MARKER, MAX_EDGES, MAX_TEXT_BYTES, Node, UNBOUNDED};

pub const NO_LIMIT: i64 = i64::MAX;
const MAX_WHOLE_DIGITS: u64 = 40;
const MAX_FRACTION_DIGITS: u64 = 40;
const MAX_EXPONENT_DIGITS: u64 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub next: Option<u64>,
    pub done: bool,
}

impl Step {
    const DEAD: Self = Self { next: None, done: false };
    const DONE: Self = Self { next: None, done: true };

    fn go(state: u64) -> Self {
        Self { next: Some(state), done: false }
    }

    fn may_end(state: Option<u64>) -> Self {
        Self { next: state, done: true }
    }
}

pub fn leaf_step(node: &Node, state: u64, byte: u8) -> Step {
    match node {
        Node::Bytes(bytes) => match bytes.get(state as usize) {
            Some(&expected) if expected == byte && state as usize + 1 == bytes.len() => Step::DONE,
            Some(&expected) if expected == byte => Step::go(state + 1),
            _ => Step::DEAD,
        },
        Node::Literals(texts) => literal_step(texts, state, byte),
        Node::Text if byte != MARKER => Step::may_end(Some(0)),
        Node::Str { min, max } => string_step(state, byte, *min, *max),
        Node::Key { avoid } => key_step(avoid, state, byte),
        Node::Integer { min, max } => integer_step(state, byte, *min, *max),
        Node::Number => number_step(state, byte),
        _ => Step::DEAD,
    }
}

pub fn only_byte(node: &Node, state: u64) -> Option<u8> {
    match node {
        Node::Bytes(bytes) => bytes.get(state as usize).copied(),
        Node::Literals(texts) => {
            let (low, high, offset) = literal_range(texts, state);
            let next = |at: usize| texts[at].as_bytes()[offset];
            (next(low) == next(high - 1)).then(|| next(low))
        }
        Node::Str { .. } | Node::Key { .. } if state == OPEN => Some(b'"'),
        Node::Key { .. } if state & PHASE_MASK == KEY_COLON => Some(b':'),
        Node::Key { .. } if state & PHASE_MASK == KEY_SPACE => Some(b' '),
        _ => None,
    }
}

pub fn characters_left(node: &Node, state: u64) -> Option<u32> {
    match node {
        Node::Str { max: UNBOUNDED, .. } if state & PHASE_MASK == BODY => Some(UNBOUNDED),
        Node::Str { max, .. } if state & PHASE_MASK == BODY => Some(max.saturating_sub((state >> 8) as u32)),
        _ => None,
    }
}

const PHASE_MASK: u64 = 0xFF;
const OPEN: u64 = 0;
const BODY: u64 = 1;
const ESCAPE: u64 = 2;
const HEX_1: u64 = 3;
const HEX_2: u64 = 4;
const HEX_2_BELOW_SURROGATES: u64 = 5;
const HEX_3: u64 = 6;
const HEX_4: u64 = 7;
const LAST_1: u64 = 8;
const LAST_2: u64 = 9;
const LAST_3: u64 = 10;
const AFTER_E0: u64 = 11;
const AFTER_ED: u64 = 12;
const AFTER_F0: u64 = 13;
const AFTER_F4: u64 = 14;
const KEY_COLON: u64 = 15;
const KEY_SPACE: u64 = 16;

enum InString {
    Dead,
    Quote,
    Character,
    Phase(u64),
}

fn inside_string(phase: u64, byte: u8) -> InString {
    use InString::{Character, Dead, Phase, Quote};
    match (phase, byte) {
        (BODY, b'"') => Quote,
        (BODY, b'\\') => Phase(ESCAPE),
        (BODY, 0x20..=0x7F) => Character,
        (BODY, 0xC2..=0xDF) => Phase(LAST_1),
        (BODY, 0xE0) => Phase(AFTER_E0),
        (BODY, 0xED) => Phase(AFTER_ED),
        (BODY, 0xE1..=0xEF) => Phase(LAST_2),
        (BODY, 0xF0) => Phase(AFTER_F0),
        (BODY, 0xF1..=0xF3) => Phase(LAST_3),
        (BODY, 0xF4) => Phase(AFTER_F4),
        (ESCAPE, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Character,
        (ESCAPE, b'u') => Phase(HEX_1),
        (HEX_1, b'd' | b'D') => Phase(HEX_2_BELOW_SURROGATES),
        (HEX_2_BELOW_SURROGATES, b'0'..=b'7') => Phase(HEX_3),
        (HEX_1, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F') => Phase(HEX_2),
        (HEX_2, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F') => Phase(HEX_3),
        (HEX_3, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F') => Phase(HEX_4),
        (HEX_4, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F') => Character,
        (LAST_1, 0x80..=0xBF) => Character,
        (LAST_2, 0x80..=0xBF) | (AFTER_E0, 0xA0..=0xBF) | (AFTER_ED, 0x80..=0x9F) => Phase(LAST_1),
        (LAST_3, 0x80..=0xBF) | (AFTER_F0, 0x90..=0xBF) | (AFTER_F4, 0x80..=0x8F) => Phase(LAST_2),
        _ => Dead,
    }
}

fn string_step(state: u64, byte: u8, min: u32, max: u32) -> Step {
    let (phase, count) = (state & PHASE_MASK, (state >> 8) as u32);
    if phase == OPEN {
        return if byte == b'"' { Step::go(BODY) } else { Step::DEAD };
    }
    if phase == BODY && count >= max && byte != b'"' {
        return Step::DEAD;
    }
    match inside_string(phase, byte) {
        InString::Dead => Step::DEAD,
        InString::Quote if count >= min => Step::DONE,
        InString::Quote => Step::DEAD,
        InString::Phase(phase) => Step::go(state & !PHASE_MASK | phase),
        InString::Character => {
            let count = if max == UNBOUNDED { (count + 1).min(min) } else { count + 1 };
            Step::go(u64::from(count) << 8 | BODY)
        }
    }
}

const KEY_FREE: u64 = 0xFF_FFFF;
const KEY_OFFSET_SHIFT: u32 = 8;
const KEY_NAME_SHIFT: u32 = 32;

fn key_state(name: u64, offset: u64, phase: u64) -> u64 {
    name << KEY_NAME_SHIFT | offset << KEY_OFFSET_SHIFT | phase
}

fn key_step(avoid: &[String], state: u64, byte: u8) -> Step {
    let phase = state & PHASE_MASK;
    let name = state >> KEY_NAME_SHIFT;
    let offset = state >> KEY_OFFSET_SHIFT & 0xFF_FFFF;
    match (phase, byte) {
        (OPEN, b'"') => {
            let first = if avoid.is_empty() { KEY_FREE } else { 0 };
            return Step::go(key_state(first, 0, BODY));
        }
        (KEY_COLON, b':') => return Step::go(KEY_SPACE),
        (KEY_SPACE, b' ') => return Step::DONE,
        (OPEN | KEY_COLON | KEY_SPACE, _) => return Step::DEAD,
        _ => {}
    }
    let (name, offset) = match name {
        KEY_FREE => (KEY_FREE, 1),
        _ => narrow_names(avoid, name as usize, offset as usize, byte),
    };
    match inside_string(phase, byte) {
        InString::Dead | InString::Phase(ESCAPE) => Step::DEAD,
        InString::Quote => {
            let at = state >> KEY_OFFSET_SHIFT & 0xFF_FFFF;
            let current = state >> KEY_NAME_SHIFT;
            let is_taken = avoid.get(current as usize).is_some_and(|name| name.len() as u64 == at);
            if at == 0 || (current != KEY_FREE && is_taken) { Step::DEAD } else { Step::go(KEY_COLON) }
        }
        InString::Phase(phase) => Step::go(key_state(name, offset, phase)),
        InString::Character => Step::go(key_state(name, offset, BODY)),
    }
}

fn narrow_names(avoid: &[String], name: usize, offset: usize, byte: u8) -> (u64, u64) {
    let prefix = &avoid[name].as_bytes()[..offset];
    let ahead = avoid[name..].partition_point(|other| {
        let other = other.as_bytes();
        let shared = &other[..other.len().min(offset)];
        shared < prefix || (shared == prefix && other.get(offset).is_none_or(|&next| next < byte))
    });
    let found = avoid.get(name + ahead).map(String::as_bytes);
    match found.is_some_and(|found| found.starts_with(prefix) && found.get(offset) == Some(&byte)) {
        true => ((name + ahead) as u64, offset as u64 + 1),
        false => (KEY_FREE, 1),
    }
}

const LITERAL_OFFSET_BITS: u32 = 23;
const LITERAL_INDEX_BITS: u32 = 18;
const _: () = assert!(MAX_TEXT_BYTES <= 1 << LITERAL_OFFSET_BITS && MAX_EDGES < 1 << LITERAL_INDEX_BITS);

fn literal_range(texts: &[String], state: u64) -> (usize, usize, usize) {
    if state == OPEN {
        return (0, texts.len(), 0);
    }
    let bits = |from: u32, count: u32| (state >> from & ((1 << count) - 1)) as usize;
    let low = bits(LITERAL_OFFSET_BITS, LITERAL_INDEX_BITS);
    let high = bits(LITERAL_OFFSET_BITS + LITERAL_INDEX_BITS, LITERAL_INDEX_BITS);
    (low, high, bits(0, LITERAL_OFFSET_BITS))
}

fn literal_step(texts: &[String], state: u64, byte: u8) -> Step {
    let (low, high, offset) = literal_range(texts, state);
    let first = low + texts[low..high].partition_point(|text| text.as_bytes()[offset] < byte);
    let end = first + texts[first..high].partition_point(|text| text.as_bytes()[offset] == byte);
    let done = first < end && texts[first].len() == offset + 1;
    let first = first + usize::from(done);
    let range = (end as u64) << LITERAL_INDEX_BITS | first as u64;
    let next = (first < end).then_some(range << LITERAL_OFFSET_BITS | (offset as u64 + 1));
    Step { next, done }
}

const NUMBER_START: u64 = 0;
const NEGATIVE: u64 = 1;
const WHOLE: u64 = 2;
const POINT: u64 = 3;
const FRACTION: u64 = 4;
const EXPONENT: u64 = 5;
const EXPONENT_SIGN: u64 = 6;
const EXPONENT_DIGITS: u64 = 7;
const ZERO: u64 = 8;
const POSITIVE_RANGE: u64 = 9;
const NEGATIVE_RANGE: u64 = 10;

fn digits(phase: u64, count: u64) -> u64 {
    count << 8 | phase
}

fn number_step(state: u64, byte: u8) -> Step {
    let (phase, count) = (state & PHASE_MASK, state >> 8);
    let more = |phase: u64, limit: u64| match count < limit {
        true => Step::may_end(Some(digits(phase, count + 1))),
        false => Step::DEAD,
    };
    match (phase, byte) {
        (NUMBER_START, b'-') => Step::go(NEGATIVE),
        (NUMBER_START | NEGATIVE, b'0') => Step::may_end(Some(ZERO)),
        (NUMBER_START | NEGATIVE, b'1'..=b'9') => Step::may_end(Some(digits(WHOLE, 1))),
        (WHOLE, b'0'..=b'9') => more(WHOLE, MAX_WHOLE_DIGITS),
        (WHOLE | ZERO, b'.') => Step::go(POINT),
        (POINT, b'0'..=b'9') => Step::may_end(Some(digits(FRACTION, 1))),
        (FRACTION, b'0'..=b'9') => more(FRACTION, MAX_FRACTION_DIGITS),
        (WHOLE | ZERO | FRACTION, b'e' | b'E') => Step::go(EXPONENT),
        (EXPONENT, b'+' | b'-') => Step::go(EXPONENT_SIGN),
        (EXPONENT | EXPONENT_SIGN, b'0'..=b'9') => Step::may_end(Some(digits(EXPONENT_DIGITS, 1))),
        (EXPONENT_DIGITS, b'0'..=b'9') => more(EXPONENT_DIGITS, MAX_EXPONENT_DIGITS),
        _ => Step::DEAD,
    }
}

fn integer_step(state: u64, byte: u8, min: i64, max: i64) -> Step {
    let (phase, value) = (state & PHASE_MASK, (state >> 8) as i64);
    let positive = (min.max(0), max);
    let negative = ((-max).max(1), -min);
    let digit = i64::from(byte.wrapping_sub(b'0'));
    match (phase, byte) {
        (NUMBER_START, b'-') if negative.0 <= negative.1 => Step::go(NEGATIVE),
        (NUMBER_START, b'0') if min <= 0 && max >= 0 => Step::may_end(None),
        (NUMBER_START, b'1'..=b'9') => integer_digit(POSITIVE_RANGE, digit, positive),
        (NEGATIVE, b'1'..=b'9') => integer_digit(NEGATIVE_RANGE, digit, negative),
        (POSITIVE_RANGE, b'0'..=b'9') => integer_digit(POSITIVE_RANGE, value * 10 + digit, positive),
        (NEGATIVE_RANGE, b'0'..=b'9') => integer_digit(NEGATIVE_RANGE, value * 10 + digit, negative),
        (WHOLE, b'0'..=b'9') if value < MAX_WHOLE_DIGITS as i64 => {
            Step::may_end(Some(digits(WHOLE, value as u64 + 1)))
        }
        _ => Step::DEAD,
    }
}

fn integer_digit(phase: u64, value: i64, (low, high): (i64, i64)) -> Step {
    if value > high {
        return Step::DEAD;
    }
    let done = value >= low;
    if high == NO_LIMIT {
        return match done {
            true => Step::may_end(Some(digits(WHOLE, u64::from(value.ilog10()) + 1))),
            false => Step::go((value as u64) << 8 | phase),
        };
    }
    let extensions = std::iter::successors(Some((value * 10, value * 10 + 9)), |(first, last)| {
        Some((first * 10, last * 10 + 9)).filter(|(first, _)| *first <= high)
    });
    let can_grow = extensions.take_while(|(first, _)| *first <= high).any(|(_, last)| last >= low);
    let next = can_grow.then_some((value as u64) << 8 | phase);
    match done || can_grow {
        true => Step { next, done },
        false => Step::DEAD,
    }
}

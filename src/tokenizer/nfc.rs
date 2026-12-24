use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use super::unicode_nfc::{CLASSES, PAIRS};

const FIRST_LOOSE_ACCENT: char = '\u{300}';
const HANGUL: u32 = 0xAC00;
const LEADS: u32 = 0x1100;
const VOWELS: u32 = 0x1161;
const TAILS: u32 = 0x11A7;
const LEAD_COUNT: u32 = 19;
const VOWEL_COUNT: u32 = 21;
const TAIL_COUNT: u32 = 28;
const HANGUL_COUNT: u32 = LEAD_COUNT * VOWEL_COUNT * TAIL_COUNT;

static JOINS: LazyLock<HashMap<(u32, u32), u32>> = LazyLock::new(|| {
    let joining = PAIRS.iter().filter(|&&(.., joins)| joins);
    joining.map(|&(whole, first, second, _)| ((first, second), whole)).collect()
});

pub(crate) fn joined(text: &str) -> Cow<'_, str> {
    if text.chars().all(|c| c < FIRST_LOOSE_ACCENT) {
        return Cow::Borrowed(text);
    }
    let mut parts = Vec::with_capacity(text.len());
    text.chars().for_each(|c| take_apart(c as u32, &mut parts));
    for accents in parts.chunk_by_mut(|a, b| (a.1 == 0) == (b.1 == 0)) {
        if accents[0].1 != 0 {
            accents.sort_by_key(|&(_, class)| class);
        }
    }
    Cow::Owned(put_together(&parts).into_iter().filter_map(char::from_u32).collect())
}

fn class_of(code: u32) -> u8 {
    let after = CLASSES.partition_point(|&(first, ..)| first <= code);
    match after.checked_sub(1).map(|at| CLASSES[at]) {
        Some((_, last, class)) if code <= last => class,
        _ => 0,
    }
}

fn take_apart(code: u32, out: &mut Vec<(u32, u8)>) {
    let syllable = code.wrapping_sub(HANGUL);
    if syllable < HANGUL_COUNT {
        let (rest, tail) = (syllable / TAIL_COUNT, syllable % TAIL_COUNT);
        out.extend([(LEADS + rest / VOWEL_COUNT, 0), (VOWELS + rest % VOWEL_COUNT, 0)]);
        out.extend((tail > 0).then_some((TAILS + tail, 0)));
        return;
    }
    match PAIRS.binary_search_by_key(&code, |&(whole, ..)| whole) {
        Ok(at) => {
            let (_, first, second, _) = PAIRS[at];
            take_apart(first, out);
            out.extend((second != 0).then(|| (second, class_of(second))));
        }
        Err(_) => out.push((code, class_of(code))),
    }
}

fn join(first: u32, second: u32) -> Option<u32> {
    let (lead, vowel) = (first.wrapping_sub(LEADS), second.wrapping_sub(VOWELS));
    if lead < LEAD_COUNT && vowel < VOWEL_COUNT {
        return Some(HANGUL + (lead * VOWEL_COUNT + vowel) * TAIL_COUNT);
    }
    let (syllable, tail) = (first.wrapping_sub(HANGUL), second.wrapping_sub(TAILS));
    if syllable < HANGUL_COUNT && syllable.is_multiple_of(TAIL_COUNT) && (1..TAIL_COUNT).contains(&tail) {
        return Some(first + tail);
    }
    JOINS.get(&(first, second)).copied()
}

fn put_together(parts: &[(u32, u8)]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::with_capacity(parts.len());
    let mut letter = None;
    let mut last_class = None;
    for &(code, class) in parts {
        let is_reachable = last_class.is_none_or(|last| last < class);
        let whole = letter.filter(|_| is_reachable).and_then(|at: usize| Some((at, join(out[at], code)?)));
        if let Some((at, whole)) = whole {
            out[at] = whole;
            continue;
        }
        if class == 0 {
            letter = Some(out.len());
        }
        last_class = (class != 0).then_some(class);
        out.push(code);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_and_accents_are_joined_in_the_standard_order() {
        for (split, whole) in [
            ("cafe\u{301}", "caf\u{e9}"),
            ("Vie\u{323}\u{302}t", "Vi\u{1ec7}t"),
            ("Vie\u{302}\u{323}t", "Vi\u{1ec7}t"),
            ("\u{1112}\u{1161}\u{11ab}", "\u{d55c}"),
            ("\u{1112}\u{1161}", "\u{d558}"),
            ("\u{d558}\u{11ab}", "\u{d55c}"),
            ("\u{212b}", "\u{c5}"),
            ("\u{f900}", "\u{8c48}"),
            ("q\u{307}\u{323}", "q\u{323}\u{307}"),
            ("\u{958}", "\u{915}\u{93c}"),
            ("a\u{305}\u{301}", "a\u{305}\u{301}"),
            ("a\n\u{301}", "a\n\u{301}"),
            ("\u{d558}\u{11a7}", "\u{d558}\u{11a7}"),
        ] {
            assert_eq!(joined(split), whole, "{}", split.escape_unicode());
            assert_eq!(joined(whole), whole, "{}", whole.escape_unicode());
        }
    }

    #[test]
    fn text_without_loose_accents_is_not_copied() {
        for text in ["", "plain text", "caf\u{e9} M\u{fc}ller", "\0\n\u{2ff}"] {
            assert!(matches!(joined(text), Cow::Borrowed(same) if same == text), "{text:?}");
        }
    }
}

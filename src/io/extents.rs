use std::ops::Range;

use crate::error::{Result, TandemError};

const CONTEXT: &str = "plan_extents";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSpan {
    pub offset: u64,
    pub len: usize,
}

impl FileSpan {
    fn end(&self) -> Result<u64> {
        self.offset
            .checked_add(self.len as u64)
            .ok_or_else(|| TandemError::invalid_input(CONTEXT, "file span overflows u64"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extent {
    pub offset: u64,
    pub len: usize,
    pub spans: Range<usize>,
}

pub fn plan_extents(spans: &[FileSpan], slot_bytes: usize) -> Result<Vec<Extent>> {
    if !spans.is_sorted_by_key(|span| span.offset) {
        return Err(TandemError::invalid_input(CONTEXT, "file spans are not in file order"));
    }
    let mut extents: Vec<Extent> = Vec::new();
    for (index, span) in spans.iter().enumerate() {
        let end = span.end()?;
        if let Some(open) = extents.last_mut()
            && end.saturating_sub(open.offset) <= slot_bytes as u64
        {
            open.len = open.len.max((end - open.offset) as usize);
            open.spans.end = index + 1;
            continue;
        }
        if span.len > slot_bytes {
            return Err(TandemError::invalid_input(
                CONTEXT,
                format!("{} bytes at {} do not fit a {slot_bytes}-byte slot", span.len, span.offset),
            ));
        }
        extents.push(Extent { offset: span.offset, len: span.len, spans: index..index + 1 });
    }
    Ok(extents)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOT: usize = 16_384;

    fn spans(list: &[(u64, usize)]) -> Vec<FileSpan> {
        list.iter().map(|&(offset, len)| FileSpan { offset, len }).collect()
    }

    #[test]
    fn neighbouring_spans_share_one_read_and_a_full_slot_starts_the_next() {
        let extents = plan_extents(&spans(&[(5000, 100), (5120, 3000), (9000, 12_384), (21_384, 1)]), SLOT).unwrap();

        assert_eq!(
            extents,
            [
                Extent { offset: 5000, len: SLOT, spans: 0..3 },
                Extent { offset: 21_384, len: 1, spans: 3..4 },
            ]
        );
    }

    #[test]
    fn oversized_unordered_and_overflowing_spans_are_refused() {
        assert_eq!(plan_extents(&spans(&[(4095, SLOT)]), SLOT).unwrap().len(), 1);
        assert!(plan_extents(&spans(&[(0, SLOT + 1)]), SLOT).is_err());
        assert!(plan_extents(&spans(&[(9000, 10), (10, 10)]), SLOT).is_err());
        assert!(plan_extents(&spans(&[(u64::MAX - 5, 10)]), SLOT).is_err());
    }
}

use std::arch::x86_64::*;

use crate::cpu::batched::{CHUNK_ELEMS, Scratch, Shape, TILE_ROWS, UNIT_BLOCKS, UNIT_ELEMS};
use crate::cpu::input::ActBlock;
use crate::cpu::repack::{WeightTile, gather_q4_k};
use crate::cpu::thread_pool::SharedMutPtr;

const CACHE_LINE: usize = 64;
const MAX_STEP: usize = 4;
const UNIT_CODES: usize = 8;
const UNIT_SCALES: usize = 4;

struct Pace {
    next: *const u8,
    lines: usize,
    ticks: usize,
    asked: usize,
    tick: usize,
}

impl Pace {
    fn new(tile: &WeightTile<'_>, base: usize, units: usize, in_dim: usize, n_rows: usize) -> Self {
        let tile_bytes = TILE_ROWS * tile.row_bytes;
        let next = tile.first_row * tile.row_bytes + tile_bytes + tile_bytes * base / in_dim;
        let steps = n_rows / MAX_STEP + (n_rows % MAX_STEP).div_ceil(2);
        Self {
            next: tile.w.as_ptr().wrapping_add(next / CACHE_LINE * CACHE_LINE),
            lines: (tile_bytes * units * UNIT_ELEMS / in_dim).div_ceil(CACHE_LINE),
            ticks: steps * units,
            asked: 0,
            tick: 0,
        }
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.tick += 1;
        let due = self.lines * self.tick / self.ticks;
        while self.asked < due {
            let line = self.next.wrapping_add(self.asked * CACHE_LINE);
            unsafe { _mm_prefetch::<_MM_HINT_T1>(line.cast()) };
            self.asked += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
pub(super) unsafe fn tile_pass(
    tile: &WeightTile<'_>,
    acts: &[ActBlock],
    y: &SharedMutPtr<f32>,
    scratch: &mut Scratch,
    shape: &Shape,
) {
    let mask = ((1u32 << tile.rows) - 1) as __mmask16;
    let blocks = shape.in_dim / 32;
    let n_rows = acts.len() / blocks;
    for base in (0..shape.in_dim).step_by(CHUNK_ELEMS) {
        let units = (shape.in_dim - base).min(CHUNK_ELEMS) / UNIT_ELEMS;
        let codes = &mut scratch.codes[..units * UNIT_CODES];
        let scales = &mut scratch.scales[..units * UNIT_SCALES];
        gather_q4_k(tile, base, codes, scales);
        let mut pace = Pace::new(tile, base, units, shape.in_dim, n_rows);
        let row = |n: usize| &acts[n * blocks + base / 32..][..units * UNIT_BLOCKS];
        let out = |n: usize| unsafe { y.get().add(n * shape.out_dim + tile.first_row) };
        let mut n = 0;
        while n < n_rows {
            unsafe {
                n += match n_rows - n {
                    1 => add_rows(codes, scales, [row(n)], [out(n)], mask, base == 0, &mut pace),
                    2 | 3 => {
                        let (rows, outs) = ([row(n), row(n + 1)], [out(n), out(n + 1)]);
                        add_rows(codes, scales, rows, outs, mask, base == 0, &mut pace)
                    }
                    _ => {
                        let rows = [row(n), row(n + 1), row(n + 2), row(n + 3)];
                        let outs = [out(n), out(n + 1), out(n + 2), out(n + 3)];
                        add_rows(codes, scales, rows, outs, mask, base == 0, &mut pace)
                    }
                };
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_rows<const R: usize>(
    codes: &[__m512i],
    scales: &[__m512],
    acts: [&[ActBlock]; R],
    out: [*mut f32; R],
    mask: __mmask16,
    is_first: bool,
    pace: &mut Pace,
) -> usize {
    let nibble = _mm512_set1_epi8(0x0F);
    let start = if is_first { 0 } else { mask };
    let mut totals = [_mm512_setzero_ps(); R];
    for r in 0..R {
        totals[r] = unsafe { _mm512_maskz_loadu_ps(start, out[r]) };
    }
    for row in acts {
        assert_eq!(row.len() * UNIT_CODES, codes.len() * UNIT_BLOCKS);
    }
    let block = |r: usize, at: usize| unsafe { &*acts[r].as_ptr().add(at) };
    let units = codes.chunks_exact(UNIT_CODES).zip(scales.chunks_exact(UNIT_SCALES));
    for (unit, (codes, scales)) in units.enumerate() {
        pace.advance();
        let mut first = [_mm512_setzero_si512(); R];
        let mut second = [_mm512_setzero_si512(); R];
        for g in 0..UNIT_CODES {
            let low = _mm512_and_si512(codes[g], nibble);
            let high = _mm512_and_si512(_mm512_srli_epi16::<4>(codes[g]), nibble);
            for r in 0..R {
                let (a, b) = (block(r, unit * UNIT_BLOCKS), block(r, unit * UNIT_BLOCKS + 1));
                first[r] = _mm512_dpbusd_epi32(first[r], low, _mm512_set1_epi32(a.values[g]));
                second[r] = _mm512_dpbusd_epi32(second[r], high, _mm512_set1_epi32(b.values[g]));
            }
        }
        for r in 0..R {
            let (a, b) = (block(r, unit * UNIT_BLOCKS), block(r, unit * UNIT_BLOCKS + 1));
            totals[r] = _mm512_add_ps(totals[r], term(scales[0], scales[1], first[r], a));
            totals[r] = _mm512_add_ps(totals[r], term(scales[2], scales[3], second[r], b));
        }
    }
    for r in 0..R {
        unsafe { _mm512_mask_storeu_ps(out[r], mask, totals[r]) };
    }
    R
}

#[inline]
#[target_feature(enable = "avx512f")]
fn term(scale: __m512, low: __m512, dot: __m512i, act: &ActBlock) -> __m512 {
    let product = _mm512_mul_ps(_mm512_set1_ps(act.scale), _mm512_cvtepi32_ps(dot));
    _mm512_sub_ps(_mm512_mul_ps(scale, product), _mm512_mul_ps(low, _mm512_set1_ps(act.scaled_sum)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loads_of_the_next_tile_are_spread_and_each_line_is_asked_for_once() {
        let (row_bytes, in_dim, units) = (1152, 2048, CHUNK_ELEMS / UNIT_ELEMS);
        let w = vec![0u8; 3 * TILE_ROWS * row_bytes];
        for (first_row, base) in [(0, 0), (0, CHUNK_ELEMS), (TILE_ROWS, 0)] {
            let tile = WeightTile { w: &w, row_bytes, first_row, rows: TILE_ROWS };
            for (n_rows, steps) in [(2usize, 1usize), (3, 2), (4, 1), (5, 2), (7, 3), (8, 2), (32, 8), (33, 9)] {
                let mut pace = Pace::new(&tile, base, units, in_dim, n_rows);
                let start = (first_row + TILE_ROWS) * row_bytes + base * TILE_ROWS * row_bytes / in_dim;
                assert_eq!(pace.next as usize - w.as_ptr() as usize, start);
                assert_eq!(pace.lines, TILE_ROWS * row_bytes / 2 / CACHE_LINE);
                let mut most = 0;
                for _ in 0..steps * units {
                    let before = pace.asked;
                    pace.advance();
                    most = most.max(pace.asked - before);
                }
                assert_eq!(pace.asked, pace.lines, "{n_rows} rows");
                assert!(most <= pace.lines.div_ceil(steps * units), "{n_rows} rows ask for {most} at once");
            }
        }
    }
}

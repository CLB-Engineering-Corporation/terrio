// SPDX-FileCopyrightText: Copyright (c) 2026 William M. Katzenmeyer, P.E., C.F.M. / CLB Engineering
// SPDX-License-Identifier: MIT

//! Area-matched overviews (`area_matched`, the mean) computed a row at a time, in memory bounded
//! by the raster's width rather than its pixel count (CLB fork).
//!
//! [`super::band`] holds a band and each of its levels whole: a 4.7 gigapixel Float32 band took
//! about 10.5 bytes per pixel. Here the levels are the same, value for value, from passes over the
//! full resolution read in strips:
//!
//! - A level's sums and weights are reduced from the level before as [`super::reduce`] reduces
//!   them (the same additions, in the same order), each output row once the input rows of its
//!   footprint are in ([`Cascade`]). A level is reduced from all of the level before, not from
//!   the cells it keeps, so every level of a pass comes from one read of the image.
//! - Which cells a level keeps ([`super::select`]) is decided by a threshold weight (the
//!   `target`-th heaviest) and, among the cells of exactly that weight, the `remaining` with the
//!   highest key (kept 4-neighbours, dither, index). The first pass counts each level's weights
//!   ([`Selection::new`]); when the ties must be ranked, later passes narrow the cutoff key
//!   with histograms of its leading bits ([`Hunt`]), then collect the few keys left. The cells a
//!   level keeps are then those above the threshold weight and the ties at or above the key.
//! - The last pass gives each level's kept means, and nodata elsewhere, to the COG writer.

use super::{BandReport, dither, groups, round_ratio};
use crate::pixel::Pixel;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::ops::Range;

/// The most tied keys a pass collects for one level: beyond it, the tie's key is narrowed by a
/// histogram of 16 more of its bits first (16 bytes each: 64 MiB). Tests narrow keys beyond 64.
const CANDIDATES: u64 = if cfg!(test) { 64 } else { 1 << 22 };

/// One level reduced from the rows of the level before (or of the image) as they come.
struct Reducer {
    xs: Vec<Range<usize>>,
    ys: Vec<Range<usize>>,
    /// The output row being reduced.
    oy: usize,
    /// The input rows taken.
    seen: usize,
    /// Per cell of the output row, the sum and weight so far.
    acc: Vec<(f64, u64)>,
}

impl Reducer {
    fn new(from: (usize, usize), to: (usize, usize)) -> Self {
        Self { xs: groups(from.0, to.0), ys: groups(from.1, to.1), oy: 0, seen: 0, acc: vec![(-0.0, 0); to.0] }
    }

    /// Adds the next input row, `cell(x)` giving the sum and weight of its valid cells; returns
    /// the output row it completes. As [`super::reduce`]: each output cell adds the cells of the
    /// row in its footprint in order, starting from -0, then adds that to its sum.
    fn push(&mut self, cell: impl Fn(usize) -> Option<(f64, u64)>) -> Option<Vec<(f64, u64)>> {
        for (out, xr) in self.acc.iter_mut().zip(&self.xs) {
            let mut row = -0.0f64;
            for x in xr.clone() {
                if let Some((s, w)) = cell(x) {
                    row += s;
                    out.1 += w;
                }
            }
            out.0 += row;
        }
        self.seen += 1;
        if self.seen == self.ys[self.oy].end {
            self.oy += 1;
            return Some(std::mem::replace(&mut self.acc, vec![(-0.0, 0); self.xs.len()]));
        }
        None
    }
}

/// The levels of `sizes` of a band of `cols x rows` samples, each reduced a row at a time.
pub(crate) struct Cascade {
    reducers: Vec<Reducer>,
}

impl Cascade {
    /// # Errors
    /// `InvalidData` when a size is larger than the level before it, as [`super::band`].
    pub(crate) fn new((cols, rows): (usize, usize), sizes: &[(usize, usize)]) -> Result<Self> {
        let mut from = (cols, rows);
        let mut reducers = Vec::with_capacity(sizes.len());
        for &(w, h) in sizes {
            if w == 0 || h == 0 || w > from.0 || h > from.1 {
                return Err(Error::InvalidData(format!("area-matched overview {w}x{h} is larger than the level before it")));
            }
            reducers.push(Reducer::new(from, (w, h)));
            from = (w, h);
        }
        Ok(Self { reducers })
    }

    /// Takes the next row of the image, `cell(x)` giving the value and weight (1) of a valid
    /// sample, and calls `sink(level, row, cells)` for each row of a level it completes (`level`
    /// 0 for the first overview), finer levels first.
    pub(crate) fn feed(
        &mut self,
        cell: impl Fn(usize) -> Option<f64>,
        sink: &mut impl FnMut(usize, usize, &[(f64, u64)]) -> Result<()>,
    ) -> Result<()> {
        let Some(first) = self.reducers.first_mut() else { return Ok(()) };
        let mut done = first.push(|x| cell(x).map(|v| (v, 1)));
        let mut k = 0;
        while let Some(cells) = done {
            sink(k, self.reducers[k].oy - 1, &cells)?;
            k += 1;
            let Some(next) = self.reducers.get_mut(k) else { break };
            done = next.push(|x| {
                let (s, w) = cells[x];
                (w > 0).then_some((s, w))
            });
        }
        Ok(())
    }
}

/// What a level's first pass counted: per weight, its nonempty cells.
#[derive(Default)]
pub(crate) struct Counts {
    pub(crate) weights: BTreeMap<u64, u64>,
    /// Whether a nonempty cell has an undefined sum (opposite infinities).
    pub(crate) nan_sum: bool,
}

impl Counts {
    pub(crate) fn add(&mut self, cells: &[(f64, u64)]) {
        for &(s, w) in cells {
            if w > 0 {
                *self.weights.entry(w).or_default() += 1;
                self.nan_sum |= s.is_nan();
            }
        }
    }
}

/// A tied cell's rank ([`super::select`]): its kept 4-neighbours, its dither, its index.
pub(crate) type Key = (u8, u64, u64);

/// A level row with the weights of the rows above and below it, if any.
pub(crate) type Around<'a> = (Option<&'a [u64]>, &'a [(f64, u64)], Option<&'a [u64]>);

/// Which cells of a level stay valid.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Selection {
    pub(crate) target: u64,
    threshold: u64,
    /// The ties to keep, `remaining` of `ties`; all when no fewer.
    remaining: u64,
    ties: u64,
    /// The level's decimation factor, which salts the dither.
    salt: u64,
    /// The lowest key of the ties kept, once found.
    cutoff: Option<Key>,
}

impl Selection {
    /// The selection of a level of `n_cells` cells over an image of `pixels` pixels of which
    /// `base` are valid, from the counts of its weights.
    ///
    /// # Errors
    /// `Unsupported` when the target is more than the nonempty cells, as [`super::select`].
    pub(crate) fn new(counts: &Counts, base: u64, pixels: u128, n_cells: u128, factor: u64) -> Result<Self> {
        let target = round_ratio(base as u128 * n_cells, pixels) as u64;
        let nonempty: u64 = counts.weights.values().sum();
        if target > nonempty {
            return Err(Error::Unsupported(format!(
                "area-matched overview needs {target} valid cells; available nonempty footprints: {nonempty}"
            )));
        }
        let salt = factor.wrapping_mul(0x2545_F491);
        let mut s = Self { target, threshold: 0, remaining: 0, ties: 0, salt, cutoff: None };
        if target == 0 {
            return Ok(s);
        }
        // The target-th heaviest weight, and the cells heavier than it.
        let mut above = 0;
        for (&w, &n) in counts.weights.iter().rev() {
            if above + n >= target {
                (s.threshold, s.ties, s.remaining) = (w, n, target - above);
                break;
            }
            above += n;
        }
        Ok(s)
    }

    /// Whether the ties must be ranked: some, not all, are kept.
    pub(crate) fn ranks(&self) -> bool {
        self.target > 0 && self.remaining < self.ties
    }

    fn is_tie(&self, w: u64) -> bool {
        self.target > 0 && w == self.threshold
    }

    /// The key of tied cell `x` of row `y` of a level `cols` wide, from the weights of the rows
    /// above and below (`None` at an edge).
    fn key(&self, y: usize, x: usize, cols: usize, (up, row, down): Around<'_>) -> Key {
        let t = self.threshold;
        let kept =
            [up.is_some_and(|u| u[x] > t), down.is_some_and(|d| d[x] > t), x > 0 && row[x - 1].1 > t, x + 1 < cols && row[x + 1].1 > t];
        let i = (y * cols + x) as u64;
        (kept.iter().filter(|k| **k).count() as u8, dither(i, self.salt), i)
    }

    /// Whether a cell of weight `w` (its key `key` when tied) is kept, once the cutoff is known.
    fn keeps(&self, w: u64, key: impl FnOnce() -> Key) -> bool {
        if self.target == 0 || w < self.threshold {
            return false;
        }
        if w > self.threshold || self.remaining >= self.ties {
            return true;
        }
        key() >= self.cutoff.expect("the cutoff of a ranked level is found before its cells are kept")
    }

    /// What the level keeps of the valid full-resolution area ([`BandReport::area_ratios`]).
    pub(crate) fn area_ratio(&self, base: u64, pixels: u128, n_cells: u128) -> f64 {
        let kept = self.target as u128;
        match base {
            0 => 1.0,
            _ if pixels.is_multiple_of(n_cells) => (kept * (pixels / n_cells)) as f64 / base as f64,
            _ => (kept * pixels) as f64 / (n_cells * base as u128) as f64,
        }
    }
}

/// The search for a ranked level's cutoff key: the `need`-th highest key among the ties matching
/// what is known of it (its neighbours and leading dither bits).
pub(crate) struct Hunt {
    need: u64,
    /// The ties matching: their count, and their neighbours and dither prefix once known.
    matching: u64,
    known: Option<(u8, u32, u64)>,
    /// This pass's histogram (by neighbours and 16 dither bits, then by the next 16), or the keys
    /// collected.
    hist: Vec<u64>,
    keys: Vec<(u64, u64)>,
}

impl Hunt {
    pub(crate) fn new(s: &Selection) -> Self {
        let mut h = Self { need: s.remaining, matching: s.ties, known: None, hist: Vec::new(), keys: Vec::new() };
        h.start_pass();
        h
    }

    /// Whether this pass collects keys, rather than counting the next bits.
    fn collects(&self) -> bool {
        self.matching <= CANDIDATES || self.known.is_some_and(|(_, bits, _)| bits >= 64)
    }

    fn start_pass(&mut self) {
        self.keys.clear();
        self.hist = if self.collects() {
            Vec::new()
        } else if self.known.is_none() {
            vec![0; 5 << 16]
        } else {
            vec![0; 1 << 16]
        };
    }

    fn matches(&self, (n, d, _): Key) -> bool {
        match self.known {
            None => true,
            Some((kn, bits, prefix)) => n == kn && d >> (64 - bits) == prefix,
        }
    }

    fn take(&mut self, key: Key) {
        if !self.matches(key) {
            return;
        }
        let (n, d, i) = key;
        match self.known {
            _ if self.collects() => self.keys.push((d, i)),
            None => self.hist[(usize::from(n) << 16) | (d >> 48) as usize] += 1,
            Some((_, bits, _)) => self.hist[((d >> (48 - bits)) & 0xFFFF) as usize] += 1,
        }
    }

    /// Ends a pass: the cutoff when found, else narrows what is known for the next pass.
    fn end_pass(&mut self) -> Option<Key> {
        // A hunt starts with more ties than it collects ([`Search::new`]), so the keys collected
        // all have the neighbours found by an earlier pass.
        if let (true, Some((n, _, _))) = (self.collects(), self.known) {
            let mut keys: Vec<Key> = self.keys.iter().map(|&(d, i)| (n, d, i)).collect();
            keys.sort_unstable_by(|a, b| b.cmp(a));
            return keys.get(self.need as usize - 1).copied();
        }
        // The bucket, from the top, holding the `need`-th highest key.
        let mut seen = 0;
        let buckets = self.hist.len();
        for b in (0..buckets).rev() {
            let c = self.hist[b];
            if seen + c >= self.need {
                self.need -= seen;
                self.matching = c;
                self.known = Some(match self.known {
                    None => ((b >> 16) as u8, 16, (b & 0xFFFF) as u64),
                    Some((n, bits, prefix)) => (n, bits + 16, (prefix << 16) | b as u64),
                });
                break;
            }
            seen += c;
        }
        self.start_pass();
        None
    }
}

/// A ranked level whose ties are few enough to collect with their keys whole in one pass.
pub(crate) struct Collect {
    need: u64,
    keys: Vec<Key>,
}

/// How a pass looks for a ranked level's cutoff.
pub(crate) enum Search {
    Collect(Collect),
    Hunt(Hunt),
}

impl Search {
    pub(crate) fn new(s: &Selection) -> Self {
        if s.ties <= CANDIDATES {
            Self::Collect(Collect { need: s.remaining, keys: Vec::with_capacity(s.ties as usize) })
        } else {
            Self::Hunt(Hunt::new(s))
        }
    }

    fn take(&mut self, key: Key) {
        match self {
            Self::Collect(c) => c.keys.push(key),
            Self::Hunt(h) => h.take(key),
        }
    }

    /// Ends a pass: the cutoff, once found.
    fn end_pass(&mut self) -> Option<Key> {
        match self {
            Self::Collect(c) => {
                let mut keys = std::mem::take(&mut c.keys);
                keys.sort_unstable_by(|a, b| b.cmp(a));
                keys.get(c.need as usize - 1).copied()
            }
            Self::Hunt(h) => h.end_pass(),
        }
    }
}

/// The rows of a level, each held until the next is in, so that a cell's neighbours above and
/// below are known when it is ranked.
#[derive(Default)]
pub(crate) struct Lag {
    up: Option<Vec<u64>>,
    row: Option<(usize, Vec<(f64, u64)>)>,
}

impl Lag {
    /// Takes row `y`, calling `f(y', up, row, down)` for the row before it, which it completes.
    pub(crate) fn push(
        &mut self,
        y: usize,
        cells: &[(f64, u64)],
        f: &mut impl FnMut(usize, Option<&[u64]>, &[(f64, u64)], Option<&[u64]>) -> Result<()>,
    ) -> Result<()> {
        let weights: Vec<u64> = cells.iter().map(|c| c.1).collect();
        if let Some((py, prow)) = self.row.take() {
            f(py, self.up.as_deref(), &prow, Some(&weights))?;
            self.up = Some(prow.iter().map(|c| c.1).collect());
        }
        self.row = Some((y, cells.to_vec()));
        Ok(())
    }

    /// Completes the last row.
    pub(crate) fn finish(&mut self, f: &mut impl FnMut(usize, Option<&[u64]>, &[(f64, u64)], Option<&[u64]>) -> Result<()>) -> Result<()> {
        if let Some((y, row)) = self.row.take() {
            f(y, self.up.as_deref(), &row, None)?;
        }
        self.up = None;
        Ok(())
    }
}

/// A ranked level's search for its cutoff, over a pass of its rows.
pub(crate) struct Ranking {
    pub(crate) selection: Selection,
    search: Search,
    lag: Lag,
    cols: usize,
}

impl Ranking {
    pub(crate) fn new(selection: Selection, cols: usize) -> Self {
        let search = Search::new(&selection);
        Self { selection, search, lag: Lag::default(), cols }
    }

    pub(crate) fn push(&mut self, y: usize, cells: &[(f64, u64)]) -> Result<()> {
        let (s, search, cols) = (&self.selection, &mut self.search, self.cols);
        self.lag.push(y, cells, &mut |y, up, row, down| {
            for (x, c) in row.iter().enumerate() {
                if s.is_tie(c.1) {
                    search.take(s.key(y, x, cols, (up, row, down)));
                }
            }
            Ok(())
        })
    }

    /// Ends the pass: whether the cutoff is found (else another pass narrows it).
    pub(crate) fn end_pass(&mut self) -> Result<bool> {
        let (s, search, cols) = (&self.selection, &mut self.search, self.cols);
        self.lag.finish(&mut |y, up, row, down| {
            for (x, c) in row.iter().enumerate() {
                if s.is_tie(c.1) {
                    search.take(s.key(y, x, cols, (up, row, down)));
                }
            }
            Ok(())
        })?;
        match self.search.end_pass() {
            Some(cutoff) => {
                self.selection.cutoff = Some(cutoff);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

/// How a band's samples are valid and its means written, as [`super::band`] has them.
#[derive(Clone, Copy)]
pub(crate) struct Values<T> {
    key: T,
    has_key: bool,
    nodata: f64,
    replacement: f64,
    integral: bool,
}

impl<T: Pixel + PartialOrd> Values<T> {
    pub(crate) fn new(nodata: f64, replacement: f64, integral: bool) -> Self {
        let (key, has_key) = super::nodata_key::<T>(nodata, integral);
        Self { key, has_key, nodata, replacement, integral }
    }

    #[inline]
    pub(crate) fn valid(&self, v: T) -> bool {
        !v.to_f64().is_nan() && !(self.has_key && v == self.key)
    }

    /// A row of a level: the kept cells' means, nodata elsewhere.
    pub(crate) fn row(&self, s: &Selection, y: usize, (up, row, down): Around<'_>) -> Result<Vec<T>> {
        let cols = row.len();
        let mut out = Vec::with_capacity(cols);
        for (x, &(sum, w)) in row.iter().enumerate() {
            if !s.keeps(w, || s.key(y, x, cols, (up, row, down))) {
                out.push(T::from_f64(self.nodata));
                continue;
            }
            if sum.is_nan() {
                return Err(Error::Unsupported(format!(
                    "area-matched overview {cols} wide has an undefined mean in a kept cell (for example, opposite infinities)"
                )));
            }
            let mean = sum / w as f64;
            let v = T::from_f64(if self.integral { mean.round_ties_even() } else { mean });
            out.push(if self.has_key && v == self.key { T::from_f64(self.replacement) } else { v });
        }
        Ok(out)
    }
}

/// The report of a band's levels, from their selections.
pub(crate) fn report(selections: &[Selection], base: u64, (cols, rows): (usize, usize), sizes: &[(usize, usize)]) -> BandReport {
    let pixels = (cols * rows) as u128;
    BandReport {
        area_ratios: selections.iter().zip(sizes).map(|(s, &(w, h))| s.area_ratio(base, pixels, (w * h) as u128)).collect(),
        base_valid: base,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AreaMatched, band, halving_for_tests};
    use super::*;

    type Sink<'a> = dyn FnMut(usize, usize, &[(f64, u64)]) -> Result<()> + 'a;

    /// The levels and report of a band computed by rows: the counting pass, the ranking passes,
    /// the output pass.
    fn by_rows<T: Pixel + PartialOrd>(
        data: &[T],
        (cols, rows): (usize, usize),
        sizes: &[(usize, usize)],
        factors: &[u64],
        values: Values<T>,
    ) -> Result<(Vec<Vec<T>>, BandReport, usize)> {
        let feed = |sink: &mut Sink<'_>| -> Result<()> {
            let mut c = Cascade::new((cols, rows), sizes)?;
            for y in 0..rows {
                let row = &data[y * cols..(y + 1) * cols];
                c.feed(|x| values.valid(row[x]).then(|| row[x].to_f64()), &mut |k, r, cells| sink(k, r, cells))?;
            }
            Ok(())
        };
        let base = data.iter().filter(|v| values.valid(**v)).count() as u64;
        let mut counts: Vec<Counts> = sizes.iter().map(|_| Counts::default()).collect();
        feed(&mut |k, _, cells| {
            counts[k].add(cells);
            Ok(())
        })?;
        let pixels = (cols * rows) as u128;
        let mut selections = Vec::new();
        for (k, &(w, h)) in sizes.iter().enumerate() {
            selections.push(Selection::new(&counts[k], base, pixels, (w * h) as u128, factors[k])?);
        }
        let mut rankings: Vec<Option<Ranking>> =
            selections.iter().zip(sizes).map(|(s, &(w, _))| s.ranks().then(|| Ranking::new(s.clone(), w))).collect();
        let mut passes = 0;
        while rankings.iter().any(Option::is_some) {
            passes += 1;
            feed(&mut |k, r, cells| rankings[k].as_mut().map_or(Ok(()), |rk| rk.push(r, cells)))?;
            for k in 0..sizes.len() {
                if let Some(rk) = &mut rankings[k]
                    && rk.end_pass()?
                {
                    selections[k] = rk.selection.clone();
                    rankings[k] = None;
                }
            }
        }
        let mut out: Vec<Vec<T>> = sizes.iter().map(|_| Vec::new()).collect();
        let mut lags: Vec<Lag> = sizes.iter().map(|_| Lag::default()).collect();
        feed(&mut |k, r, cells| {
            let (s, o) = (&selections[k], &mut out[k]);
            lags[k].push(r, cells, &mut |y, up, row, down| {
                o.extend(values.row(s, y, (up, row, down))?);
                Ok(())
            })
        })?;
        for k in 0..sizes.len() {
            let (s, o) = (&selections[k], &mut out[k]);
            lags[k].finish(&mut |y, up, row, down| {
                o.extend(values.row(s, y, (up, row, down))?);
                Ok(())
            })?;
        }
        Ok((out, report(&selections, base, (cols, rows), sizes), passes))
    }

    fn compare(data: &[f32], (cols, rows): (usize, usize), sizes: &[(usize, usize)], nodata: f64) -> usize {
        let factors: Vec<u64> = (1..=sizes.len() as u32).map(|k| 1u64 << k).collect();
        let whole = band(data, (cols, rows), sizes, &factors, AreaMatched::Mean, nodata, -9998.0, false).unwrap();
        let (levels, report, passes) = by_rows(data, (cols, rows), sizes, &factors, Values::new(nodata, -9998.0, false)).unwrap();
        assert_eq!(report, whole.1);
        for (k, (a, b)) in levels.iter().zip(&whole.0).enumerate() {
            assert_eq!(a.len(), b.len(), "level {k}");
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "level {k} of {cols}x{rows}");
        }
        passes
    }

    /// A ragged wet extent: sums of waves above a threshold, NaN and nodata elsewhere.
    fn ragged(cols: usize, rows: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..cols * rows)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let (x, y) = ((i % cols) as f32, (i / cols) as f32);
                let v = (x * 0.13).sin() + (y * 0.07).cos() + (state % 1000) as f32 / 2500.0;
                match state % 7 {
                    0 => f32::NAN,
                    1 if v < 0.9 => -9999.0,
                    _ if v > 0.6 => v * 3.0,
                    _ => -9999.0,
                }
            })
            .collect()
    }

    #[test]
    fn rows_give_the_whole_levels_on_halving_and_odd_sizes() {
        for (cols, rows, n) in [(64, 64, 3), (200, 136, 4), (37, 19, 2), (513, 260, 5), (2, 9, 1)] {
            let data = ragged(cols, rows, (cols * rows) as u32);
            compare(&data, (cols, rows), &halving_for_tests(cols, rows, n), -9999.0);
        }
        // GDAL's odd COG sizes (rounded down), and levels of 2 or 3 per axis.
        let data = ragged(301, 157, 3);
        compare(&data, (301, 157), &[(150, 78), (75, 39), (37, 19), (18, 9)], -9999.0);
        compare(&data, (301, 157), &[(100, 52), (33, 17)], -9999.0);
        // A NaN nodata.
        compare(&data, (301, 157), &[(150, 78), (75, 39)], f64::NAN);
    }

    #[test]
    fn many_ties_are_hunted_by_histograms_and_give_the_same_levels() {
        // Every valid pixel alike, the levels' ties ranked over more than one pass.
        let (cols, rows) = (1100, 1000);
        let data: Vec<f32> =
            (0..cols * rows).map(|i| if (i % cols) * 3 % 11 == 0 || (i / cols) % 13 == 0 { -9999.0 } else { 1.5 }).collect();
        let passes = compare(&data, (cols, rows), &[(550, 500), (275, 250), (137, 125)], -9999.0);
        assert!(passes >= 2, "{passes}");
    }

    #[test]
    fn the_target_and_empty_bands_are_those_of_the_whole_band() {
        let empty = vec![-9999.0f32; 64 * 64];
        compare(&empty, (64, 64), &halving_for_tests(64, 64, 3), -9999.0);
        let full = vec![2.0f32; 64 * 64];
        compare(&full, (64, 64), &halving_for_tests(64, 64, 3), -9999.0);
    }
}

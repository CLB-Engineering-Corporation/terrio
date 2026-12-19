//! Exact polygon/cell intersection areas in the raster's affine pixel space.
//!
//! Each row of cells is a strip `bottom <= y <= top`. By Green's theorem, the area of a polygon
//! inside cell `left <= x <= left + 1` of that strip is `∮ (clamp(x, left, left + 1) - left - 1) dy`
//! around its boundary clipped to the strip. Horizontal parts of the boundary add nothing, so
//! only the edges crossing the strip are visited (an active edge table), each split where it
//! crosses cell columns: a piece inside a column adds its trapezoid to that cell and `-dy` to
//! every cell right of it (a running sum, as scanline font rasterizers accumulate coverage).
//! A row costs its crossing edges plus the cells they touch, never the whole bounding box.
use crate::Geometry;

#[path = "zonal_weighted_median.rs"]
mod quantiles;
pub(super) use quantiles::quantile;

/// A ring edge `a` to `b` (in ring order) that crosses rows `first..end` of the window, with the
/// sign turning its ring's signed area into coverage: + for an exterior ring, - for a hole,
/// either way round.
struct Edge {
    a: [f64; 2],
    b: [f64; 2],
    sign: f64,
    first: usize,
    end: usize,
}

/// Calls `emit(row, col, len, coverage)` for the covered cells of the window of `cols` by `rows`
/// cells at (`col`, `row`), in row-major order: runs of fully covered cells (coverage exactly 1)
/// and each partially covered cell alone (`len` 1). Uncovered cells are skipped.
///
/// `geometry` is a valid (multi)polygon in pixel space, `y` being minus the row: its rings are
/// simple, holes inside their exteriors, parts disjoint. Each cell then has, to rounding, the
/// area of `geometry` inside it, in `0..=1`; cells no edge crosses are exactly 0 or 1.
/// Invalid input (a bowtie, overlapping parts) is refused before this: its coverage here would
/// be the winding-number integral, which can differ from a clip of each ring.
pub(super) fn coverage(
    geometry: &Geometry,
    col: usize,
    row: usize,
    cols: usize,
    rows: usize,
    mut emit: impl FnMut(usize, usize, usize, f64),
) {
    let polygons = match super::super::topology::to_geo(geometry) {
        geo::Geometry::Polygon(p) => vec![p],
        geo::Geometry::MultiPolygon(p) => p.0,
        _ => unreachable!("zonal input was checked"),
    };
    let (col_f, row_f, cols_f, rows_f) = (col as f64, row as f64, cols as f64, rows as f64);
    let right = col_f + cols_f;
    let mut edges = Vec::new();
    for p in &polygons {
        for (k, ring) in std::iter::once(p.exterior()).chain(p.interiors()).enumerate() {
            let area = signed_area(&ring.0);
            if area == 0.0 {
                continue;
            }
            let sign = if (area > 0.0) == (k == 0) { 1.0 } else { -1.0 };
            for line in ring.lines() {
                let (a, b) = ([line.start.x, line.start.y], [line.end.x, line.end.y]);
                // Edges right of the window cover none of it.
                if a[0].min(b[0]) >= right {
                    continue;
                }
                let first = ((-a[1].max(b[1])).floor() - row_f).clamp(0.0, rows_f) as usize;
                let end = ((-a[1].min(b[1])).ceil() - row_f).clamp(0.0, rows_f) as usize;
                if first < end {
                    edges.push(Edge { a, b, sign, first, end });
                }
            }
        }
    }
    edges.sort_unstable_by_key(|e| e.first);
    let mut area = vec![0.0; cols];
    let mut cover = vec![0.0; cols + 1];
    // The row each cell was last touched in, plus one: no reset between rows.
    let mut stamp = vec![0usize; cols];
    let mut touched = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let mut next = 0;
    for y in 0..rows {
        active.retain(|&i| edges[i].end > y);
        while next < edges.len() && edges[next].first <= y {
            active.push(next);
            next += 1;
        }
        if active.is_empty() {
            if next == edges.len() {
                break;
            }
            continue;
        }
        let bottom = -((row + y + 1) as f64);
        let top = bottom + 1.0;
        let mut carry = 0.0;
        touched.clear();
        let mut touch = |c: usize, touched: &mut Vec<usize>| {
            if stamp[c] != y + 1 {
                stamp[c] = y + 1;
                touched.push(c);
            }
        };
        for &i in &active {
            let Edge { a, b, sign, .. } = edges[i];
            if a[1] == b[1] {
                // A horizontal edge inside the strip adds no area, but its cells are partial.
                if bottom < a[1] && a[1] < top {
                    let lo = (a[0].min(b[0]).floor() - col_f).max(0.0);
                    let hi = (a[0].max(b[0]).floor() - col_f).min(cols_f - 1.0);
                    if lo <= hi {
                        (lo as usize..=hi as usize).for_each(|c| touch(c, &mut touched));
                    }
                }
                continue;
            }
            // Clipped to the strip as Sutherland–Hodgman clips, from `a` towards `b`.
            let clip = |p: [f64; 2]| {
                if p[1] > top || p[1] < bottom {
                    let v = if p[1] > top { top } else { bottom };
                    [a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]), v]
                } else {
                    p
                }
            };
            let (s, e) = (clip(a), clip(b));
            if s[1] == e[1] {
                continue;
            }
            // In x order, the pieces' `dy` change sign with the direction they were traversed.
            let (l, r, w) = if s[0] <= e[0] { (s, e, sign) } else { (e, s, -sign) };
            if l[0] >= right {
                continue;
            }
            if r[0] <= col_f {
                carry -= w * (r[1] - l[1]);
                continue;
            }
            let (y_lo, y_hi) = (l[1].min(r[1]), l[1].max(r[1]));
            let y_at = |x: f64| (l[1] + (x - l[0]) / (r[0] - l[0]) * (r[1] - l[1])).clamp(y_lo, y_hi);
            let mut from = l;
            if l[0] < col_f {
                let y = y_at(col_f);
                carry -= w * (y - l[1]);
                from = [col_f, y];
            }
            // Column of each piece; a piece ending on a column boundary stays left of it.
            let mut k = from[0].floor();
            loop {
                let c = (k - col_f) as usize;
                if c >= cols {
                    break;
                }
                let to = if r[0] <= k + 1.0 { r } else { [k + 1.0, y_at(k + 1.0)] };
                let dy = to[1] - from[1];
                area[c] += w * (((from[0] - k) + (to[0] - k)) * 0.5 - 1.0) * dy;
                cover[c + 1] -= w * dy;
                touch(c, &mut touched);
                if to[0] >= r[0] {
                    break;
                }
                from = to;
                k += 1.0;
            }
        }
        touched.sort_unstable();
        let mut acc = carry;
        let mut pos = 0;
        // No edge crosses the cells between touched ones: they are wholly inside or outside.
        let full = |from: usize, to: usize, acc: f64| (from < to && acc.round().clamp(0.0, 1.0) == 1.0).then(|| (col + from, to - from));
        for &c in &touched {
            acc += cover[pos];
            cover[pos] = 0.0;
            if let Some((c, len)) = full(pos, c, acc) {
                emit(row + y, c, len, 1.0);
            }
            let v = (area[c] + acc).clamp(0.0, 1.0);
            if v != 0.0 {
                emit(row + y, col + c, 1, v);
            }
            area[c] = 0.0;
            pos = c + 1;
        }
        acc += cover[pos];
        cover[pos] = 0.0;
        if let Some((c, len)) = full(pos, cols, acc) {
            emit(row + y, c, len, 1.0);
        }
        cover[cols] = 0.0;
    }
}

/// Signed area of a closed ring, relative to its first point to keep it precise.
fn signed_area(ring: &[geo::Coord<f64>]) -> f64 {
    let Some(o) = ring.first() else { return 0.0 };
    ring.windows(2).map(|w| (w[0].x - o.x) * (w[1].y - o.y) - (w[1].x - o.x) * (w[0].y - o.y)).sum::<f64>() / 2.0
}

#[cfg(test)]
#[path = "zonal_fractional_tests.rs"]
pub(super) mod tests;

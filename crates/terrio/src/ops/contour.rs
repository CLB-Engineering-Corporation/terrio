// SPDX-FileCopyrightText: Copyright (c) 2018, Oslandia <infos at oslandia dot com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.12.2:
//     alg/marching_squares/square.h
//     alg/marching_squares/utility.h
//     alg/marching_squares/level_generator.h

//! Contour lines from a raster band. The marching-squares interpolation and nodata subdivision
//! follow GDAL 3.12's `alg/marching_squares` (MIT, Copyright 2018 Oslandia; see `NOTICE`).

use crate::pixel::Pixel;
use crate::{Error, Feature, FieldDef, FieldType, FieldValue, Geometry, GeometryType, Layer, RasterDataset, Result};
use wbvector::Coord;

/// Options for [`contour`]. Bands start at 1. Supply an interval, fixed levels, or both.
#[derive(Debug, Clone)]
pub struct ContourOptions {
    /// Band from 1; default 1.
    pub band: usize,
    /// Positive elevation interval. Levels are `offset + k * interval`.
    pub interval: Option<f64>,
    /// Offset for interval levels; default 0.
    pub offset: f64,
    /// Additional fixed elevation levels; sorted and deduplicated internally.
    pub levels: Vec<f64>,
    /// Override the dataset's nodata value.
    pub nodata: Option<f64>,
    /// Include declared nodata values as data. Non-finite samples are always excluded.
    pub ignore_nodata: bool,
    /// Put elevation in every vertex's Z coordinate.
    pub with_z: bool,
    /// Elevation field; default `ELEV`. Cannot be empty or `ID`.
    pub field_name: String,
    /// Output layer name; default `contour`.
    pub layer_name: String,
}

impl Default for ContourOptions {
    fn default() -> Self {
        Self {
            band: 1,
            interval: None,
            offset: 0.0,
            levels: Vec::new(),
            nodata: None,
            ignore_nodata: false,
            with_z: false,
            field_name: "ELEV".into(),
            layer_name: "contour".into(),
        }
    }
}

/// Extracts line strings with `ID` and elevation attributes, preserving the raster's CRS and
/// full affine geotransform. Values are interpolated between pixel centres, extending to pixel
/// edges at raster/nodata boundaries as GDAL does. Exact-level values use GDAL's 1e-6 perturbation
/// and saddle cells use its fixed connectivity. Feature ordering and line direction may differ
/// from GDAL's. Rasters and generated segments are held in memory; at most 100,000 levels are
/// allowed. Complex rasters and geolocation arrays are unsupported.
///
/// ```no_run
/// use terrio::ops::contour::{contour, ContourOptions};
/// let dem = terrio::open_raster("dem.tif")?;
/// let lines = contour(&dem, &ContourOptions { interval: Some(10.0), ..Default::default() })?;
/// terrio::write_vector(&[lines], "contours.gpkg", &Default::default())?;
/// # Ok::<(), terrio::Error>(())
/// ```
pub fn contour(ds: &RasterDataset, options: &ContourOptions) -> Result<Layer> {
    super::sample::check_raster(ds)?;
    super::sample::check_band(ds, options.band)?;
    if options.field_name.trim().is_empty() || options.field_name.eq_ignore_ascii_case("ID") {
        return Err(Error::InvalidArgument("the elevation field must be nonempty and different from ID".into()));
    }
    if options.ignore_nodata && options.nodata.is_some() {
        return Err(Error::InvalidArgument("nodata and ignore_nodata cannot be used together".into()));
    }
    if !options.offset.is_finite()
        || options.levels.iter().any(|v| !v.is_finite())
        || options.interval.is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err(Error::InvalidArgument(
            "contour levels and offset must be finite, and the interval must be positive and finite".into(),
        ));
    }
    if options.interval.is_none() && options.levels.is_empty() {
        return Err(Error::InvalidArgument("give an interval or at least one fixed contour level".into()));
    }
    let r = &ds.raster;
    let values = super::BandView::of(r, options.band - 1);
    let nodata = if options.ignore_nodata { None } else { options.nodata.or_else(|| ds.band_nodata(options.band)) };
    // GDALContourGenerateEx compares Float32 nodata at the band's stored precision.
    let nodata = nodata.map(|v| if r.data_type == crate::DataType::F32 { v as f32 as f64 } else { v });
    let grid = Grid { band: values, cols: r.cols, rows: r.rows, nodata };
    let (minimum, maximum) = if options.interval.is_some() { grid.range() } else { (f64::INFINITY, f64::NEG_INFINITY) };
    let mut levels = options.levels.clone();
    if let Some(interval) = options.interval.filter(|_| minimum < maximum) {
        let mut first = ((minimum - options.offset) / interval).ceil();
        first = ((fudge(minimum, options.offset + first * interval) - options.offset) / interval).ceil();
        let mut end = ((maximum - options.offset) / interval).floor() + 1.0;
        end = ((fudge(maximum, options.offset + end * interval) - options.offset) / interval).floor() + 1.0;
        if !first.is_finite()
            || !end.is_finite()
            || first.abs() > (1u64 << 53) as f64
            || end.abs() > (1u64 << 53) as f64
            || end - first > 100_000.0
        {
            return Err(Error::InvalidArgument("the interval and offset produce too many or unrepresentable contour levels".into()));
        }
        for i in 0..(end - first).max(0.0) as usize {
            let v = options.offset + (first + i as f64) * interval;
            if !v.is_finite() {
                return Err(Error::InvalidArgument("contour level overflow".into()));
            }
            levels.push(v);
        }
    }
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| *a == *b);
    if levels.len() > 100_000 {
        return Err(Error::InvalidArgument("at most 100000 contour levels are supported".into()));
    }
    let levels = Levels::new(levels, options.interval.filter(|_| options.levels.is_empty()));
    let bands = grid.trace(&levels, band_rows(&grid, levels.len()));
    let gt = ds.geo_transform();
    let lines = crate::par::map_range(levels.len(), |i| {
        let mut segments = Vec::with_capacity(bands.iter().map(|b| b[i].len()).sum());
        for band in &bands {
            segments.extend_from_slice(&band[i]);
        }
        let level = levels.get(i);
        let mut lines = Vec::new();
        join_segments(&segments, |line| {
            let coord = |&(x, y): &Position| {
                let (x, y) = super::apply_gt(&gt, x, y);
                if options.with_z { Coord::xyz(x, y, level) } else { Coord::xy(x, y) }
            };
            lines.push(Geometry::LineString(line.iter().map(coord).collect()));
        })?;
        Ok(lines)
    })
    .into_iter()
    .collect::<Result<Vec<Vec<Geometry>>>>()?;
    drop(bands);
    let mut out = Layer::new(options.layer_name.clone());
    out.geom_type = Some(GeometryType::LineString);
    ds.crs().apply_to_layer(&mut out);
    out.schema.add_field(FieldDef::new("ID", FieldType::Integer));
    out.schema.add_field(FieldDef::new(&options.field_name, FieldType::Float));
    out.features.reserve_exact(lines.iter().map(Vec::len).sum());
    for (i, lines) in lines.into_iter().enumerate() {
        for line in lines {
            let id = out.features.len() as i64;
            out.features.push(Feature {
                fid: id as u64 + 1,
                geometry: Some(line),
                attributes: vec![FieldValue::Integer(id), FieldValue::Float(levels.get(i))],
            });
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    v: f64,
}
type Position = (f64, f64);
type Segment = (Position, Position);

/// The class of a missing sample (see [`Levels::class`]).
const MISSING: u32 = u32::MAX;

/// Sorted, distinct contour levels between an infinite sentinel at each end.
struct Levels {
    padded: Vec<f64>,
    /// The inverse of the spacing, when the levels are evenly spaced.
    scale: Option<f64>,
}

impl Levels {
    /// `interval` is the spacing of `levels`, if they have one. It only speeds up
    /// [`Levels::class`]: a spacing the levels do not have gives the same classes, slower.
    fn new(mut levels: Vec<f64>, interval: Option<f64>) -> Self {
        levels.insert(0, f64::NEG_INFINITY);
        levels.push(f64::INFINITY);
        Self { padded: levels, scale: interval.map(|v| 1.0 / v) }
    }

    fn len(&self) -> usize {
        self.padded.len() - 2
    }

    fn get(&self, i: usize) -> f64 {
        self.padded[i + 1]
    }

    /// A likely class of `v`, at most the number of levels.
    #[inline]
    fn guess(&self, v: f64, hint: u32) -> u32 {
        let guess = match self.scale {
            Some(scale) => ((v - self.padded[1]) * scale + 1.0) as u32,
            None => hint,
        };
        guess.min(self.len() as u32)
    }

    /// The number of levels below `v` after GDAL's perturbation, so that level `i` is below `v`
    /// exactly when `i < class(v)`, or [`MISSING`] for NaN. `hint` is a likely class, used when the
    /// levels are not evenly spaced.
    ///
    /// Being below `v` is monotonic over sorted levels, so one class alone has a level below `v`
    /// before it and a level not below `v` after it. A guess is accepted only if it passes that
    /// test, and the rounding of the division therefore never changes the result.
    #[inline]
    fn class(&self, v: f64, hint: u32) -> u32 {
        if v.is_nan() {
            return MISSING;
        }
        let n = self.len() as u32;
        let guess = self.guess(v, hint);
        let below = |class: u32| is_below(self.padded[class as usize], v);
        match (below(guess), below(guess + 1)) {
            (true, false) => return guess,
            (true, true) if guess < n && !below(guess + 2) => return guess + 1,
            (false, _) if guess > 0 && below(guess - 1) => return guess - 1,
            _ => {}
        }
        self.padded[1..=n as usize].partition_point(|&l| is_below(l, v)) as u32
    }
}

#[inline]
fn is_below(level: f64, value: f64) -> bool {
    level < fudge(value, level)
}

/// A band whose missing samples (nodata, non-finite and outside the raster) read as NaN.
struct Grid<'a> {
    band: super::BandView<'a>,
    cols: usize,
    rows: usize,
    nodata: Option<f64>,
}

/// A row of samples and their classes, with a missing sample before the first and after the last.
struct Row {
    values: Vec<f64>,
    classes: Vec<u32>,
}

impl Grid<'_> {
    /// Reads a row of the raster into `out`, `cols` long.
    fn read(&self, row: usize, out: &mut [f64]) {
        fn read<T: Pixel>(src: &[T], nodata: f64, out: &mut [f64]) {
            for (o, &v) in out.iter_mut().zip(src) {
                let v = v.to_f64();
                *o = if v.is_finite() && v != nodata { v } else { f64::NAN };
            }
        }
        // No sample equals NaN.
        let nodata = self.nodata.unwrap_or(f64::NAN);
        use super::BandView as B;
        match self.band.slice(row * self.cols..(row + 1) * self.cols) {
            B::U8(v) => read(v, nodata, out),
            B::I8(v) => read(v, nodata, out),
            B::U16(v) => read(v, nodata, out),
            B::I16(v) => read(v, nodata, out),
            B::U32(v) => read(v, nodata, out),
            B::I32(v) => read(v, nodata, out),
            B::U64(v) => read(v, nodata, out),
            B::I64(v) => read(v, nodata, out),
            B::F32(v) => read(v, nodata, out),
            B::F64(v) => read(v, nodata, out),
        }
    }

    /// The least and greatest valid samples: infinite, the least above the greatest, without any.
    fn range(&self) -> (f64, f64) {
        let chunk = crate::par::chunk_len(self.rows, 16);
        let least = |a: f64, b: f64| if b < a { b } else { a };
        let greatest = |a: f64, b: f64| if b > a { b } else { a };
        let parts = crate::par::map_range_coarse(self.rows.div_ceil(chunk), |i| {
            // Eight running values each, which the compiler keeps in vector registers.
            let (mut lo, mut hi) = ([f64::INFINITY; 8], [f64::NEG_INFINITY; 8]);
            let mut row = vec![0.0; self.cols];
            for y in i * chunk..((i + 1) * chunk).min(self.rows) {
                self.read(y, &mut row);
                for values in row.chunks(8) {
                    for ((lo, hi), &v) in lo.iter_mut().zip(&mut hi).zip(values) {
                        *lo = least(*lo, v);
                        *hi = greatest(*hi, v);
                    }
                }
            }
            (lo.into_iter().fold(f64::INFINITY, least), hi.into_iter().fold(f64::NEG_INFINITY, greatest))
        });
        parts.into_iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| (least(a.0, b.0), greatest(a.1, b.1)))
    }

    /// Reads and classifies a row, which may be outside the raster.
    fn load(&self, row: Option<usize>, levels: &Levels, out: &mut Row) {
        let Some(row) = row.filter(|&y| y < self.rows) else {
            out.values.fill(f64::NAN);
            out.classes.fill(MISSING);
            return;
        };
        self.read(row, &mut out.values[1..=self.cols]);
        let mut hint = 0;
        for (class, &v) in out.classes[1..=self.cols].iter_mut().zip(&out.values[1..=self.cols]) {
            *class = levels.class(v, hint);
            if *class != MISSING {
                hint = *class;
            }
        }
    }

    /// The segments of each level in bands of `chunk` rows of squares, from the top. One after the
    /// other, the bands have a level's segments in the order of a single scan, whatever `chunk` is.
    fn trace(&self, levels: &Levels, chunk: usize) -> Vec<Vec<Vec<Segment>>> {
        if levels.len() == 0 {
            return Vec::new();
        }
        // Squares join the centres of four pixels: one more row and column than there are pixels.
        let squares = self.rows + 1;
        crate::par::map_range_coarse(squares.div_ceil(chunk), |band| {
            let mut segments = vec![Vec::new(); levels.len()];
            let row = || Row { values: vec![f64::NAN; self.cols + 2], classes: vec![MISSING; self.cols + 2] };
            let (mut above, mut below) = (row(), row());
            let start = band * chunk;
            self.load(start.checked_sub(1), levels, &mut above);
            for y in start..(start + chunk).min(squares) {
                self.load(Some(y), levels, &mut below);
                trace_row(y, &above, &below, levels, &mut segments);
                std::mem::swap(&mut above, &mut below);
            }
            segments
        })
    }
}

/// The rows of squares per band: a few bands per thread, but fewer when there are so many levels
/// that each band's list of segments per level would take much memory.
fn band_rows(grid: &Grid, levels: usize) -> usize {
    const MAX_LISTS: usize = 1 << 20;
    let squares = grid.rows + 1;
    let bands = (MAX_LISTS / levels.max(1)).max(1);
    crate::par::chunk_len(squares, (1 << 14) / (grid.cols + 1)).max(squares.div_ceil(bands))
}

fn trace_row(row: usize, above: &Row, below: &Row, levels: &Levels, segments: &mut [Vec<Segment>]) {
    let y = row as f64 - 0.5;
    let values = above.values.windows(2).zip(below.values.windows(2));
    let classes = above.classes.windows(2).zip(below.classes.windows(2));
    for (i, ((va, vb), (ca, cb))) in values.zip(classes).enumerate() {
        let classes = [ca[0], ca[1], cb[0], cb[1]];
        // No level passes between samples of one class, nor between missing samples.
        if classes[0] == classes[1] && classes[0] == classes[2] && classes[0] == classes[3] {
            continue;
        }
        let x = i as f64 - 0.5;
        let square = [
            Point { x, y, v: va[0] },
            Point { x: x + 1.0, y, v: va[1] },
            Point { x, y: y + 1.0, v: vb[0] },
            Point { x: x + 1.0, y: y + 1.0, v: vb[1] },
        ];
        if classes.contains(&MISSING) {
            split_square(square, levels, segments);
        } else {
            process_square(square, classes, false, levels, segments);
        }
    }
}

fn fudge(value: f64, level: f64) -> f64 {
    if (level - value).abs() < 1e-6 { value + 1e-6 } else { value }
}

fn midpoint(a: Point, b: Point) -> Point {
    Point {
        x: (a.x + b.x) * 0.5,
        y: (a.y + b.y) * 0.5,
        v: if a.v.is_nan() {
            b.v
        } else if b.v.is_nan() {
            a.v
        } else {
            (a.v + b.v) * 0.5
        },
    }
}

/// Traces the quarters of a square with missing samples that are next to its valid ones.
fn split_square(p: [Point; 4], levels: &Levels, segments: &mut [Vec<Segment>]) {
    let n = p.iter().filter(|p| p.v.is_nan()).count();
    let center = Point {
        x: (p[0].x + p[3].x) * 0.5,
        y: (p[0].y + p[3].y) * 0.5,
        v: [p[2], p[0], p[3], p[1]].iter().map(|p| if p.v.is_nan() { 0.0 } else { p.v }).sum::<f64>() / (4 - n) as f64,
    };
    let (top, left, bottom, right) = (midpoint(p[0], p[1]), midpoint(p[0], p[2]), midpoint(p[2], p[3]), midpoint(p[1], p[3]));
    for (corner, child) in [
        (p[0], [p[0], top, left, center]),
        (p[1], [top, p[1], center, right]),
        (p[2], [left, center, p[2], bottom]),
        (p[3], [center, right, bottom, p[3]]),
    ] {
        // A valid corner makes the midpoints next to it and the centre valid.
        if !corner.v.is_nan() {
            process_square(child, child.map(|p| levels.class(p.v, 0)), true, levels, segments);
        }
    }
}

/// Adds the segments of a square without missing samples, whose samples have the given classes.
fn process_square(p: [Point; 4], classes: [u32; 4], split: bool, levels: &Levels, segments: &mut [Vec<Segment>]) {
    let [nw, ne, sw, se] = classes;
    for i in nw.min(ne).min(sw).min(se)..nw.max(ne).max(sw).max(se) {
        // Case bits use GDAL's NW, SW, SE, NE order; p is stored as NW, NE, SW, SE.
        let bits = u8::from(i < nw) | (u8::from(i < sw) << 1) | (u8::from(i < se) << 2) | (u8::from(i < ne) << 3);
        let i = i as usize;
        let level = levels.get(i);
        let pairs: &[(usize, usize)] = match bits {
            0 | 15 => &[],
            1 => &[(3, 0)],
            2 => &[(0, 1)],
            4 => &[(1, 2)],
            8 => &[(2, 3)],
            3 => &[(3, 1)],
            6 => &[(0, 2)],
            12 => &[(1, 3)],
            9 => &[(2, 0)],
            14 => &[(0, 3)],
            13 => &[(1, 0)],
            11 => &[(2, 1)],
            7 => &[(3, 2)],
            5 | 10 => &[(0, 1), (2, 3)],
            _ => unreachable!(),
        };
        for &(a, b) in pairs {
            let a = interpolate(p, a, level, !split);
            let b = interpolate(p, b, level, !split);
            if a != b {
                segments[i].push((a, b));
            }
        }
    }
}

fn interpolate(p: [Point; 4], edge: usize, level: f64, split: bool) -> Position {
    let (mut a, mut b, horizontal) = match edge {
        0 => (p[2], p[0], false),
        1 => (p[2], p[3], true),
        2 => (p[3], p[1], false),
        _ => (p[0], p[1], true),
    };
    if split {
        let mid = midpoint(a, b);
        let (fa, fm) = (fudge(a.v, level), fudge(mid.v, level));
        if (fa < level && level < fm) || (fa > level && level > fm) {
            b = mid;
        } else {
            a = mid;
        }
    }
    let fa = fudge(a.v, level);
    let ratio = (level - fa) / (fudge(b.v, level) - fa);
    if horizontal { (a.x * (1.0 - ratio) + b.x * ratio, a.y) } else { (a.x, a.y * (1.0 - ratio) + b.y * ratio) }
}

fn key(p: Position) -> (u64, u64) {
    (if p.0 == 0.0 { 0 } else { p.0.to_bits() }, if p.1 == 0.0 { 0 } else { p.1.to_bits() })
}

/// The end of a list of segment ends.
const END: u32 = u32::MAX;

/// The segment ends at one position, a list in [`Ends::next`].
struct Vertex {
    key: (u64, u64),
    /// The first end whose segment may be unused.
    first: u32,
    last: u32,
    single: bool,
}

/// The ends of a level's segments grouped by position. End `2 * i` is the start of segment `i`, and
/// end `2 * i + 1` its other end. Most positions have one or two, but a pixel's centre that a level
/// touches can have four, and coordinates that overflow to NaN any number, hence lists through one
/// array.
struct Ends {
    vertices: Vec<Vertex>,
    /// The vertex of each end.
    vertex: Vec<u32>,
    /// The next end at the same position, in increasing order.
    next: Vec<u32>,
}

impl Ends {
    fn new(edges: &[Segment]) -> Result<Self> {
        let ends = edges.len().checked_mul(2).filter(|&n| n < END as usize);
        let ends = ends.ok_or_else(|| Error::ResourceLimit("a contour level has too many segments".into()))?;
        let mut out = Self { vertices: Vec::with_capacity(edges.len() + 1), vertex: Vec::with_capacity(ends), next: vec![END; ends] };
        // Open addressing, at most half full.
        let bits = (ends * 2).next_power_of_two().trailing_zeros().max(1);
        let mask = (1usize << bits) - 1;
        let mut table = vec![END; mask + 1];
        for (end, p) in edges.iter().flat_map(|e| [e.0, e.1]).enumerate() {
            let end = end as u32;
            let key = key(p);
            let hash = (key.0 ^ key.1.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut slot = ((hash ^ (hash >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize;
            let id = loop {
                let id = table[slot];
                if id == END {
                    table[slot] = out.vertices.len() as u32;
                    out.vertices.push(Vertex { key, first: end, last: end, single: true });
                    break table[slot];
                }
                let vertex = &mut out.vertices[id as usize];
                if vertex.key == key {
                    out.next[vertex.last as usize] = end;
                    vertex.last = end;
                    vertex.single = false;
                    break id;
                }
                slot = (slot + 1) & mask;
            };
            out.vertex.push(id);
        }
        Ok(out)
    }

    /// The first unused segment at a vertex. Segments never become unused again, so those passed
    /// over are dropped from the list.
    fn unused(&mut self, vertex: u32, used: &[bool]) -> Option<usize> {
        let first = &mut self.vertices[vertex as usize].first;
        while *first != END && used[(*first / 2) as usize] {
            *first = self.next[*first as usize];
        }
        (*first != END).then_some((*first / 2) as usize)
    }
}

/// Joins a level's segments into lines, passing each to `emit`.
fn join_segments(edges: &[Segment], mut emit: impl FnMut(&[Position])) -> Result<()> {
    let mut ends = Ends::new(edges)?;
    let mut used = vec![false; edges.len()];
    let mut line = Vec::new();
    // Open contours first, then closed rings, in the order of their first segments, so that the
    // output order is deterministic.
    for open in [true, false] {
        for (i, &(a, b)) in edges.iter().enumerate() {
            for (start, end) in [(a, 2 * i), (b, 2 * i + 1)] {
                let mut vertex = ends.vertex[end];
                if open != ends.vertices[vertex as usize].single {
                    continue;
                }
                let Some(first) = ends.unused(vertex, &used) else { continue };
                let reverse = start == edges[first].1;
                line.clear();
                line.push(start);
                let mut current = start;
                while let Some(i) = ends.unused(vertex, &used) {
                    used[i] = true;
                    (current, vertex) =
                        if current == edges[i].0 { (edges[i].1, ends.vertex[2 * i + 1]) } else { (edges[i].0, ends.vertex[2 * i]) };
                    line.push(current);
                    if current == start {
                        break;
                    }
                }
                if reverse {
                    line.reverse();
                }
                emit(&line);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

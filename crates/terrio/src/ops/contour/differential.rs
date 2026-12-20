// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Differential tests of [`contour`] (samples classified once, squares of a block traced in bands
//! of rows in parallel, their segments merged in order) against the serial tracer, every square of
//! every row in turn as [`Generator::feed`] traces it ([`SERIAL`]), bit for bit.

use super::*;
use crate::{DataType, Raster, RasterConfig};

/// [`contour`] by the serial tracer.
fn serial(ds: &RasterDataset, o: &ContourOptions) -> Result<Layer> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SERIAL.with(|s| s.set(false));
        }
    }
    let _reset = Reset;
    SERIAL.with(|s| s.set(true));
    contour(ds, o)
}

/// xorshift64*, so that failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize) % n
    }

    /// In `0..1`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

fn dataset(cols: usize, rows: usize, data_type: DataType, values: Vec<f64>, nodata: Option<f64>) -> RasterDataset {
    let cfg = RasterConfig { cols, rows, bands: 1, data_type, nodata: nodata.unwrap_or(-9999.0), ..Default::default() };
    let mut ds = RasterDataset::new(Raster::from_data(cfg, values).unwrap(), nodata.is_some());
    ds.set_geo_transform([500_000.0, 30.0, 0.25, 4_000_000.0, -0.5, -30.0]);
    ds
}

type LayerBits = Vec<(u64, Vec<u64>, Vec<Vec<[Option<u64>; 4]>>)>;

/// Every feature's id, attributes and vertices (ring by ring for polygons), as bits: NaN equals
/// itself and -0 differs from 0.
fn bits(layer: &Layer) -> LayerBits {
    let coords =
        |c: &[Coord]| c.iter().map(|c| [Some(c.x.to_bits()), Some(c.y.to_bits()), c.z.map(f64::to_bits), c.m.map(f64::to_bits)]).collect();
    let feature = |f: &Feature| {
        let attributes = f
            .attributes
            .iter()
            .map(|a| match a {
                FieldValue::Integer(v) => *v as u64,
                FieldValue::Float(v) => v.to_bits(),
                other => panic!("attribute {other:?}"),
            })
            .collect();
        let parts = match &f.geometry {
            Some(Geometry::LineString(line)) => vec![coords(line)],
            Some(Geometry::MultiPolygon(polygons)) => {
                polygons.iter().flat_map(|(exterior, holes)| std::iter::once(exterior).chain(holes)).map(|ring| coords(&ring.0)).collect()
            }
            other => panic!("geometry {other:?}"),
        };
        (f.fid, attributes, parts)
    };
    layer.features.iter().map(feature).collect()
}

/// Asserts that one thread, eight threads and the serial tracer agree, and returns the feature
/// count.
fn check(ds: &RasterDataset, o: &ContourOptions) -> usize {
    let expected = serial(ds, o);
    let one = crate::par::with_max_threads(Some(1), || contour(ds, o));
    let eight = crate::par::with_max_threads(Some(8), || contour(ds, o));
    let expected = match expected {
        Ok(v) => v,
        Err(e) => {
            assert_eq!(one.unwrap_err().to_string(), e.to_string());
            assert_eq!(eight.unwrap_err().to_string(), e.to_string());
            return 0;
        }
    };
    let (one, eight) = (one.unwrap(), eight.unwrap());
    let context = || format!("{}x{} {:?} {o:?}", ds.raster.cols, ds.raster.rows, ds.raster.data_type);
    assert!(bits(&one) == bits(&expected), "one thread: {}", context());
    assert!(bits(&eight) == bits(&expected), "eight threads: {}", context());
    for out in [&one, &eight] {
        assert_eq!((&out.name, out.geom_type), (&expected.name, expected.geom_type));
        assert_eq!(format!("{:?}", out.schema.fields()), format!("{:?}", expected.schema.fields()));
    }
    expected.features.len()
}

fn at(levels: &[f64]) -> ContourOptions {
    ContourOptions { levels: levels.to_vec(), ..Default::default() }
}

fn every(interval: f64) -> ContourOptions {
    ContourOptions { interval: Some(interval), ..Default::default() }
}

#[test]
fn tiny_flat_and_missing_grids_match_the_serial_tracer() {
    for (cols, rows) in [(1, 1), (1, 2), (2, 1), (1, 9), (9, 1), (2, 2), (5, 4)] {
        let n = cols * rows;
        for nodata in [None, Some(7.0), Some(f64::NAN)] {
            for values in [vec![7.0; n], vec![f64::NAN; n], vec![0.0; n], (0..n).map(|i| i as f64).collect()] {
                let ds = dataset(cols, rows, DataType::F64, values, nodata);
                for o in [every(1.0), every(0.3), at(&[7.0]), at(&[0.0, 2.5, 7.0]), at(&[1e9])] {
                    check(&ds, &o);
                }
            }
        }
    }
    let flat = dataset(64, 64, DataType::F32, vec![5.0; 64 * 64], None);
    assert_eq!(check(&flat, &every(1.0)), 0);
}

#[test]
fn saddles_and_plateaus_match_the_serial_tracer() {
    let grid = |f: &dyn Fn(usize, usize) -> f64| (0..24 * 24).map(|i| f(i % 24, i / 24)).collect::<Vec<_>>();
    let checkerboard = grid(&|x, y| ((x + y) % 2 * 10) as f64);
    let steps = grid(&|x, y| ((x / 4 + y / 6) % 3 * 5) as f64);
    let mut lines = 0;
    for values in [checkerboard, steps] {
        for nodata in [None, Some(5.0), Some(10.0), Some(0.0)] {
            for data_type in [DataType::U8, DataType::I16, DataType::F32, DataType::F64] {
                let ds = dataset(24, 24, data_type, values.clone(), nodata);
                for o in [every(5.0), every(1.0), at(&[5.0]), at(&[0.0, 5.0, 10.0]), at(&[2.0, 5.0, 5.0 + 5e-7, 5.0 + 1e-6])] {
                    lines += check(&ds, &ContourOptions { with_z: true, ..o });
                }
            }
        }
    }
    assert!(lines > 1000, "{lines}");
}

#[test]
fn signed_zeros_and_non_finite_samples_match_the_serial_tracer() {
    let mut rng = Rng(11);
    let mut lines = 0;
    for _ in 0..400 {
        let values = (0..81).map(|_| rng.pick(&[0.0, -0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]));
        let values = values.collect();
        let nodata = rng.pick(&[None, None, Some(-0.0), Some(0.0), Some(f64::NAN), Some(1.0)]);
        let ds = dataset(9, 9, rng.pick(&[DataType::F32, DataType::F64]), values, nodata);
        for o in [at(&[0.0]), at(&[-0.0, 0.5]), at(&[0.0, -0.0]), every(0.25)] {
            lines += check(&ds, &o);
        }
    }
    assert!(lines > 1000, "{lines}");
}

#[test]
fn random_rasters_match_the_serial_tracer() {
    use DataType::*;
    let mut rng = Rng(0x1CE_B00DA);
    let mut lines = 0;
    for _ in 0..4000 {
        let (cols, rows) = (1 + rng.below(28), 1 + rng.below(28));
        let data_type = rng.pick(&[U8, I8, U16, I16, U32, I32, U64, I64, F32, F32, F64, F64]);
        // Magnitudes whose rounding hides the 1e-6 perturbation, or overflows, included.
        let size = rng.pick(&[1.0, 10.0, 100.0, 100.0, 1e4, 1e7, 4e9, 9e9, 1e16, 1e300, 1.7e308, 1e-5, 1e-310]);
        let base = rng.pick(&[0.0, 0.0, -0.5, 1.0]) * size;
        let (fx, fy, noise) = (rng.unit(), rng.unit(), rng.pick(&[0.0, 0.05, 1.0]));
        let quantum = rng.pick(&[0.0, 0.0, 0.1, 0.25]);
        let holes = rng.pick(&[0.0, 0.0, 0.03, 0.4]);
        let nodata = rng.pick(&[None, Some(0.0), Some(-9999.0), Some(17.0)]);
        let values = (0..cols * rows).map(|i| {
            let (x, y) = ((i % cols) as f64, (i / cols) as f64);
            if rng.unit() < holes {
                return nodata.unwrap_or(f64::NAN);
            }
            let mut z = 0.5 + 0.25 * ((x * fx).sin() + (y * fy).cos()) * (1.0 - noise) + (rng.unit() - 0.5) * noise;
            if quantum > 0.0 {
                z = (z / quantum).round() * quantum;
            }
            base + z * size
        });
        let values = values.collect();
        let ds = dataset(cols, rows, data_type, values, nodata);
        let mut o = ContourOptions {
            polygons: rng.below(4) == 0,
            with_z: rng.below(4) == 0,
            ignore_nodata: rng.below(8) == 0,
            offset: rng.pick(&[0.0, 0.0, 0.37, -3.0]) * size,
            ..Default::default()
        };
        let kind = rng.below(3);
        if kind != 1 {
            o.interval = Some(size * rng.pick(&[0.1, 0.25, 0.03, 1.0 / 3.0, 0.07]));
        }
        if kind != 0 {
            // Some are samples, or near one.
            o.levels = (0..1 + rng.below(9))
                .map(|_| {
                    let sample = ds.raster.data.get_f64(rng.below(cols * rows));
                    let near = rng.pick(&[0.0, 0.0, 5e-7, -5e-7, 1e-6, -1e-6]);
                    if rng.below(2) == 0 && sample.is_finite() { sample + near } else { base + rng.unit() * size }
                })
                .collect();
        }
        lines += check(&ds, &o);
    }
    assert!(lines > 20_000, "{lines}");
}

#[test]
fn output_does_not_depend_on_the_bands_of_rows() {
    let mut rng = Rng(5);
    let (cols, rows) = (40, 33);
    let values = (0..cols * rows).map(|_| if rng.below(20) == 0 { -1.0 } else { (rng.unit() * 8.0).round() }).collect();
    let ds = dataset(cols, rows, DataType::F32, values, Some(-1.0));
    for o in [every(1.0), ContourOptions { polygons: true, ..every(1.0) }] {
        let whole = bits(&serial(&ds, &o).unwrap());
        let vertices: usize = whole.iter().map(|f| f.2.iter().map(Vec::len).sum::<usize>()).sum();
        assert!(vertices > 1000, "{vertices}");
        // The pool's size sets the rows of each band (`band_rows`).
        for threads in [1, 2, 3, 7, 33] {
            let out = crate::par::with_max_threads(Some(threads), || contour(&ds, &o)).unwrap();
            assert!(bits(&out) == whole, "{threads} threads, polygons {}", o.polygons);
        }
    }
}

/// Positions with more ends than the two of a line: four where rounding moves crossings to a pixel's
/// centre, and more where interpolating overflows to NaN.
#[test]
fn positions_shared_by_many_segments_match_the_serial_tracer() {
    let mut rng = Rng(77);
    for (samples, level, ends) in [([0.0, 5.0, 1e13, -1e13], 5.0, 4), ([1e308, 1.2e308, 1.5e308, 1.7e308], 1.3e308, 5)] {
        let mut most = 0;
        for _ in 0..300 {
            let values = (0..144).map(|_| rng.pick(&samples)).collect();
            let ds = dataset(12, 12, DataType::F64, values, rng.pick(&[None, Some(samples[0])]));
            check(&ds, &at(&[level, level + 5e-7]));
            check(&ds, &ContourOptions { polygons: true, ..at(&[level, level + 5e-7]) });
            // The segments' ends at each position, as the tracer gives them to the merger.
            let mut recorder = Recorder::<LineMerger>::new();
            let levels = [level];
            let classes = Levels::new(&levels, None);
            let valid = |v: f64| v.is_finite();
            let (mut above, mut below) = (Row::new(12), Row::new(12));
            for y in 0..=12 {
                if y < 12 {
                    below.load(crate::ops::BandView::of(&ds.raster, 0).slice(y * 12..(y + 1) * 12), &valid, &classes);
                } else {
                    below = Row::new(12);
                }
                trace_row(y, &above, &below, &levels, &mut recorder);
                std::mem::swap(&mut above, &mut below);
            }
            let mut count = std::collections::HashMap::new();
            for p in recorder.segments.iter().flat_map(|s| [s.1, s.2]) {
                *count.entry(key(p)).or_insert(0) += 1;
            }
            most = most.max(count.values().copied().max().unwrap_or(0));
        }
        assert!(most >= ends, "{samples:?} put only {most} ends at a position");
    }
}

/// The class of every value is the number of levels that the predicate of the serial tracer puts
/// below it, counted one by one, which also checks that the predicate is monotonic.
#[test]
fn level_classes_are_exact_at_rounding_boundaries() {
    let mut rng = Rng(0xC1A55);
    let (mut checked, mut inexact, mut far) = (0u64, 0u64, 0u64);
    for _ in 0..6000 {
        let interval = match rng.below(4) {
            0 => rng.pick(&[0.1, 0.3, 1.0 / 3.0, 0.7, 1.0, 2.5, 10.0, 1e-6, 5e-7, 3e-7, 2e-6, 1e-320, 5e-324, 1e-300, 1e300]),
            1 => rng.unit() * 10.0 + 1e-9,
            2 => 10f64.powf(rng.unit() * 30.0 - 15.0),
            _ => f64::from_bits(rng.next() % f64::MAX.to_bits()).max(5e-324),
        };
        let first = match rng.below(4) {
            0 => 0.0,
            1 => -(rng.unit() * 1000.0) * interval,
            // Where the spacing of doubles is near 1e-6, and where it exceeds the interval.
            2 => rng.pick(&[-1.0, 1.0]) * rng.pick(&[4.2e9, 4.3e9, 8.6e9, 1.7e10, 1e16, 1e300]),
            _ => (rng.unit() - 0.5) * 1e6,
        };
        let offset = rng.pick(&[0.0, 0.0, 0.37 * interval]);
        let k = (first / interval).round();
        let mut levels: Vec<f64> = (0..1 + rng.below(60)).map(|i| offset + (k + i as f64) * interval).filter(|v| v.is_finite()).collect();
        levels.sort_by(f64::total_cmp);
        levels.dedup_by(|a, b| *a == *b);
        if levels.is_empty() {
            continue;
        }
        let even = Levels::new(&levels, Some(interval));
        let any = Levels::new(&levels, None);
        for _ in 0..60 {
            let level = rng.pick(&levels);
            let inside = interval * rng.unit();
            let mut v = level + rng.pick(&[0.0, 0.0, 1e-6, -1e-6, 5e-7, interval * 0.5, -interval, inside]);
            for _ in 0..rng.below(4) {
                v = if rng.below(2) == 0 { v.next_up() } else { v.next_down() };
            }
            let v = match rng.below(40) {
                0 => rng.pick(&[f64::INFINITY, f64::NEG_INFINITY, f64::MAX, f64::MIN, -0.0, 5e-324, -5e-324]),
                1 => f64::from_bits(rng.next()),
                _ => v,
            };
            let hint = rng.below(levels.len() + 1) as u32;
            if v.is_nan() {
                assert_eq!((even.class(v, 0), any.class(v, hint)), (MISSING, MISSING));
                continue;
            }
            let below: Vec<bool> = levels.iter().map(|&l| l < fudge(v, l)).collect();
            let class = below.iter().filter(|&&b| b).count();
            assert!(below.is_sorted_by(|a, b| a >= b), "{v:?} {levels:?}");
            assert_eq!(levels.partition_point(|&l| l < fudge(v, l)), class);
            assert_eq!(even.class(v, 0) as usize, class, "{v:?} {levels:?}");
            assert_eq!(any.class(v, hint) as usize, class, "{v:?} {levels:?}");
            let off = (even.guess(v, 0) as i64 - class as i64).abs();
            checked += 1;
            inexact += u64::from(off > 0);
            far += u64::from(off > 1);
        }
    }
    println!("{checked} values, {inexact} wrong before the check, {far} of them by more than one");
    assert!(checked > 300_000 && inexact > 1000 && far > 0, "{checked} {inexact} {far}");
}

/// `cargo test --release -p terrio --lib -- ops::contour::tests::benchmark --ignored --nocapture`
///
/// The serial tracer against [`contour`] on one thread and on the pool (`RAYON_NUM_THREADS`), on a
/// 4096 x 4096 `Float32` terrain with 50 levels. `CONTOUR_BENCH_RUNS` sets the number of rounds.
#[test]
#[ignore = "a benchmark"]
fn benchmark() {
    let n = 4096;
    let runs: usize = std::env::var("CONTOUR_BENCH_RUNS").map_or(5, |v| v.parse().unwrap());
    for noise in [0.0, 1.0] {
        let mut rng = Rng(42);
        let mut values = Vec::with_capacity(n * n);
        for i in 0..n * n {
            let (x, y) = ((i % n) as f64 / n as f64, (i / n) as f64 / n as f64);
            let z = 250.0 + 120.0 * (x * 13.0).sin() * (y * 11.0).cos() + 40.0 * (x * 71.0 + y * 37.0).sin();
            values.push(z + 8.0 * (x * 400.0).sin() * (y * 380.0).cos() + noise * (rng.unit() - 0.5));
        }
        let ds = dataset(n, n, DataType::F32, values, Some(-9999.0));
        let o = ContourOptions { interval: Some(6.7), ..Default::default() };
        let mut times = [const { Vec::new() }; 3];
        let (mut lines, mut vertices, mut levels) = (0, 0, 0);
        for run in 0..runs {
            let mut expected = None;
            for step in 0..3 {
                let which = (run + step) % 3;
                let start = std::time::Instant::now();
                let out = match which {
                    0 => serial(&ds, &o),
                    1 => crate::par::with_max_threads(Some(1), || contour(&ds, &o)),
                    _ => contour(&ds, &o),
                }
                .unwrap();
                times[which].push(start.elapsed().as_secs_f64() * 1e3);
                let out = bits(&out);
                lines = out.len();
                vertices = out.iter().map(|f| f.2.iter().map(Vec::len).sum::<usize>()).sum();
                levels = out.iter().map(|f| f.1[1]).collect::<std::collections::HashSet<_>>().len();
                assert!(*expected.get_or_insert_with(|| out.clone()) == out);
            }
        }
        println!("noise {noise}: {levels} levels, {lines} lines, {vertices} vertices, {} threads in the pool", crate::par::threads());
        let mut serial = 0.0;
        for (name, mut t) in ["serial tracer", "one thread", "pool"].into_iter().zip(times) {
            t.sort_by(f64::total_cmp);
            let median = t[t.len() / 2];
            if serial == 0.0 {
                serial = median;
            }
            println!("  {name:14} median {median:8.1} ms, least {:8.1} ms, {:5.2}x", t[0], serial / median);
        }
    }
}

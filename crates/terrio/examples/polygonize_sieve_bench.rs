// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks [`polygonize`] and [`sieve`] on synthetic categorical rasters (a flood mask with
//! nodata islands, a speckled land-cover grid, a checkerboard where every pixel is its own region)
//! or on a file, and prints the median and fastest wall time, the fastest process CPU time
//! (robust to other load on the machine when single-threaded), the peak heap growth during the call, and a
//! digest of the output. The digest covers every output bit (polygon vertices, ring order, fids,
//! field values; sieved samples and nodata), so runs of two builds can be compared for parity.
//!
//! ```sh
//! cargo run --release -p terrio --no-default-features --features geotiff \
//!     --example polygonize_sieve_bench -- --case flood --size 4096 --threads 8
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::ops::sieve::{SieveOptions, sieve};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};
use wbvector::{FieldValue, Geometry, Layer};

/// The system allocator, tracking the bytes in use and their peak.
struct Tracking;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded to `System` unchanged; only counters are updated.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded with the caller's layout.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded with the caller's pointer and layout.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded with the caller's layout.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded with the caller's pointer, layout and size.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

struct Cli {
    case: String,
    size: usize,
    threads: Option<usize>,
    iters: usize,
    file: Option<String>,
    ops: String,
}

fn parse_args() -> Cli {
    let mut cli = Cli { case: "flood".into(), size: 4096, threads: None, iters: 3, file: None, ops: "all".into() };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    let value = |i: &mut usize| {
        *i += 1;
        args.get(*i).cloned().expect("missing value")
    };
    while i < args.len() {
        match args[i].as_str() {
            "--case" => cli.case = value(&mut i),
            "--size" => cli.size = value(&mut i).parse().expect("--size"),
            "--threads" => cli.threads = Some(value(&mut i).parse().expect("--threads")),
            "--iters" => cli.iters = value(&mut i).parse::<usize>().expect("--iters").max(1),
            "--file" => cli.file = Some(value(&mut i)),
            "--ops" => cli.ops = value(&mut i),
            other => {
                eprintln!(
                    "usage: polygonize_sieve_bench [--case flood|landcover|checker|file] [--size N] [--threads N] [--iters N] [--file PATH] [--ops LIST]"
                );
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    cli
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Smooth value noise in [0, 1): bilinear interpolation of a random lattice, a few octaves.
fn noise(w: usize, h: usize, seed: u64, cell: usize, octaves: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    let mut amp = 1.0f32;
    let mut total = 0.0f32;
    let mut cell = cell.max(2);
    for o in 0..octaves {
        let (lw, lh) = (w / cell + 2, h / cell + 2);
        let mut state = seed ^ (o as u64).wrapping_mul(0x1234_5678_9abc_def1);
        let lattice: Vec<f32> = (0..lw * lh).map(|_| (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32).collect();
        for y in 0..h {
            let fy = y as f32 / cell as f32;
            let (y0, ty) = (fy as usize, fy.fract());
            for x in 0..w {
                let fx = x as f32 / cell as f32;
                let (x0, tx) = (fx as usize, fx.fract());
                let a = lattice[y0 * lw + x0] * (1.0 - tx) + lattice[y0 * lw + x0 + 1] * tx;
                let b = lattice[(y0 + 1) * lw + x0] * (1.0 - tx) + lattice[(y0 + 1) * lw + x0 + 1] * tx;
                out[y * w + x] += amp * (a * (1.0 - ty) + b * ty);
            }
        }
        total += amp;
        amp *= 0.5;
        cell = (cell / 2).max(2);
    }
    for v in &mut out {
        *v /= total;
    }
    out
}

fn dataset(w: usize, h: usize, pixels: Vec<u8>, nodata: Option<f64>) -> RasterDataset {
    let cfg = RasterConfig { cols: w, rows: h, bands: 1, data_type: DataType::U8, nodata: nodata.unwrap_or(0.0), ..Default::default() };
    let raster = Raster::from_data_native(cfg, RasterData::U8(pixels)).expect("valid synthetic raster");
    let mut ds = RasterDataset::new(raster, nodata.is_some());
    ds.set_geo_transform([500_000.0, 30.0, 0.0, 4_000_000.0, 0.0, -30.0]);
    ds
}

/// A flood mask: wet (1) and dry (0) blobs with ragged edges, and nodata (255) islands.
fn flood(size: usize) -> RasterDataset {
    let base = noise(size, size, 0xF100D, 256, 5);
    let holes = noise(size, size, 0xD0DA7A, 64, 2);
    let mut state = 7u64;
    let pixels = base
        .iter()
        .zip(&holes)
        .map(|(&v, &m)| {
            if m > 0.86 {
                255
            } else if (splitmix64(&mut state) % 1000) < 3 {
                (v <= 0.52) as u8
            } else {
                (v > 0.52) as u8
            }
        })
        .collect();
    dataset(size, size, pixels, Some(255.0))
}

/// A land-cover-like grid of 16 classes with speckle (966 x 731 like a 90 m NLCD county clip).
fn landcover(w: usize, h: usize) -> RasterDataset {
    let base = noise(w, h, 0x1A4D, 48, 4);
    let mut state = 11u64;
    let pixels = base
        .iter()
        .map(|&v| {
            let r = splitmix64(&mut state);
            if r % 100 < 6 { (r >> 32) as u8 % 16 + 11 } else { (v * 16.0).min(15.0) as u8 + 11 }
        })
        .collect();
    dataset(w, h, pixels, Some(0.0))
}

fn checker(size: usize) -> RasterDataset {
    let pixels = (0..size * size).map(|i| ((i / size + i % size) % 2) as u8 + 1).collect();
    dataset(size, size, pixels, None)
}

/// FNV-1a over 64-bit words.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn word(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn layer_digest(l: &Layer) -> (u64, usize, usize, usize) {
    let mut d = Digest::new();
    let (mut holes, mut vertices) = (0, 0);
    for f in &l.features {
        d.word(f.fid);
        for a in &f.attributes {
            match a {
                FieldValue::Integer(i) => d.word(*i as u64),
                FieldValue::Float(x) => d.word(x.to_bits()),
                other => d.word(format!("{other:?}").len() as u64),
            }
        }
        let Some(Geometry::Polygon { exterior, interiors }) = &f.geometry else { panic!("not a polygon") };
        holes += interiors.len();
        for ring in std::iter::once(exterior).chain(interiors) {
            d.word(ring.0.len() as u64);
            vertices += ring.0.len();
            for c in &ring.0 {
                d.word(c.x.to_bits());
                d.word(c.y.to_bits());
            }
        }
    }
    (d.0, l.features.len(), holes, vertices)
}

fn raster_digest(ds: &RasterDataset) -> u64 {
    let mut d = Digest::new();
    d.word(ds.raster.data_type as u64);
    d.word(ds.nodata().map_or(u64::MAX, f64::to_bits));
    for v in ds.raster.band_to_vec_f64(0) {
        d.word(v.to_bits());
    }
    d.0
}

/// The CPU time of the process so far, in seconds (user and kernel; NaN where unknown).
#[cfg(windows)]
fn cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(process: isize, creation: *mut FileTime, exit: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime)
        -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: the pseudo-handle of the current process and four valid out-pointers.
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return f64::NAN;
    }
    let ticks = |t: &FileTime| ((t.high as u64) << 32 | t.low as u64) as f64;
    (ticks(&k) + ticks(&u)) * 1e-7
}

/// The CPU time of the process so far, in seconds (user and system; NaN where unknown).
#[cfg(not(windows))]
fn cpu_seconds() -> f64 {
    // Fields 14 and 15 of /proc/self/stat, in clock ticks (100 per second on Linux).
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let fields: Vec<&str> = s.rsplit_once(')')?.1.split_whitespace().collect();
            Some((fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?) / 100.0)
        })
        .unwrap_or(f64::NAN)
}

struct Timing {
    median_ms: f64,
    min_ms: f64,
    min_cpu_ms: f64,
    peak: usize,
}

fn measure<R>(iters: usize, mut f: impl FnMut() -> R) -> (R, Timing) {
    let mut times = Vec::new();
    let mut cpu = f64::INFINITY;
    let mut peak = 0usize;
    let mut last = None;
    for _ in 0..iters {
        drop(last.take());
        let base = CURRENT.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        let (t0, c0) = (Instant::now(), cpu_seconds());
        let r = f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        cpu = cpu.min((cpu_seconds() - c0) * 1000.0);
        peak = peak.max(PEAK.load(Ordering::Relaxed).saturating_sub(base));
        last = Some(r);
    }
    times.sort_by(f64::total_cmp);
    (last.expect("one iteration"), Timing { median_ms: times[times.len() / 2], min_ms: times[0], min_cpu_ms: cpu, peak })
}

impl std::fmt::Display for Timing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "median {:9.2} ms  min {:9.2} ms  cpu {:9.2} ms  peak {:7.1} MiB",
            self.median_ms,
            self.min_ms,
            self.min_cpu_ms,
            self.peak as f64 / 1048576.0
        )
    }
}

fn main() {
    let cli = parse_args();
    if let Some(t) = cli.threads {
        let desired = t.max(1).to_string();
        if std::env::var("RAYON_NUM_THREADS").ok().as_deref() != Some(desired.as_str()) {
            let exe = std::env::current_exe().expect("current_exe");
            let status = Command::new(exe).args(std::env::args().skip(1)).env("RAYON_NUM_THREADS", &desired).status().expect("re-exec");
            std::process::exit(status.code().unwrap_or(1));
        }
    }
    let ds = match cli.case.as_str() {
        "flood" => flood(cli.size),
        "landcover" => landcover(966, 731),
        "checker" => checker(cli.size),
        "file" => terrio::open_raster(cli.file.as_deref().expect("--file")).expect("open --file"),
        other => panic!("unknown case {other}"),
    };
    let (w, h) = (ds.raster.cols, ds.raster.rows);
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "auto".into());
    println!("case={} {w}x{h} threads={threads} iters={}", cli.case, cli.iters);
    let all = cli.ops == "all";
    let want = |op: &str| all || cli.ops.split(',').any(|o| o == op);
    for (name, eight) in [("poly4", false), ("poly8", true)] {
        if !want(name) {
            continue;
        }
        let o = PolygonizeOptions { connectedness8: eight, ..Default::default() };
        let (l, t) = measure(cli.iters, || polygonize(&ds, &o).expect("polygonize"));
        let (digest, n, holes, vertices) = layer_digest(&l);
        let per_px = t.peak as f64 / (w * h) as f64;
        println!("  {name:<7} {t} ({per_px:5.2} B/px)  features={n} holes={holes} vertices={vertices} digest={digest:016x}");
    }
    for (name, eight, threshold) in [("sieve4", false, 16usize), ("sieve8", true, 16)] {
        if !want(name) {
            continue;
        }
        let o = SieveOptions { threshold, eight_connected: eight, ..Default::default() };
        let (out, t) = measure(cli.iters, || sieve(&ds, &o).expect("sieve"));
        let per_px = t.peak as f64 / (w * h) as f64;
        println!("  {name:<7} {t} ({per_px:5.2} B/px)  digest={:016x}", raster_digest(&out));
    }
}

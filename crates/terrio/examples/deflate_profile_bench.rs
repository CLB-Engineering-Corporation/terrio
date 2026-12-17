// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//! Reproducible macro Amdahl audit benchmark for `deflate_compress` (`zlib_compress` vs
//! `zlib_compress_rows`, levels 1..7), `zlib-rs` / `flate2` level 6 baseline, and `zrip` ZSTD
//! levels 1..4 across four realistic 512x512 GeoTIFF/COG tile workloads (64 tiles each).
//!
//! No external data or GDAL required. Every compressor/level output is verified for 100%
//! lossless roundtrip parity across all 64 tiles outside the timed region. Rounds are
//! interleaved across all codecs on each workload to cancel host-load drift.
//!
//! Usage:
//!   cargo run --release -p terrio --no-default-features --features geotiff \
//!       --example deflate_profile_bench -- [--repeats 5]

#[allow(dead_code)]
#[path = "../src/deflate_compress.rs"]
mod deflate_compress;

use std::io::Write;
use std::time::Instant;

use deflate_compress::{Level, zlib_compress, zlib_compress_rows};

const TILE_W: usize = 512;
const TILE_H: usize = 512;
const GRID_X: usize = 8;
const GRID_Y: usize = 8;
const NUM_TILES: usize = GRID_X * GRID_Y;

struct Workload {
    name: &'static str,
    description: &'static str,
    row_len: usize,
    tiles: Vec<Vec<u8>>,
    total_raw_bytes: usize,
}

#[inline(always)]
fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Applies TIFF predictor 2 (horizontal differencing) or 3 (floating-point byte-plane
/// differencing) in place, matching `crates/terrio/src/drivers/gtiff_write.rs::apply_predictor`.
fn apply_predictor(buf: &mut [u8], predictor: u16, row_samples: usize, stride: usize, size: usize) {
    let row_len = row_samples * size;
    if predictor < 2 || row_len == 0 {
        return;
    }
    let mut tmp = if predictor == 3 { vec![0u8; row_len] } else { Vec::new() };
    for row in buf.chunks_exact_mut(row_len) {
        if predictor == 2 {
            match size {
                1 => {
                    for i in (stride..row_samples).rev() {
                        row[i] = row[i].wrapping_sub(row[i - stride]);
                    }
                }
                2 => {
                    for i in (stride..row_samples).rev() {
                        let cur = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                        let prev = u16::from_le_bytes([row[(i - stride) * 2], row[(i - stride) * 2 + 1]]);
                        row[i * 2..i * 2 + 2].copy_from_slice(&cur.wrapping_sub(prev).to_le_bytes());
                    }
                }
                _ => unreachable!("predictor 2 bench only uses 1- or 2-byte samples"),
            }
        } else {
            tmp.copy_from_slice(row);
            for i in 0..row_samples {
                for b in 0..size {
                    row[(size - b - 1) * row_samples + i] = tmp[size * i + b];
                }
            }
            for i in (stride..row_len).rev() {
                row[i] = row[i].wrapping_sub(row[i - stride]);
            }
        }
    }
}

/// Workload 1: Smooth noisy `f32` 3DEP-like DEM with TIFF predictor-3 applied.
/// 64 tiles x 512x512 x 4 bytes = 64 MiB.
fn build_dem_f32_p3() -> Workload {
    let row_len = TILE_W * 4;
    let mut tiles = Vec::with_capacity(NUM_TILES);
    let mut rng = 0x1357_9BDFu32;
    for ty in 0..GRID_Y {
        for tx in 0..GRID_X {
            let mut buf = vec![0u8; TILE_H * row_len];
            for y in 0..TILE_H {
                let gy = (ty * TILE_H + y) as f32;
                let ny = gy * 0.0023;
                let s1 = (ny * 1.7).sin();
                let c2 = (ny * 5.1 + 0.4).cos();
                for x in 0..TILE_W {
                    let gx = (tx * TILE_W + x) as f32;
                    let nx = gx * 0.0019;
                    let terrain = 260.0
                        + 85.0 * (nx * 1.3).sin() * s1
                        + 32.0 * (nx * 4.7 + ny * 3.1).cos()
                        + 11.5 * ((nx * 11.3).sin() + c2)
                        + 0.015 * gx
                        - 0.008 * gy;
                    let noise_u = (xorshift32(&mut rng) & 0xFFFF) as f32 * (1.0 / 65535.0) - 0.5;
                    let elev = terrain + noise_u * 0.04;
                    let off = (y * TILE_W + x) * 4;
                    buf[off..off + 4].copy_from_slice(&elev.to_le_bytes());
                }
            }
            apply_predictor(&mut buf, 3, TILE_W, 1, 4);
            tiles.push(buf);
        }
    }
    let total_raw_bytes = tiles.iter().map(Vec::len).sum();
    Workload {
        name: "dem_f32_p3",
        description: "Smooth noisy f32 DEM + predictor-3 (64 tiles, 512x512, 64 MiB)",
        row_len,
        tiles,
        total_raw_bytes,
    }
}

/// Workload 2: Sparse flood-depth `f32` DEM (~70% nodata `-9999.0` + ~30% wetted terrain),
/// TIFF predictor-3 applied. 64 tiles x 512x512 x 4 bytes = 64 MiB.
fn build_flood_sparse_f32_p3() -> (Workload, f64) {
    let row_len = TILE_W * 4;
    let mut tiles = Vec::with_capacity(NUM_TILES);
    let mut rng = 0x2468_ACE1u32;
    let mut nodata_pixels = 0usize;
    let total_pixels = NUM_TILES * TILE_W * TILE_H;
    let domain_w = (GRID_X * TILE_W) as f32;
    for ty in 0..GRID_Y {
        for tx in 0..GRID_X {
            let mut buf = vec![0u8; TILE_H * row_len];
            for y in 0..TILE_H {
                let gy = (ty * TILE_H + y) as f32;
                let center = 0.50 * domain_w + 520.0 * (gy * 0.0021).sin() + 180.0 * (gy * 0.0067).cos();
                let half_width = 610.0 + 160.0 * (gy * 0.0033 + 1.1).sin();
                for x in 0..TILE_W {
                    let gx = (tx * TILE_W + x) as f32;
                    let dist = (gx - center).abs();
                    let val = if dist < half_width {
                        let norm = 1.0 - dist / half_width;
                        let micro = (gx * 0.017).sin() * (gy * 0.019).cos() * 0.18;
                        let noise = ((xorshift32(&mut rng) & 0xFFFF) as f32 * (1.0 / 65535.0) - 0.5) * 0.02;
                        (4.8 * norm * norm + 0.35 * norm + micro + noise).max(0.01)
                    } else {
                        nodata_pixels += 1;
                        -9999.0f32
                    };
                    let off = (y * TILE_W + x) * 4;
                    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            apply_predictor(&mut buf, 3, TILE_W, 1, 4);
            tiles.push(buf);
        }
    }
    let total_raw_bytes = tiles.iter().map(Vec::len).sum();
    let nodata_pct = 100.0 * nodata_pixels as f64 / total_pixels as f64;
    (
        Workload {
            name: "flood_sparse_f32_p3",
            description: "Sparse flood-depth f32 (~70% -9999.0) + predictor-3 (64 tiles, 512x512, 64 MiB)",
            row_len,
            tiles,
            total_raw_bytes,
        },
        nodata_pct,
    )
}

/// Workload 3: 3-band pixel-interleaved `u8` aerial/imagery tile with TIFF predictor-2 applied.
/// Models NAIP-like roofs/roads/water/canopy patches with realistic edges + mild sensor grain.
/// 64 tiles x 512x512 x 3 bytes = 48 MiB.
fn build_aerial_rgb_u8_p2() -> Workload {
    let row_len = TILE_W * 3;
    let mut tiles = Vec::with_capacity(NUM_TILES);
    let mut rng = 0xCAFE_BABEu32;
    for ty in 0..GRID_Y {
        for tx in 0..GRID_X {
            let mut buf = vec![0u8; TILE_H * row_len];
            for y in 0..TILE_H {
                let gy = (ty * TILE_H + y) as i32;
                let block_y = gy / 48;
                let s_y = (gy as f32 * 0.007).sin();
                for x in 0..TILE_W {
                    let gx = (tx * TILE_W + x) as i32;
                    let block_x = gx / 64;
                    let land_type = ((block_x * 13 + block_y * 7) ^ (block_x / 3)) & 7;
                    let (br, bg, bb, noise_mask) = match land_type {
                        // Water / pond (smooth)
                        0 => (42.0, 68.0, 96.0, 1i32),
                        // Road / roof (crisp edges, very low grain)
                        1 | 2 => (168.0, 164.0, 158.0, 3i32),
                        // Field / pasture (smooth gradient + light grain)
                        3 | 4 => (116.0, 142.0, 82.0, 3i32),
                        // Forest canopy (textured)
                        _ => (64.0, 102.0, 56.0, 7i32),
                    };
                    let grad = 14.0 * ((gx as f32 * 0.005).sin() + s_y);
                    let nr = (xorshift32(&mut rng) as i32 & noise_mask) - (noise_mask / 2);
                    let ng = (xorshift32(&mut rng) as i32 & noise_mask) - (noise_mask / 2);
                    let nb = (xorshift32(&mut rng) as i32 & noise_mask) - (noise_mask / 2);
                    let off = (y * TILE_W + x) * 3;
                    buf[off] = (br + grad + nr as f32).clamp(0.0, 255.0) as u8;
                    buf[off + 1] = (bg + grad * 0.8 + ng as f32).clamp(0.0, 255.0) as u8;
                    buf[off + 2] = (bb + grad * 0.6 + nb as f32).clamp(0.0, 255.0) as u8;
                }
            }
            apply_predictor(&mut buf, 2, TILE_W * 3, 3, 1);
            tiles.push(buf);
        }
    }
    let total_raw_bytes = tiles.iter().map(Vec::len).sum();
    Workload {
        name: "aerial_rgb_u8_p2",
        description: "3-band u8 aerial RGB + predictor-2 (64 tiles, 512x512, 48 MiB)",
        row_len,
        tiles,
        total_raw_bytes,
    }
}

/// Workload 4: Categorical `u16` land-cover / zone tile with TIFF predictor-2 applied.
/// 64 tiles x 512x512 x 2 bytes = 32 MiB.
fn build_landcover_u16_p2() -> Workload {
    const CLASSES: [u16; 16] = [11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95, 111];
    let row_len = TILE_W * 2;
    let mut tiles = Vec::with_capacity(NUM_TILES);
    let mut rng = 0x9E37_79B9u32;
    let mut sites = Vec::with_capacity(240);
    for i in 0..240 {
        let sx = (xorshift32(&mut rng) % (GRID_X * TILE_W) as u32) as i32;
        let sy = (xorshift32(&mut rng) % (GRID_Y * TILE_H) as u32) as i32;
        sites.push((sx, sy, CLASSES[i % CLASSES.len()]));
    }
    for ty in 0..GRID_Y {
        for tx in 0..GRID_X {
            let mut buf = vec![0u8; TILE_H * row_len];
            let x0 = (tx * TILE_W) as i32;
            let y0 = (ty * TILE_H) as i32;
            let local: Vec<(i32, i32, u16)> =
                sites.iter().copied().filter(|&(sx, sy, _)| (sx - (x0 + 256)).abs() < 900 && (sy - (y0 + 256)).abs() < 900).collect();
            let active = if local.is_empty() { &sites } else { &local };
            for y in 0..TILE_H {
                let gy = y0 + y as i32;
                let warp_x = (18.0 * (gy as f32 * 0.014).sin()) as i32;
                for x in 0..TILE_W {
                    let gx = x0 + x as i32;
                    let warp_y = (18.0 * (gx as f32 * 0.013).cos()) as i32;
                    let wx = gx + warp_x;
                    let wy = gy + warp_y;
                    let mut best_d = i64::MAX;
                    let mut code = CLASSES[0];
                    for &(sx, sy, c) in active {
                        let dx = (wx - sx) as i64;
                        let dy = (wy - sy) as i64;
                        let d = dx * dx + dy * dy;
                        if d < best_d {
                            best_d = d;
                            code = c;
                        }
                    }
                    if ((gx + gy / 2) % 389).unsigned_abs() < 3 {
                        code = 24;
                    }
                    let off = (y * TILE_W + x) * 2;
                    buf[off..off + 2].copy_from_slice(&code.to_le_bytes());
                }
            }
            apply_predictor(&mut buf, 2, TILE_W, 1, 2);
            tiles.push(buf);
        }
    }
    let total_raw_bytes = tiles.iter().map(Vec::len).sum();
    Workload {
        name: "landcover_u16_p2",
        description: "Categorical u16 land-cover/zones + predictor-2 (64 tiles, 512x512, 32 MiB)",
        row_len,
        tiles,
        total_raw_bytes,
    }
}

#[derive(Clone, Copy)]
enum Codec {
    DeflatePlain(u32),
    DeflateRows(u32),
    ZlibRsL6,
    Flate2L6,
    Zrip(i32),
}

impl Codec {
    fn label(self) -> String {
        match self {
            Self::DeflatePlain(l) => format!("deflate_plain L{l}"),
            Self::DeflateRows(l) => format!("deflate_rows  L{l}"),
            Self::ZlibRsL6 => "zlib-rs       L6".to_string(),
            Self::Flate2L6 => "flate2(zrs)   L6".to_string(),
            Self::Zrip(l) => format!("zrip ZSTD     L{l}"),
        }
    }

    fn compress(self, tile: &[u8], row_len: usize) -> Vec<u8> {
        match self {
            Self::DeflatePlain(l) => zlib_compress(tile, Level::new(l).unwrap()),
            Self::DeflateRows(l) => zlib_compress_rows(tile, row_len, Level::new(l).unwrap()),
            Self::ZlibRsL6 => zlib_rs_compress_l6(tile),
            Self::Flate2L6 => flate2_compress_l6(tile),
            Self::Zrip(l) => zrip::compress(tile, l).expect("zrip compress"),
        }
    }

    fn verify(self, tiles: &[Vec<u8>], compressed: &[Vec<u8>], label: &str) {
        match self {
            Self::Zrip(_) => verify_zstd_roundtrip(tiles, compressed, label),
            _ => verify_zlib_roundtrip(tiles, compressed, label),
        }
    }
}

fn verify_zlib_roundtrip(tiles: &[Vec<u8>], compressed: &[Vec<u8>], label: &str) {
    let mut scratch = vec![0u8; tiles[0].len() + 1];
    for (idx, (raw, comp)) in tiles.iter().zip(compressed.iter()).enumerate() {
        let (dec, rc) = zlib_rs::decompress_slice(&mut scratch, comp, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok, "{label}: zlib inflate failed on tile {idx}");
        assert_eq!(dec, raw.as_slice(), "{label}: zlib roundtrip byte mismatch on tile {idx}");
    }
}

fn verify_zstd_roundtrip(tiles: &[Vec<u8>], compressed: &[Vec<u8>], label: &str) {
    for (idx, (raw, comp)) in tiles.iter().zip(compressed.iter()).enumerate() {
        let dec = zrip::decompress_with_limit(comp, raw.len() + 64)
            .unwrap_or_else(|e| panic!("{label}: zrip decompress failed on tile {idx}: {e}"));
        assert_eq!(dec, *raw, "{label}: zrip roundtrip byte mismatch on tile {idx}");
    }
}

fn zlib_rs_compress_l6(tile: &[u8]) -> Vec<u8> {
    let bound = zlib_rs::compress_bound(tile.len());
    let mut out = vec![0u8; bound];
    let (used, rc) = zlib_rs::compress_slice(&mut out, tile, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok, "zlib_rs::compress_slice failed");
    let len = used.len();
    out.truncate(len);
    out
}

fn flate2_compress_l6(tile: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::with_capacity(tile.len() / 2), flate2::Compression::new(6));
    enc.write_all(tile).expect("flate2 write");
    enc.finish().expect("flate2 finish")
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

fn min_val(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let repeats = args.windows(2).find(|w| w[0] == "--repeats").and_then(|w| w[1].parse::<usize>().ok()).unwrap_or(5).max(1);

    let w1 = build_dem_f32_p3();
    let (w2, nodata_pct) = build_flood_sparse_f32_p3();
    let w3 = build_aerial_rgb_u8_p2();
    let w4 = build_landcover_u16_p2();

    let codecs = [
        Codec::DeflatePlain(1),
        Codec::DeflatePlain(2),
        Codec::DeflatePlain(3),
        Codec::DeflatePlain(4),
        Codec::DeflatePlain(5),
        Codec::DeflatePlain(6),
        Codec::DeflatePlain(7),
        Codec::DeflateRows(1),
        Codec::DeflateRows(2),
        Codec::DeflateRows(3),
        Codec::DeflateRows(4),
        Codec::DeflateRows(5),
        Codec::DeflateRows(6),
        Codec::DeflateRows(7),
        Codec::ZlibRsL6,
        Codec::Flate2L6,
        Codec::Zrip(1),
        Codec::Zrip(2),
        Codec::Zrip(3),
        Codec::Zrip(4),
    ];

    println!("=== Terrio DEFLATE & zrip ZSTD Macro Amdahl Audit Benchmark ===");
    println!("Tile grid: {GRID_X}x{GRID_Y} ({NUM_TILES} tiles of {TILE_W}x{TILE_H}), interleaved rounds={repeats}, single-threaded");
    println!("Workload 2 actual nodata fraction: {nodata_pct:.2}%");
    println!();

    for w in [&w1, &w2, &w3, &w4] {
        println!("## {} — {} (raw={} bytes, row_len={})", w.name, w.description, w.total_raw_bytes, w.row_len);

        // Warmup + exact byte count + 100% lossless roundtrip verification across all 64 tiles.
        let mut comp_bytes = vec![0usize; codecs.len()];
        for (ci, &codec) in codecs.iter().enumerate() {
            let label = codec.label();
            let outputs: Vec<Vec<u8>> = w.tiles.iter().map(|t| codec.compress(t, w.row_len)).collect();
            comp_bytes[ci] = outputs.iter().map(Vec::len).sum();
            codec.verify(&w.tiles, &outputs, &format!("{}/{label}", w.name));
        }

        // Interleaved timed rounds so all codecs experience matched host conditions.
        let mut samples_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(repeats); codecs.len()];
        for round in 0..repeats {
            // Reverse order on odd rounds to eliminate any systematic thermal ramp bias.
            let order: Vec<usize> = if round % 2 == 0 { (0..codecs.len()).collect() } else { (0..codecs.len()).rev().collect() };
            for ci in order {
                let codec = codecs[ci];
                let start = Instant::now();
                let mut sum = 0usize;
                for tile in &w.tiles {
                    let out = codec.compress(tile, w.row_len);
                    sum = sum.wrapping_add(out.len());
                    std::hint::black_box(&out);
                }
                std::hint::black_box(sum);
                samples_ms[ci].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }

        println!(
            "| {:<24} | {:>10} | {:>10} | {:>10} | {:>13} | {:>7} | {:>7} |",
            "Codec / Level", "Median ms", "Min ms", "MB/s(med)", "Bytes", "Ratio", "% Raw"
        );
        println!("|{:-<26}|{:-<12}|{:-<12}|{:-<12}|{:-<15}|{:-<9}|{:-<9}|", "", "", "", "", "", "", "");

        for (ci, &codec) in codecs.iter().enumerate() {
            let med = median(&samples_ms[ci]);
            let min = min_val(&samples_ms[ci]);
            let mb_s = (w.total_raw_bytes as f64 / 1_000_000.0) / (med / 1000.0);
            let bytes = comp_bytes[ci];
            let ratio_x = w.total_raw_bytes as f64 / bytes as f64;
            let pct = 100.0 * bytes as f64 / w.total_raw_bytes as f64;
            println!(
                "| {:<24} | {:>10.2} | {:>10.2} | {:>10.2} | {:>13} | {:>6.2}x | {:>6.2}% |",
                codec.label(),
                med,
                min,
                mb_s,
                bytes,
                ratio_x,
                pct
            );
        }

        let idx = |name: &str| codecs.iter().position(|c| c.label() == name).unwrap();
        let paired_ratio = |a: usize, b: usize| -> f64 {
            let ratios: Vec<f64> = (0..repeats).map(|r| samples_ms[a][r] / samples_ms[b][r]).collect();
            median(&ratios)
        };

        let i_p5 = idx("deflate_plain L5");
        let i_p6 = idx("deflate_plain L6");
        let i_r6 = idx("deflate_rows  L6");
        let i_zrs6 = idx("zlib-rs       L6");
        let i_z3 = idx("zrip ZSTD     L3");
        let i_z4 = idx("zrip ZSTD     L4");

        println!(
            "  Paired median ratios: rows_L6/plain_L6 time {:.3}x ({:+.2}%), size {:+.3}% | plain_L6 vs zlib-rs_L6: speed {:.2}x, size {:+.3}%",
            paired_ratio(i_r6, i_p6),
            100.0 * (paired_ratio(i_r6, i_p6) - 1.0),
            100.0 * (comp_bytes[i_r6] as f64 / comp_bytes[i_p6] as f64 - 1.0),
            paired_ratio(i_zrs6, i_p6),
            100.0 * (comp_bytes[i_p6] as f64 / comp_bytes[i_zrs6] as f64 - 1.0),
        );
        println!(
            "                        plain_L5 vs plain_L6: speed {:.2}x, size {:+.3}% | zrip L4/L3: time {:.2}x, size {:+.3}%",
            paired_ratio(i_p6, i_p5),
            100.0 * (comp_bytes[i_p5] as f64 / comp_bytes[i_p6] as f64 - 1.0),
            paired_ratio(i_z4, i_z3),
            100.0 * (comp_bytes[i_z4] as f64 / comp_bytes[i_z3] as f64 - 1.0),
        );
        println!();
    }
}

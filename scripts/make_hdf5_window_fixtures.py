"""Writes the HDF5 files of `crates/terrio/tests/data/hdf5_window`, which
`crates/terrio/tests/hdf5_window.rs` reads by window and whole and compares bit for bit.

Usage:
    python scripts/make_hdf5_window_fixtures.py [--bench PATH]

Needs numpy and h5py. Object timestamps are not recorded, so the files depend only on this
script and the library versions. `north_up` is a `(band, y, x)` float32 cube chunked and
compressed with the shuffle and deflate filters; `int16_fill` holds big-endian int16 with a
fill value and `_FillValue`; `fill_chunks` writes only one of its chunks (the others read as the
fill value); `cube4d` is a four-dimensional float64 cube; `contiguous` holds an unchunked,
uncompressed uint16 cube and, in a group, a chunked two-dimensional int32 dataset; `userblock`
has a 512-byte user block before its superblock; `half` holds 16-bit floats, which are read whole.
With `--bench PATH`, writes the cube the window read is benchmarked on: `(50, 1024, 1024)` float32
of smooth fields, chunked `(1, 128, 128)`, shuffle and deflate.
"""

import argparse
import pathlib

import h5py
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/terrio/tests/data/hdf5_window"


def pattern(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (rng.standard_normal(shape) * 100).astype(dtype)
    info = np.iinfo(np.dtype(dtype))
    return rng.integers(max(info.min, -1000), min(info.max, 1000), shape).astype(dtype)


def create(f, name, data, fill=None, **kw):
    if fill is not None:
        kw["fillvalue"] = fill
    d = f.create_dataset(name, shape=data.shape, dtype=data.dtype, track_times=False, **kw)
    if fill is not None:
        d.attrs["_FillValue"] = np.array(fill, dtype=data.dtype)
    return d


def compressed(chunks):
    return dict(chunks=chunks, compression="gzip", compression_opts=4, shuffle=True)


def write_bench(path):
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "v", shape=(50, 1024, 1024), dtype="f4", fillvalue=-9999.0, track_times=False, **compressed((1, 128, 128))
        )
        yy, xx = np.meshgrid(np.linspace(0, 8, 1024), np.linspace(0, 8, 1024), indexing="ij")
        for t in range(50):
            d[t] = (np.sin(yy + t / 7) * np.cos(xx - t / 11) * 50 + 20).astype("f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench")
    args = parser.parse_args()
    if args.bench:
        write_bench(args.bench)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT / "north_up.h5", "w") as f:
        d = create(f, "v", pattern((5, 37, 53), "f4", 7), fill=-9999.0, **compressed((1, 16, 20)))
        d[...] = pattern((5, 37, 53), "f4", 7)
        d.attrs["units"] = "m"
    with h5py.File(OUT / "int16_fill.h5", "w") as f:
        data = pattern((4, 37, 53), ">i2", 8)
        data[:, 3, 5:9] = -32768
        d = create(f, "v", data, fill=np.int16(-32768), **compressed((1, 10, 16)))
        d[...] = data
    with h5py.File(OUT / "fill_chunks.h5", "w") as f:
        data = pattern((3, 40, 48), "f4", 9)
        d = create(f, "v", data, fill=np.float32(-1.0), **compressed((1, 16, 16)))
        # Only the first band's top-left chunk is written: the others are never allocated.
        d[0, :16, :16] = data[0, :16, :16]
    with h5py.File(OUT / "cube4d.h5", "w") as f:
        data = pattern((2, 3, 33, 41), "f8", 10)
        create(f, "v", data, **compressed((1, 1, 8, 16)))[...] = data
    with h5py.File(OUT / "contiguous.h5", "w") as f:
        a = pattern((3, 30, 36), "u2", 11)
        create(f, "a", a)[...] = a
        b = pattern((30, 36), "i4", 12)
        create(f.create_group("grp"), "b", b, chunks=(7, 10))[...] = b
    with h5py.File(OUT / "userblock.h5", "w", userblock_size=512) as f:
        data = pattern((2, 21, 19), "f4", 13)
        create(f, "v", data, **compressed((1, 8, 8)))[...] = data
    with h5py.File(OUT / "half.h5", "w") as f:
        data = pattern((2, 12, 10), "f2", 14)
        create(f, "v", data, chunks=(1, 4, 5))[...] = data


if __name__ == "__main__":
    main()

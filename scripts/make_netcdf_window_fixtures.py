"""Writes the netCDF-4 cubes of `crates/terrio/tests/data/netcdf_window`, which
`crates/terrio/tests/netcdf_window.rs` reads by window and whole and compares bit for bit.

Usage:
    python scripts/make_netcdf_window_fixtures.py [--bench PATH]

Needs numpy and netCDF4. Every variable is chunked and compressed with the shuffle and deflate
filters. `north_up` and `south_up` are `(time, y, x)` cubes (float32 and int16, whose latitudes run
north to south and south to north, `south_up` with `_FillValue` and `valid_range`), `fill_chunks`
writes only some of its chunks (the others read as the fill value), `cube4d` is `(time, level, y,
x)`, and `unsigned` holds `_Unsigned` bytes, and `classic_cdf1`, `classic_cdf2` and `classic_cdf5` are
unchunked classic files. With `--bench PATH`, writes the 50-timestep cube the
window read is benchmarked on: `(time=50, y=1024, x=1024)` float32 of smooth fields, chunked `(1, 128, 128)`.
"""

import argparse
import pathlib

import netCDF4
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/terrio/tests/data/netcdf_window"


def dataset(path, ny, nx, lat_descending, fmt="NETCDF4"):
    ds = netCDF4.Dataset(path, "w", format=fmt)
    ds.createDimension("y", ny)
    ds.createDimension("x", nx)
    lat = ds.createVariable("lat", "f8", ("y",))
    lon = ds.createVariable("lon", "f8", ("x",))
    lat.units, lat.standard_name = "degrees_north", "latitude"
    lon.units, lon.standard_name = "degrees_east", "longitude"
    ys = 45.0 - 0.01 * (np.arange(ny) + 0.5)
    lat[:] = ys if lat_descending else ys[::-1]
    lon[:] = -100.0 + 0.01 * (np.arange(nx) + 0.5)
    return ds


def pattern(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (rng.standard_normal(shape) * 100).astype(dtype)
    return rng.integers(-1000, 1000, shape).astype(dtype)


def write(path, dims, shape, dtype, chunks, lat_descending, fill=None, valid=None, partial=False):
    ds = dataset(path, shape[-2], shape[-1], lat_descending)
    names = []
    for i, n in enumerate(shape[:-2]):
        names.append(f"d{i}")
        ds.createDimension(names[-1], n)
    kw = dict(zlib=True, shuffle=True, complevel=4, chunksizes=chunks)
    if fill is not None:
        kw["fill_value"] = fill
    v = ds.createVariable("v", dtype, (*names, "y", "x"), **kw)
    if valid is not None:
        v.valid_range = np.array(valid, dtype=dtype)
    data = pattern(shape, dtype, 7)
    if partial:
        # Only the first timestep's top-left chunks are written: the rest are fill chunks.
        v[(0,) * len(names) + (slice(0, chunks[-2]), slice(0, chunks[-1]))] = data[(0,) * len(names) + (slice(0, chunks[-2]), slice(0, chunks[-1]))]
    else:
        v[:] = data
    ds.close()


def write_bench(path):
    ny = nx = 1024
    ds = dataset(path, ny, nx, True)
    ds.createDimension("time", 50)
    v = ds.createVariable("v", "f4", ("time", "y", "x"), zlib=True, shuffle=True, complevel=4, chunksizes=(1, 128, 128), fill_value=-9999.0)
    yy, xx = np.meshgrid(np.linspace(0, 8, ny), np.linspace(0, 8, nx), indexing="ij")
    for t in range(50):
        v[t] = (np.sin(yy + t / 7) * np.cos(xx - t / 11) * 50 + 20).astype("f4")
    ds.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench")
    args = parser.parse_args()
    if args.bench:
        write_bench(args.bench)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "north_up.nc", 3, (5, 37, 53), "f4", (1, 16, 20), True, fill=-9999.0)
    write(OUT / "south_up.nc", 3, (4, 37, 53), "i2", (1, 10, 16), False, fill=-32768, valid=(-900, 900))
    write(OUT / "fill_chunks.nc", 3, (3, 40, 48), "f4", (1, 16, 16), True, fill=-1.0, partial=True)
    write(OUT / "cube4d.nc", 4, (2, 3, 33, 41), "f8", (1, 1, 8, 16), True)
    write(OUT / "unsigned.nc", 3, (2, 20, 24), "i1", (1, 8, 8), True, fill=-1)
    ds = netCDF4.Dataset(OUT / "unsigned.nc", "a")
    ds["v"].setncattr("_Unsigned", "true")
    ds.close()
    # Classic files (CDF-1, CDF-2, CDF-5): unchunked, read by window all the same.
    for name, fmt in [("classic_cdf1", "NETCDF3_CLASSIC"), ("classic_cdf2", "NETCDF3_64BIT_OFFSET"), ("classic_cdf5", "NETCDF3_64BIT_DATA")]:
        ds = dataset(OUT / f"{name}.nc", 30, 36, True, fmt)
        ds.createDimension("t", 3)
        v = ds.createVariable("v", "i2", ("t", "y", "x"), fill_value=-32768)
        v[:] = pattern((3, 30, 36), "i2", 11)
        ds.close()


if __name__ == "__main__":
    main()

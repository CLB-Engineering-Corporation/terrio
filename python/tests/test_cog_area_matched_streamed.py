# SPDX-FileCopyrightText: Copyright (c) 2026 William M. Katzenmeyer, P.E., C.F.M. / CLB Engineering
# SPDX-License-Identifier: MIT
"""CLB fork: `Raster.write(driver="COG", overview_resampling="area_matched")` of a raster opened
lazily from a GeoTIFF is written in strips, in memory bounded by its width, to the file (and with
the report) the write of the raster read whole gives. `TERRIO_AREA_MATCHED_STREAM=NO` writes it
whole, as before."""

import numpy as np
import pytest

import terrio

COG = dict(
    driver="COG",
    compress="DEFLATE",
    tile_size=256,
    overviews=[2, 4, 8, 16, 32, 64],
    overview_resampling="area_matched",
)


def _depth(width, height, seed):
    """A ragged Float32 wet extent with NaN, -9999 and repeated depths (ties)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    v = np.sin(x * 0.021) + np.cos(y * 0.017) + rng.random((height, width)) / 3
    a = np.where(v > 0.55, v * 3, np.nan).astype("float32")
    a[(rng.random((height, width)) < 0.2) & np.isnan(a)] = -9999.0
    a[rng.random((height, width)) < 0.15] = 2.5
    return a


@pytest.fixture
def source(tmp_path):
    def make(width, height, seed=1, **write):
        r = terrio.Raster.from_array(
            _depth(width, height, seed),
            transform=(-10_000_000.0, 4.77, 0.0, 3_500_000.0, 0.0, -4.77),
            crs="EPSG:3857",
            nodata=-9999.0,
        )
        path = tmp_path / f"source-{width}x{height}-{seed}.tif"
        r.write(str(path), compress="DEFLATE", **write)
        return path

    return make


@pytest.mark.parametrize(
    "size,write", [((1200, 900), {}), ((1033, 777), {"tile_size": 256}), ((700, 530), {})]
)
def test_streamed_area_matched_cog_is_the_whole_write(tmp_path, monkeypatch, source, size, write):
    path = source(*size, **write)
    streamed = terrio.open_raster(str(path), lazy=True).write(str(tmp_path / "streamed.tif"), **COG)
    monkeypatch.setenv("TERRIO_AREA_MATCHED_STREAM", "NO")
    whole = terrio.open_raster(str(path), lazy=True).write(str(tmp_path / "whole.tif"), **COG)
    assert streamed == whole
    assert streamed["base_valid_pixels"][0] > 0
    assert (tmp_path / "streamed.tif").read_bytes() == (tmp_path / "whole.tif").read_bytes()
    valid, errors, warnings = terrio.validate_cog(str(tmp_path / "streamed.tif"))
    assert valid, (errors, warnings)


def test_calc_output_streams_to_an_area_matched_cog(tmp_path, monkeypatch, source):
    """The parent-depth-display chain: a calc to a GeoTIFF, its lazy result written as the COG."""
    path = source(1500, 1100)
    clean = terrio.calc(
        "where(isfinite(A) & (A >= 0.5), A, -9999)",
        str(tmp_path / "cutoff.tif"),
        A=str(path),
        type="Float32",
        nodata=-9999.0,
        compress="DEFLATE",
    )
    assert clean.is_lazy
    report = clean.write(str(tmp_path / "streamed.tif"), **COG)
    monkeypatch.setenv("TERRIO_AREA_MATCHED_STREAM", "NO")
    assert (
        terrio.open_raster(str(tmp_path / "cutoff.tif"), lazy=True).write(
            str(tmp_path / "whole.tif"), **COG
        )
        == report
    )
    assert (tmp_path / "streamed.tif").read_bytes() == (tmp_path / "whole.tif").read_bytes()

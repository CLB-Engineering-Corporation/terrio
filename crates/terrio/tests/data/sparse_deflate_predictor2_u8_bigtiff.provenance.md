# Provenance: sparse_deflate_predictor2_u8_bigtiff.tif

Generated locally with rasterio 1.4 on GDAL 3.10.3 (CLB fork); not downloaded. The profile is the
clb-fim-webmap hillshade intermediate (`pipeline/raster_tiles.py:_intermediate_profile` for
`uint8`): a tiled BigTIFF, DEFLATE with horizontal differencing (`PREDICTOR=2`), nodata 0,
`SPARSE_OK=TRUE`, written in 512 x 512 windows of which half are never written. GDAL leaves the
tiles of those windows empty (offset and byte count 0): 10 of the 20 256 x 256 tiles.

GDAL decodes 1100 x 900 samples: 400312 nonzero, summing to 51087133, and
`sum(value * (index % 65521 + 1))` over the row-major samples is 1667346607976.

```python
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

w, h = 1100, 900
profile = {
    "driver": "GTiff", "width": w, "height": h, "count": 1, "dtype": "uint8", "nodata": 0,
    "crs": "EPSG:3857", "transform": from_origin(-10_050_000.0, 3_550_000.0, 9.554628535647032, 9.554628535647032),
    "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "DEFLATE", "predictor": 2,
    "SPARSE_OK": "TRUE", "BIGTIFF": "YES",
}
yy, xx = np.mgrid[0:h, 0:w]
shade = (128 + 90 * np.sin(xx / 37.0) * np.cos(yy / 23.0)).astype("uint8")
shade[shade == 0] = 1
with rasterio.open(sys.argv[1], "w", **profile) as dst:
    for r in range(0, h, 512):
        for c in range(0, w, 512):
            if (r // 512 + c // 512) % 2 == 1:
                continue
            ww, hh = min(512, w - c), min(512, h - r)
            v = shade[r:r + hh, c:c + ww].copy()
            v[: hh // 5] = 0
            dst.write(v, 1, window=Window(c, r, ww, hh))
```

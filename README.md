# eetool

Google Earth Engine data as numpy arrays on the pixel grid of your own raster
or vector file. Every function returns a `RasterResult` whose `.data` is
**`(time, height, width, channel)`**, or writes GeoTIFF(s) with `path_out`.

```bash
pip install --upgrade --force-reinstall git+https://github.com/vudongpham/eetool.git
```

```python
import eetool
eetool.initialize(project="my-gcp-project")
```

## Shared arguments

All `ee_get_*` functions take these.

| Argument | Default | Meaning |
|---|---|---|
| `reference` | required | Output grid: raster (`.tif`), vector (`.gpkg`, `.shp`, ...), GeoDataFrame or `eetool.Grid` |
| `start_date`, `end_date` | required | `"20250101"` or `"2025-01-01"`, both included |
| `res` | `None` | Pixel size in CRS units; `None` = 30 (Landsat/S2), 10 (S1, embedding) |
| `resample` | `None` | How source pixels are warped to the grid: `None` (nearest), `"bilinear"`, `"bicubic"`, or `"average"` = mean of all valid source pixels in each output pixel (best when `res` is coarser than the data). Any but `None` makes embedding vectors slightly shorter than unit length |
| `path_out` | `None` | `None` = return a `RasterResult`; a path = write GeoTIFF(s), return path(s) |
| `layout` | `"stack"` | With `path_out`, see below |
| `tile_size` | `None` | Pixels per tile side per request; `None` = auto (256, smaller when there are many bands, so a request stays under the Earth Engine limit; above 500 bands a tile takes several requests). A tile that is still too large is split automatically |
| `n_workers` | `4` | Tiles requested in parallel (Earth Engine allows 40 requests per project) |
| `max_retries` | `5` | Retries per tile |
| `showProgress` | `False` | Print grid size, scene counts and a progress bar |

`layout` (with `path_out="te.tif"`):

| `layout` | Files | Bands per file |
|---|---|---|
| `"stack"` | `te.tif` | time × channel (`red_2025-01-01`, `nir_2025-01-01`, ...) |
| `"per_time"` | `te_2025-01-01.tif`, `te_2025-01-31.tif`, ... | channel |
| `"per_band"` | `te_red.tif`, `te_nir.tif`, ... | time |

```python
paths = eetool.ee_get_landsat_s2_te("ref.gpkg", "2025-01-01", "2025-12-31", time_step=30,
                                    sensors=["S2"], path_out="te.tif", layout="per_band")
```

## `ee_get_landsat_s2_te`

Landsat / Sentinel-2 composite every `time_step` days. Output: int16, reflectance × 10000.

| Data | Earth Engine collection |
|---|---|
| `"L4"` | [`LANDSAT/LT04/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT04_C02_T1_L2) |
| `"L5"` | [`LANDSAT/LT05/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT05_C02_T1_L2) |
| `"L7"` | [`LANDSAT/LE07/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LE07_C02_T1_L2) |
| `"L8"` | [`LANDSAT/LC08/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2) |
| `"L9"` | [`LANDSAT/LC09/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2) |
| `"S2"`, `"S2A"`, ... | [`COPERNICUS/S2_SR_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) |
| S2 cloud mask | [`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED) |
| `"L8"`, `"L9"` with `use_harmonized_landsat_s2=True` | [`NASA/HLS/HLSL30/v002`](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002) |
| `"S2"`, ... with `use_harmonized_landsat_s2=True` | [`NASA/HLS/HLSS30/v002`](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002) |

| Argument | Default | Meaning |
|---|---|---|
| `time_step` | `7` | Days per step; the last step stops at `end_date`. Days left over only because of a leap year join the last step, so `5` gives 73 steps every year |
| `sensors` | `("L4", "L5", "L7", "L8", "L9")` | Any of `"L4"`, `"L5"`, `"L7"`, `"L8"`, `"L9"`, `"S2"`, `"S2A"`, `"S2B"`, `"S2C"` |
| `bands` | all | S2 only: `blue green red re1 re2 re3 bnir nir swir1 swir2`; with Landsat: `blue green red nir swir1 swir2` |
| `reducer` | `"mean"` | `"mean"`, `"median"`, `"min"`, `"max"` |
| `NoDataOut` | `-9999` | NoData value (int16) |
| `max_scene_cloud` | `None` | Skip scenes with more cloud cover (%) |
| `s2_cs_threshold` | `0.6` | Sentinel-2 Cloud Score+ threshold (higher = stricter) |
| `s2_nir` | `"B8A"` | Landsat + S2 mixed: S2 band used as `nir` (`"B8A"` or `"B8"`) |
| `mask_snow` | `True` | Also mask snow/ice |
| `use_harmonized_landsat_s2` | `False` | Use NASA HLS v2.0 (`"L8"`, `"L9"`, S2 only; default sensors `("L8", "L9", "S2")`) |

```python
te = eetool.ee_get_landsat_s2_te("ref.gpkg", "2025-01-01", "2025-12-31", time_step=30,
                                 sensors=["S2"], bands=["red", "nir"])
te.shape    # (13, H, W, 2)
```

## `ee_get_landsat_s2_raw`

Every Landsat / Sentinel-2 scene on its own, with its date and sensor. Same collections, scaling,
masking and arguments as `ee_get_landsat_s2_te`, except `time_step` and `reducer`.
Output: int16, reflectance × 10000.

```python
raw = eetool.ee_get_landsat_s2_raw("ref.tif", "2017-01-01", "2017-12-31",
                                   sensors=["L8", "S2"], use_harmonized_landsat_s2=True)
raw.data      # (n_images, H, W, n_bands)
raw.dates     # ['20170105', '20170105', '20170114', ...]
raw.sensors   # ['L8', 'L8', 'L8', ..., 'S2A', ...]
raw.times     # ['20170105_L8_T10SFH', '20170105_L8_T10SFG', ...]: date_sensor_tile
```

- Images are in order of acquisition. No scene is merged or dropped: two scenes of one overpass are
  two images with the same date and sensor, and a fully cloudy scene is all NoData.
- The number of images differs between areas and periods.
- `tile` is the MGRS tile (Sentinel-2, HLS) or the WRS path and row (Landsat, `044034`).

| `layout` | Files | Band names |
|---|---|---|
| `"stack"` | `raw.tif` | `red_20170105_L8_T10SFH`, `nir_20170105_L8_T10SFH`, ... |
| `"per_band"` | `raw_red.tif`, `raw_nir.tif`, ... | `20170105_L8_T10SFH`, ... |
| `"per_time"` | `raw_20170105_L8_T10SFH.tif`, ... | `red`, `nir`, ... |

### Read dates and sensors with rasterio

Every file stores them as JSON lists in the tags `eetool_dates` and `eetool_sensors`, in image order.

`layout="per_band"`: one raster band per image, so `dates[i]` and `sensors[i]` belong to `nir[i]`.

```python
import json
import numpy as np
import rasterio

with rasterio.open("raw_nir.tif") as src:
    nir = src.read()                                             # (n_images, H, W)
    dates = np.array(json.loads(src.tags()["eetool_dates"]))     # ['20170105', ...]
    sensors = np.array(json.loads(src.tags()["eetool_sensors"])) # ['L8', ...]
    nodata = src.nodata

s2a = nir[sensors == "S2A"]                                      # images of one sensor
june = nir[(dates >= "20170601") & (dates <= "20170630")]        # images of one month
has_data = (nir != nodata).any(axis=(1, 2))                      # drop fully masked images
nir, dates, sensors = nir[has_data], dates[has_data], sensors[has_data]
```

Read a few images only (rasterio counts bands from 1):

```python
with rasterio.open("raw_nir.tif") as src:
    sensors = np.array(json.loads(src.tags()["eetool_sensors"]))
    l8 = src.read((np.flatnonzero(sensors == "L8") + 1).tolist())
```

`layout="stack"`: the bands of image 0, then the bands of image 1, ...

```python
with rasterio.open("raw.tif") as src:
    tags = src.tags()
    dates = np.array(json.loads(tags["eetool_dates"]))
    sensors = np.array(json.loads(tags["eetool_sensors"]))
    channels = json.loads(tags["eetool_channels"])               # ['blue', 'green', ...]
    data = src.read().reshape(len(dates), len(channels), src.height, src.width)
    data = np.moveaxis(data, 1, -1)                              # (n_images, H, W, n_bands)
```

`layout="per_time"`: each file holds one image, so each list has one entry.

```python
with rasterio.open("raw_20170105_L8_T10SFH.tif") as src:
    date = json.loads(src.tags()["eetool_dates"])[0]             # '20170105'
    sensor = json.loads(src.tags()["eetool_sensors"])[0]         # 'L8'
```

A copy written with only `src.profile` loses the tags; pass them on with `dst.update_tags(**src.tags())`.

## `ee_get_landsat_s2_stm`

Per-pixel percentiles over the period; one time step per percentile (`p10`, `p50`, ...).
Takes the same arguments as `ee_get_landsat_s2_te` except `time_step`, `reducer`, `NoDataOut`.
Output: int16, reflectance × 10000, NoData = -9999.

| Data | Earth Engine collection |
|---|---|
| `"L4"` | [`LANDSAT/LT04/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT04_C02_T1_L2) |
| `"L5"` | [`LANDSAT/LT05/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT05_C02_T1_L2) |
| `"L7"` | [`LANDSAT/LE07/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LE07_C02_T1_L2) |
| `"L8"` | [`LANDSAT/LC08/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2) |
| `"L9"` | [`LANDSAT/LC09/C02/T1_L2`](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2) |
| `"S2"`, `"S2A"`, ... | [`COPERNICUS/S2_SR_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) |
| S2 cloud mask | [`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED) |
| `"L8"`, `"L9"` with `use_harmonized_landsat_s2=True` | [`NASA/HLS/HLSL30/v002`](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002) |
| `"S2"`, ... with `use_harmonized_landsat_s2=True` | [`NASA/HLS/HLSS30/v002`](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002) |

| Argument | Default | Meaning |
|---|---|---|
| `percentiles` | `(0.5,)` | Fractions 0..1 |

```python
stm = eetool.ee_get_landsat_s2_stm("ref.tif", "2024-01-01", "2024-12-31",
                                   percentiles=[0.1, 0.5, 0.9], sensors=["L8", "L9"])
stm.times   # ['p10', 'p50', 'p90']
```

## `ee_get_s1_composite`

Sentinel-1 GRD backscatter every `time_step` days. Output: uint16 (`decode()` gives dB), NoData = 65535.

| Data | Earth Engine collection |
|---|---|
| Sentinel-1 GRD, IW mode | [`COPERNICUS/S1_GRD`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) |

| Argument | Default | Meaning |
|---|---|---|
| `polarizations` | `("VV",)` | Any of `"VV"`, `"VH"`, `"HH"`, `"HV"` |
| `time_step` | `10` | Days per step; `None` = one composite |
| `orbit` | `"ASCENDING"` | `"ASCENDING"`, `"DESCENDING"`, `"BOTH"` |
| `reducer` | `"mean"` | `"mean"`, `"median"`, `"min"`, `"max"` |
| `linear` | `False` | Average in linear power instead of dB (`reducer="mean"` and `resample="average"`) |
| `relative_orbits` | `None` | Only these relative orbits, e.g. `[117]` |
| `platforms` | `None` | Only these satellites, e.g. `["A", "C"]` |
| `mask_border_noise` | `True` | Mask values below -30 dB |
| `db_range` | `(-40, 10)` | dB range mapped onto 0..65534 |

```python
s1 = eetool.ee_get_s1_composite("ref.gpkg", "2024-01-01", "2024-12-31",
                                polarizations=["VV", "VH"], time_step=10)
db = s1.decode()   # float32 dB, NaN = no data

s1_50m = eetool.ee_get_s1_composite("ref.gpkg", "2024-01-01", "2024-12-31",
                                    res=50, resample="average")
```

## `ee_get_annual_embedding`

Google Satellite Embedding for one year. Output: uint16 (`decode()` gives -1..1), NoData = 65535.

| Data | Earth Engine collection |
|---|---|
| Satellite Embedding | [`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) |

| Argument | Default | Meaning |
|---|---|---|
| `year` | required | Replaces `start_date` / `end_date` |
| `bands` | all 64 | Subset of `"A00"` ... `"A63"` |

```python
emb = eetool.ee_get_annual_embedding("ref.tif", year=2024, path_out="emb_2024.tif")
```

## `RasterResult`

| Method / attribute | Returns |
|---|---|
| `.data` | `(time, H, W, channel)` stored values |
| `.times`, `.channels` | axis labels |
| `.dates`, `.sensors` | date (`YYYYMMDD`) and sensor of each image (`ee_get_landsat_s2_raw` only, else `None`) |
| `.decode()` | float32 physical values, NaN = no data |
| `.valid()` | bool, True where there is data |
| `.nodata`, `.crs`, `.transform` | georeferencing |
| `.sel(time=, channel=)` | subset by label or index, stays 4-D |
| `.to_bands()` | `(time × channel, H, W)` |
| `.to_raster(path, layout="stack")` | write GeoTIFF(s); `layout` as above |
| `.to_xarray(decode=False)` | `xarray.DataArray` (needs xarray) |

```python
red = te.sel(channel="red").decode()
te.to_raster("te.tif", layout="per_time")
```

## Other functions

| Function | Does |
|---|---|
| `eetool.initialize(project=, high_volume=True)` | `ee.Initialize` on the high-volume endpoint |
| `eetool.read_raster(path_or_paths)` | Read eetool GeoTIFF(s) back into a `RasterResult` (any layout) |
| `eetool.Grid.from_raster(path, res=None)` | Grid from a raster |
| `eetool.Grid.from_vector(path, res, crs=None, layer=None, snap=False)` | Grid from a vector's extent |
| `eetool.Grid.from_bounds((xmin, ymin, xmax, ymax), crs, res)` | Grid from coordinates |
| `eetool.get(name, reference, **kwargs)` | Call a product by name |
| `eetool.list_products()` | Available product names |
| `eetool.dequantize_s1(q, db_range=(-40, 10))` | uint16 → dB |
| `eetool.dequantize_embedding(q)` | uint16 → -1..1 |

```python
grid = eetool.Grid.from_bounds((500000, 5800000, 530000, 5830000), "EPSG:32633", 30)
s1 = eetool.get("s1_composite", grid, start_date="2024-01-01", end_date="2024-12-31")
back = eetool.read_raster(["te_red.tif", "te_nir.tif"])
```

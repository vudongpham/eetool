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
| `path_out` | `None` | `None` = return a `RasterResult`; a path = write GeoTIFF(s), return path(s) |
| `layout` | `"stack"` | With `path_out`, see below |
| `tile_size` | `None` | Pixels per tile side per request; `None` = auto (256, smaller when there are many bands, so a request stays under the Earth Engine limit). A tile that is still too large is split automatically |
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
| `resample` | `None` | `None` (nearest), `"bilinear"`, `"bicubic"` |
| `use_harmonized_landsat_s2` | `False` | Use NASA HLS v2.0 (`"L8"`, `"L9"`, S2 only; default sensors `("L8", "L9", "S2")`) |

```python
te = eetool.ee_get_landsat_s2_te("ref.gpkg", "2025-01-01", "2025-12-31", time_step=30,
                                 sensors=["S2"], bands=["red", "nir"])
te.shape    # (13, H, W, 2)
```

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
| `linear` | `False` | Average in linear power instead of dB |
| `relative_orbits` | `None` | Only these relative orbits, e.g. `[117]` |
| `platforms` | `None` | Only these satellites, e.g. `["A", "C"]` |
| `mask_border_noise` | `True` | Mask values below -30 dB |
| `db_range` | `(-40, 10)` | dB range mapped onto 0..65534 |

```python
s1 = eetool.ee_get_s1_composite("ref.gpkg", "2024-01-01", "2024-12-31",
                                polarizations=["VV", "VH"], time_step=10)
db = s1.decode()   # float32 dB, NaN = no data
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

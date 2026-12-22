import pytest

import eetool
from eetool.products.landsat_s2 import LandsatS2STM, LandsatS2TE, parse_sensors, percentile_label
from eetool.products.sentinel1 import S1Composite


def test_registry():
    assert {"landsat_s2_stm", "landsat_s2_te", "annual_embedding", "s1_composite"} <= set(eetool.list_products())


def test_public_imports():
    from eetool import (ee_get_annual_embedding, ee_get_landsat_s2_stm,  # noqa: F401
                        ee_get_landsat_s2_te, ee_get_s1_composite)


def test_sensor_parsing():
    assert parse_sensors(["landsat-8", "L9"]) == (["L8", "L9"], None)
    assert parse_sensors("S2") == ([], [])
    assert parse_sensors(["Sentinel-2C", "s2a"]) == ([], ["Sentinel-2C", "Sentinel-2A"])
    with pytest.raises(ValueError):
        parse_sensors(["L6"])


def test_stm_band_names():
    p = LandsatS2STM("20240101", "20241231", percentiles=[0.9, 0.025], sensors=["L8"],
                     bands=["red", "nir"])
    assert percentile_label(0.025) == "p2.5"
    assert p.times == ["p90", "p2.5"]       # one time step per percentile
    assert p.channels == ["red", "nir"]
    assert p.shape == (2, 2)
    assert p.band_names == ["red_p90", "nir_p90", "red_p2.5", "nir_p2.5"]
    one = LandsatS2STM("20240101", "20241231", percentiles=[0.5], sensors=["L8"])
    assert one.shape == (1, 6) and one.band_names == one.channels
    assert p.encoding.dtype == "int16"


def test_stm_validation():
    with pytest.raises(ValueError):
        LandsatS2STM("20240101", "20241231", percentiles=[50])
    with pytest.raises(ValueError):
        LandsatS2STM("20240101", "20241231", bands=["foo"])
    with pytest.warns(UserWarning):
        LandsatS2STM("20240101", "20241231", sensors=["L8", "S2"])


def test_hls_option():
    import warnings

    normal = LandsatS2TE("20240101", "20241231")
    assert not normal.hls and normal.landsat_keys == ["L4", "L5", "L7", "L8", "L9"]
    assert normal.s2_platforms is None and "source" not in normal.metadata()

    hls = LandsatS2TE("20240101", "20241231", use_harmonized_landsat_s2=True)
    assert hls.hls and hls.landsat_keys == ["L8", "L9"] and hls.s2_platforms == []
    assert hls.channels == ["blue", "green", "red", "nir", "swir1", "swir2"]
    assert "HLS" in hls.metadata()["source"]
    s2 = LandsatS2STM("20240101", "20241231", sensors=["S2A"], use_harmonized_landsat_s2=True)
    assert len(s2.channels) == 10
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # HLS mixes L + S2 without the pooling warning
        LandsatS2STM("20240101", "20241231", sensors=["L8", "S2"], use_harmonized_landsat_s2=True)
    with pytest.raises(ValueError, match="Landsat 8/9 only"):
        LandsatS2TE("20240101", "20241231", sensors=["L7", "L8"], use_harmonized_landsat_s2=True)


def test_hls_coverage_warnings():
    import warnings

    def warned(*args, **kw):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            LandsatS2TE(*args, use_harmonized_landsat_s2=True, **kw)
        return " ".join(str(w.message) for w in rec)

    assert "all NoData" in warned("20100101", "20121231")          # before HLS
    msg = warned("20120101", "20141231")                            # L8 starts mid-period
    assert "nothing before 2013-04-11" in msg and "L9" in msg and "Sentinel-2" in msg
    assert "no data at all in the period for Sentinel-2B" in warned(
        "20160101", "20161231", sensors=["L8", "S2B"])
    assert warned("20220101", "20241231") == ""                     # fully covered
    assert warned("20200101", "20241231", sensors=["L8", "S2"]) == ""
    assert warned("20100101", "20121231").count("NoData") == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the default mode never checks HLS coverage
        LandsatS2TE("19900101", "19901231", sensors=["L5"])


def test_s1_band_names():
    p = S1Composite("20240101", "20241231", polarizations=["vv", "VH"], time_step=100, orbit="desc")
    assert p.orbit == "DESCENDING"
    assert p.times == ["2024-01-01", "2024-04-10", "2024-07-19", "2024-10-27"]
    assert p.channels == ["VV", "VH"]
    assert p.shape == (4, 2)
    assert p.band_names[:3] == ["VV_2024-01-01", "VH_2024-01-01", "VV_2024-04-10"]
    assert S1Composite("20240101", "20241231", platforms=["S1A", "Sentinel-1C", "b"]).platforms == ["A", "C", "B"]
    with pytest.raises(ValueError):
        S1Composite("20240101", "20241231", polarizations=["XX"])


def test_embedding_bands():
    p = eetool.AnnualEmbedding(2024)
    assert p.shape == (1, 64) and p.channels[0] == "A00" and p.times == ["2024"]
    assert p.encoding.nodata == 65535


def test_te_steps_and_band_names():
    p = LandsatS2TE(start_date="20150101", end_date="20151231", time_step=7,
                    sensors=["L8", "L9"], bands=["red", "nir"])
    assert p.shape == (53, 2)              # 52 full weeks + 31 Dec
    assert p.windows[-1].days == 1
    assert p.times[:2] == ["2015-01-01", "2015-01-08"] and p.times[-1] == "2015-12-31"
    assert p.channels == ["red", "nir"]
    assert p.encoding.nodata == -9999
    with pytest.raises(ValueError):
        LandsatS2TE("20150101", "20151231", time_step=0)
    with pytest.raises(ValueError):
        LandsatS2TE("20150101", "20151231", reducer="p90")


def test_te_nodata_out():
    import numpy as np

    assert LandsatS2TE("20150101", "20150131").encoding.nodata == -9999
    p = LandsatS2TE("20150101", "20150131", NoDataOut=-32768, sensors=["L8"])
    enc = p.encoding
    assert enc.nodata == -32768 and enc.dtype == "int16"
    q = enc.encode([0.1234, np.nan, -10.0])           # -10 would clamp onto -32768
    assert q.tolist() == [1234, -32768, -32767]
    assert np.isnan(enc.decode(q)[1]) and np.isclose(enc.decode(q)[0], 0.1234)
    assert LandsatS2TE("20150101", "20150131", NoDataOut=-20000.0).encoding.nodata == -20000
    with pytest.warns(UserWarning, match="inside the range"):
        LandsatS2TE("20150101", "20150131", NoDataOut=0)
    for bad in (40000, 1.5, float("nan")):
        with pytest.raises(ValueError):
            LandsatS2TE("20150101", "20150131", NoDataOut=bad)
    with pytest.raises(TypeError):
        LandsatS2TE("20150101", "20150131", NoDataOut="x")


def test_s2_only_gets_all_ten_bands():
    from eetool import S2_BANDS

    for sensors in ("S2", ["S2A", "S2B"], ("S2",)):
        p = LandsatS2TE("20250101", "20251231", time_step=30, sensors=sensors)
        assert p.channels == S2_BANDS
        assert S2_BANDS == ["blue", "green", "red", "re1", "re2", "re3", "bnir", "nir",
                            "swir1", "swir2"]
    stm = LandsatS2STM("20250101", "20251231", percentiles=[0.5], sensors="S2",
                       bands=["RE1", "bnir", "nir"])
    assert stm.channels == ["re1", "bnir", "nir"]


def test_landsat_keeps_six_bands_and_rejects_s2_only_bands():
    assert LandsatS2TE("20250101", "20251231", sensors=["L8"]).channels == COMMON_BANDS6
    with pytest.warns(UserWarning):              # Landsat + S2 pooled
        mixed = LandsatS2STM("20250101", "20251231", sensors=["L8", "S2"])
    assert mixed.channels == COMMON_BANDS6
    for sensors in (["L8"], ["L9", "S2"]):
        with pytest.raises(ValueError, match="only for Sentinel-2"):
            LandsatS2TE("20250101", "20251231", sensors=sensors, bands=["red", "re1"])
        with pytest.raises(ValueError, match="only for Sentinel-2"):
            LandsatS2STM("20250101", "20251231", sensors=sensors, bands=["bnir"])
    with pytest.raises(ValueError, match="Unknown band"):
        LandsatS2TE("20250101", "20251231", sensors="S2", bands=["re4"])


COMMON_BANDS6 = ["blue", "green", "red", "nir", "swir1", "swir2"]


def test_public_te_per_time_files(ref_tif, tmp_path, monkeypatch):
    """ee_get_landsat_s2_te(..., path_out=..., layout="per_time") end to end
    (Earth Engine faked): one GeoTIFF per 30-day step with the 10 S2 bands."""
    import ee
    import numpy as np
    import rasterio

    import eetool

    monkeypatch.setattr(LandsatS2TE, "request_image", lambda self, g, t, ids: None)

    def compute(request):
        d = request["grid"]["dimensions"]
        return np.ones((d["height"], d["width"]), dtype=[(b, "i2") for b in request["bandIds"]])

    monkeypatch.setattr(ee.data, "computePixels", compute)
    paths = eetool.ee_get_landsat_s2_te(
        ref_tif, start_date="2025-01-01", end_date="2025-12-31", time_step=30,
        sensors=("S2"), path_out=tmp_path / "te.tif", layout="per_time")
    assert len(paths) == 13 and paths[0].endswith("te_2025-01-01.tif")
    with rasterio.open(paths[-1]) as src:
        assert src.count == 10 and src.descriptions[3] == "re1"
    back = eetool.read_raster(paths)
    assert back.shape == (13, 70, 100, 10)
    with pytest.raises(TypeError, match="per_time"):
        eetool.ee_get_landsat_s2_te(ref_tif, "2025-01-01", "2025-12-31", sensors="S2",
                                    per_time="times")


def test_s1_uses_time_step():
    p = S1Composite("20240101", "20241231", time_step=30)
    assert len(p.times) == 13 and p.times[1] == "2024-01-31"
    assert S1Composite("20240101", "20241231", time_step=None).times == ["2024-01-01"]
    with pytest.raises(TypeError):
        S1Composite("20240101", "20241231", window_days=10)


def test_s1_readme_db_conversions(tmp_path, ref_tif):
    """The four ways in the README give the same dB values."""
    import numpy as np
    import rasterio

    import eetool
    from eetool.core import Grid, RasterResult
    from eetool.products.sentinel1 import s1_encoding

    db_true = np.array([[-40.0, -15.3], [0.0, np.nan]], dtype="float32")
    enc = s1_encoding()
    q = enc.encode(db_true)[None, ..., None]                  # (1, 2, 2, 1)
    grid = Grid.from_bounds((0, 0, 20, 20), "EPSG:32633", 10)
    res = RasterResult(q, ["2024-01-01"], ["VV"], grid, enc, "s1_composite")

    def s1_to_db(q, db_min=-40.0, db_max=10.0):
        q = np.asarray(q)
        db = q.astype("float32") * (db_max - db_min) / 65534 + db_min
        return np.where(q == 65535, np.nan, db)

    path = res.to_raster(tmp_path / "s1.tif")
    with rasterio.open(path) as src:
        qq = src.read()
        factor = float(src.tags()["eetool_factor"])
        offset = float(src.tags()["eetool_offset"])
        from_file = np.where(qq == src.nodata, np.nan, qq / factor + offset)

    ways = [res.decode()[0, ..., 0], eetool.dequantize_s1(res.data)[0, ..., 0],
            s1_to_db(res.data)[0, ..., 0], from_file[0],
            eetool.read_raster(path).decode()[0, ..., 0]]
    for db in ways:
        assert np.allclose(db, db_true, atol=0.001, equal_nan=True)


@pytest.mark.parametrize("func, args", [
    ("ee_get_landsat_s2_te", ("20240101", "20240131")),
    ("ee_get_landsat_s2_stm", ("20240101", "20240131")),
    ("ee_get_landsat_s2_raw", ("20240101", "20240131")),
    ("ee_get_s1_composite", ("20240101", "20240131")),
    ("ee_get_annual_embedding", (2024,)),
])
def test_resample_is_a_shared_argument(func, args, monkeypatch):
    import inspect
    import sys

    f = getattr(eetool, func)
    seen = []
    monkeypatch.setattr(sys.modules[f.__module__], "run",
                        lambda product, reference, **kw: seen.append(product.resample))
    for value in (None, "bilinear", "bicubic", "average"):
        f("ref.tif", *args, res=50, resample=value)
    f("ref.tif", *args)
    assert seen == [None, "bilinear", "bicubic", "average", None]
    with pytest.raises(ValueError, match="resample must be"):
        f("ref.tif", *args, resample="cubic")
    param = inspect.signature(f).parameters["resample"]
    assert param.kind is param.KEYWORD_ONLY and "resample" in f.__doc__


def test_average_masks_before_and_interpolation_after(monkeypatch):
    """Averaging must see only valid pixels; interpolation keeps the mask nearest."""
    import ee

    class Image:
        def __init__(self, calls=()):
            self.calls = list(calls)

        def __getattr__(self, name):
            return lambda *a, **k: Image(self.calls + [name])

    monkeypatch.setattr(ee, "Reducer", Image())
    calls = {r: eetool.AnnualEmbedding(2024, resample=r).resampled(Image(), "mask").calls
             for r in (None, "bilinear", "average")}
    assert calls == {None: ["updateMask"], "bilinear": ["resample", "updateMask"],
                     "average": ["updateMask", "reduceResolution", "mask"]}


# --- raw scenes --------------------------------------------------------------
HLS_ROWS = [  # (source, system:index, time in ms, platform), not in order
    ("S2", "T10SFG_20170130T185621", 1485802581000, "S2A"),
    ("L8", "T10SFG_20170105T184616", 1483641976000, "L8"),
    ("L8", "T10SFH_20170105T184552", 1483641952000, "L8"),
    ("S2", "T10SFG_20170130T185622", 1485802582000, "S2A"),
    ("S2", "T10SFG_20170201T185622", 1485975382000, "S2?"),
]
RAW_TIMES = ["20170105_L8_T10SFH", "20170105_L8_T10SFG", "20170130_S2A_T10SFG",
             "20170130_S2A_T10SFG_2", "20170201_S2_T10SFG"]


def test_raw_scene_labels():
    from eetool import LandsatS2Raw

    p = LandsatS2Raw("20170101", "20171231", sensors=["L8", "S2"],
                     use_harmonized_landsat_s2=True)
    p._set_scenes(HLS_ROWS)
    assert p.times == RAW_TIMES                       # unique, in order of acquisition
    assert p.time_info == {"dates": ["20170105"] * 2 + ["20170130"] * 2 + ["20170201"],
                           "sensors": ["L8", "L8", "S2A", "S2A", "S2"]}
    with pytest.warns(UserWarning):
        p = LandsatS2Raw("20170101", "20171231", sensors=["L7", "S2"])
    p._set_scenes([("S2", "20170110T185742_20170110T190341_T10SFG", 1484075000000, "Sentinel-2A"),
                   ("L7", "LE07_043034_20170106", 1483727000000, "L7")])
    assert p.times == ["20170106_L7_043034", "20170110_S2A_T10SFG"]


def _fake_raw(monkeypatch):
    import ee
    import numpy as np

    from eetool import LandsatS2Raw

    monkeypatch.setattr(LandsatS2Raw, "discover", lambda self, grid: self._set_scenes(HLS_ROWS))
    monkeypatch.setattr(LandsatS2Raw, "request_image", lambda self, g, t, ids: None)

    def compute(request):
        d = request["grid"]["dimensions"]
        out = np.empty((d["height"], d["width"]), dtype=[(b, "i2") for b in request["bandIds"]])
        for b in request["bandIds"]:
            out[b] = int(b[1:])
        return out

    monkeypatch.setattr(ee.data, "computePixels", compute)


def test_raw_dates_and_sensors_with_rasterio(ref_tif, tmp_path, monkeypatch):
    """The README recipes: dates and sensors from the tags, for every layout."""
    import json

    import numpy as np
    import rasterio

    import eetool

    _fake_raw(monkeypatch)
    args = dict(start_date="20170101", end_date="20171231", sensors=["L8", "S2"],
                bands=["red", "nir"], use_harmonized_landsat_s2=True)
    dates = ["20170105", "20170105", "20170130", "20170130", "20170201"]
    sensors = ["L8", "L8", "S2A", "S2A", "S2"]
    raw = eetool.ee_get_landsat_s2_raw(ref_tif, **args)
    assert raw.shape == (5, 70, 100, 2) and raw.dates == dates and raw.sensors == sensors
    assert raw.data[:, 0, 0, 1].tolist() == [1, 3, 5, 7, 9]
    sub = raw.sel(time=[0, 4])
    assert sub.dates == ["20170105", "20170201"] and sub.sensors == ["L8", "S2"]

    def lists(src):
        return json.loads(src.tags()["eetool_dates"]), json.loads(src.tags()["eetool_sensors"])

    per_band = eetool.ee_get_landsat_s2_raw(ref_tif, **args, path_out=tmp_path / "raw.tif",
                                            layout="per_band")
    with rasterio.open(per_band[1]) as src:
        assert src.descriptions == tuple(RAW_TIMES) and lists(src) == (dates, sensors)
        keep = np.flatnonzero(np.array(sensors) == "S2A") + 1
        assert src.read(keep.tolist())[:, 0, 0].tolist() == [5, 7]

    stack = eetool.ee_get_landsat_s2_raw(ref_tif, **args, path_out=tmp_path / "raw.tif")
    with rasterio.open(stack) as src:
        assert src.descriptions[1] == "nir_20170105_L8_T10SFH" and lists(src) == (dates, sensors)
        channels = json.loads(src.tags()["eetool_channels"])
        data = src.read().reshape(len(dates), len(channels), src.height, src.width)
        assert np.array_equal(np.moveaxis(data, 1, -1), raw.data)

    per_time = raw.to_raster(tmp_path / "t.tif", layout="per_time")
    assert len(set(per_time)) == 5 and per_time[3].endswith("t_20170130_S2A_T10SFG_2.tif")
    with rasterio.open(per_time[2]) as src:
        assert lists(src) == (["20170130"], ["S2A"])

    for paths in (per_band, stack, per_time):
        back = eetool.read_raster(paths)
        assert np.array_equal(back.data, raw.data)
        assert (back.dates, back.sensors, back.times) == (dates, sensors, RAW_TIMES)


def test_composites_have_no_dates_or_sensors(ref_tif):
    import eetool

    res = eetool.read_raster(ref_tif)
    assert res.dates is None and res.sensors is None


def test_many_bands_are_split_into_several_requests(ref_tif, monkeypatch):
    """numpy cannot load an Earth Engine answer with more than ~550 bands."""
    import ee
    import numpy as np

    import eetool

    sizes = []
    monkeypatch.setattr(LandsatS2TE, "request_image", lambda self, g, t, ids: None)

    def compute(request):
        d, ids = request["grid"]["dimensions"], request["bandIds"]
        sizes.append(len(ids))
        out = np.empty((d["height"], d["width"]), dtype=[(b, "i2") for b in ids])
        for b in ids:
            out[b] = int(b[1:])
        return out

    monkeypatch.setattr(ee.data, "computePixels", compute)
    res = eetool.ee_get_landsat_s2_te(ref_tif, "20170101", "20171231", time_step=5, sensors="S2")
    assert sizes == [500, 230]
    assert np.array_equal(res.data[:, 0, 0].ravel(), np.arange(730))

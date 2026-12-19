"""
Cloud-masked Landsat 4/5/7/8/9 Collection 2 Level-2 and/or Sentinel-2 L2A
(harmonized; any platform A, B, C, D, ...) surface reflectance:

- ``LandsatS2STM``: spectral-temporal metrics (per-pixel percentiles over the
  whole period).
- ``LandsatS2TE``: temporal encoding (one composite per ``time_step`` days).
- ``LandsatS2Raw``: every scene on its own, with its date and sensor.

Storage: reflectance * 10000 as int16, NoData = -9999.
"""

from __future__ import annotations

import re
import warnings
from datetime import date, datetime, timedelta
from typing import Sequence

import numpy as np

from ..core import Encoding, Product, register, resolve_period, run, split_period
from ..core.grid import GridLike

#: bands shared by Landsat and Sentinel-2 (used whenever Landsat is selected)
COMMON_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
#: all bands available when only Sentinel-2 is selected (wavelength order)
S2_BANDS = ["blue", "green", "red", "re1", "re2", "re3", "bnir", "nir", "swir1", "swir2"]
#: Sentinel-2 L2A band for each name (nir = narrow NIR B8A, bnir = broad NIR B8)
S2_BAND_MAP = {"blue": "B2", "green": "B3", "red": "B4", "re1": "B5", "re2": "B6",
               "re3": "B7", "bnir": "B8", "nir": "B8A", "swir1": "B11", "swir2": "B12"}
S2_ONLY_BANDS = [b for b in S2_BANDS if b not in COMMON_BANDS]

# Landsat Collection 2 Level-2 surface reflectance
_TM_ETM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
_OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
LANDSAT_COLLECTIONS = {
    "L4": ("LANDSAT/LT04/C02/T1_L2", _TM_ETM_BANDS),
    "L5": ("LANDSAT/LT05/C02/T1_L2", _TM_ETM_BANDS),
    "L7": ("LANDSAT/LE07/C02/T1_L2", _TM_ETM_BANDS),
    "L8": ("LANDSAT/LC08/C02/T1_L2", _OLI_BANDS),
    "L9": ("LANDSAT/LC09/C02/T1_L2", _OLI_BANDS),
}

# Sentinel-2 L2A (harmonized: post-2022 baseline offset already removed)
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"

# NASA Harmonized Landsat Sentinel-2 (HLS v2.0): Landsat 8/9 OLI and Sentinel-2
# MSI on one 30 m grid, BRDF-normalised and bandpass-adjusted to OLI.
# Reflectance in Earth Engine is already 0-1 (no scale factor needed).
HLS_L30_COLLECTION = "NASA/HLS/HLSL30/v002"
HLS_S30_COLLECTION = "NASA/HLS/HLSS30/v002"
#: Landsat sensors covered by HLSL30 (OLI only)
HLS_LANDSAT_KEYS = ("L8", "L9")
_HLS_L30_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7"]  # blue .. swir2, as COMMON_BANDS
#: first HLS acquisition of each sensor (HLSL30 / HLSS30 v002 in Earth Engine)
HLS_FIRST_DATE = {
    "L8": date(2013, 4, 11),
    "L9": date(2021, 10, 31),
    "Sentinel-2A": date(2015, 11, 28),
    "Sentinel-2B": date(2017, 4, 24),
    "Sentinel-2C": date(2025, 1, 21),
}
#: default sensors with / without ``use_harmonized_landsat_s2``
DEFAULT_SENSORS = ("L4", "L5", "L7", "L8", "L9")
DEFAULT_HLS_SENSORS = ("L8", "L9", "S2")

ENCODING = Encoding.scaled(10000, dtype="int16", nodata=-9999)
DEFAULT_NODATA = -9999
#: stored range of valid reflectance (-0.2 .. 1.6 after scaling to int16)
_VALID_STORED_RANGE = (-2000, 16000)


def reflectance_encoding(nodata=DEFAULT_NODATA) -> Encoding:
    """
    int16 reflectance * 10000 with a custom NoData value (any integer in the
    int16 range). Valid values are kept from ever equalling NoData.
    """
    if isinstance(nodata, bool) or nodata is None:
        raise TypeError("NoDataOut must be an integer, e.g. -9999")
    try:
        value = float(nodata)
    except (TypeError, ValueError):
        raise TypeError(f"NoDataOut must be an integer, got {nodata!r}") from None
    if not np.isfinite(value) or value != int(value):
        raise ValueError(f"NoDataOut must be a whole number (data are stored as int16), "
                         f"got {nodata!r}")
    info = np.iinfo(np.int16)
    value = int(value)
    if not info.min <= value <= info.max:
        raise ValueError(f"NoDataOut must be in the int16 range {info.min}..{info.max}, "
                         f"got {value}")
    lo, hi = _VALID_STORED_RANGE
    if lo <= value <= hi:
        warnings.warn(
            f"NoDataOut={value} lies inside the range of valid stored reflectance "
            f"({lo}..{hi}); real pixels with that value will look like NoData. "
            "A value such as -9999 or -32768 avoids this.", stacklevel=4,
        )
    # keep valid values off the NoData value when it is at an end of the range
    qmin = info.min + 1 if value == info.min else info.min
    qmax = info.max - 1 if value == info.max else info.max
    return Encoding(dtype="int16", nodata=value, factor=10000, offset=0.0, qmin=qmin, qmax=qmax)
TE_REDUCERS = ("mean", "median", "min", "max")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def percentile_label(p: float) -> str:
    """0.1 -> 'p10', 0.025 -> 'p2.5', 0.5 -> 'p50'."""
    return f"p{round(p * 100, 6):g}"


def normalize_percentiles(percentiles) -> list[float]:
    """Validate fractions in [0, 1]; keep the user's order."""
    p = np.atleast_1d(np.asarray(percentiles, dtype=float))
    if p.ndim != 1 or p.size == 0:
        raise ValueError("percentiles must be a non-empty 1-D list, e.g. [0.1, 0.5, 0.75]")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("percentiles must be fractions in [0, 1] (e.g. 0.1 for the "
                         f"10th percentile), got {p.tolist()}")
    if len(np.unique(p)) != len(p):
        raise ValueError(f"percentiles contain duplicates: {p.tolist()}")
    return [float(x) for x in p]


def parse_sensors(sensors):
    """
    Accepted names (case-insensitive; '-', '_' and spaces ignored):
        Landsat:    L4, L5, L7, L8, L9   (or LANDSAT8, Landsat-9, ...)
        Sentinel-2: S2A, S2B, S2C, ...   (or SENTINEL2C, Sentinel-2B, ...)
                    S2 = every Sentinel-2 platform
    Returns (landsat_keys, s2_platforms); s2_platforms is None if no S2 was
    requested, [] for "all platforms", else a list of SPACECRAFT_NAME values.
    """
    if isinstance(sensors, str):
        sensors = [sensors]
    landsat, s2_platforms, s2_all = [], [], False
    for s in sensors:
        key = re.sub(r"[\s_\-]", "", str(s)).upper()
        key = re.sub(r"^LANDSAT", "L", key)
        key = re.sub(r"^SENTINEL2", "S2", key)
        if key in LANDSAT_COLLECTIONS:
            if key not in landsat:
                landsat.append(key)
        elif key == "S2":
            s2_all = True
        elif re.fullmatch(r"S2[A-Z]", key):
            name = f"Sentinel-2{key[-1]}"
            if name not in s2_platforms:
                s2_platforms.append(name)
        else:
            raise ValueError(f"Unknown sensor {s!r}. Use L4, L5, L7, L8, L9, S2, or S2A/S2B/S2C/...")
    s2 = [] if s2_all else (s2_platforms or None)
    if not landsat and s2 is None:
        raise ValueError("No sensors selected.")
    return landsat, s2


def parse_bands(bands, s2_only: bool):
    """
    Default: all 10 Sentinel-2 bands when only Sentinel-2 is selected, else
    the 6 bands shared with Landsat. Red-edge (re1-re3) and broad NIR (bnir)
    exist only for Sentinel-2, so asking for them with Landsat is an error.
    """
    available = S2_BANDS if s2_only else COMMON_BANDS
    if bands is None:
        return list(available)
    bands = [bands] if isinstance(bands, str) else list(bands)
    bands = [str(b).lower() for b in bands]
    if not bands:
        raise ValueError("Select at least one band")
    s2_only_asked = [b for b in bands if b in S2_ONLY_BANDS]
    if s2_only_asked and not s2_only:
        raise ValueError(
            f"Band(s) {s2_only_asked} exist only for Sentinel-2, but Landsat sensors are "
            f"selected too. Use sensors=['S2'] (or S2A/S2B/S2C) only, or choose from "
            f"{COMMON_BANDS}.")
    bad = [b for b in bands if b not in available]
    if bad:
        raise ValueError(f"Unknown band(s) {bad}; choose from {available}")
    return list(dict.fromkeys(bands))


# ---------------------------------------------------------------------------
# Product
# ---------------------------------------------------------------------------
class _LandsatS2Base(Product):
    """Shared scene selection, cloud masking and scaling for Landsat / S2."""

    default_res = 30
    encoding = ENCODING

    def __init__(
        self,
        start_date,
        end_date,
        sensors: Sequence[str] | None = None,
        bands: Sequence[str] | None = None,
        max_scene_cloud: float | None = None,
        s2_nir: str = "B8A",
        s2_cs_threshold: float = 0.6,
        mask_snow: bool = True,
        resample: str | None = None,
        use_harmonized_landsat_s2: bool = False,
    ):
        self.period = resolve_period(start_date, end_date)
        self.hls = bool(use_harmonized_landsat_s2)
        if sensors is None:
            sensors = DEFAULT_HLS_SENSORS if self.hls else DEFAULT_SENSORS
        self.landsat_keys, self.s2_platforms = parse_sensors(sensors)
        if self.hls:
            not_hls = [k for k in self.landsat_keys if k not in HLS_LANDSAT_KEYS]
            if not_hls:
                raise ValueError(
                    f"use_harmonized_landsat_s2=True covers Landsat 8/9 only (HLSL30); "
                    f"remove {not_hls} from sensors or set use_harmonized_landsat_s2=False.")
        self.s2_only = not self.landsat_keys
        self.bands = parse_bands(bands, self.s2_only)
        if s2_nir not in ("B8A", "B8"):
            raise ValueError("s2_nir must be 'B8A' or 'B8'")
        if not 0 <= s2_cs_threshold <= 1:
            raise ValueError("s2_cs_threshold must be in [0, 1]")
        if resample not in (None, "bilinear", "bicubic"):
            raise ValueError("resample must be None, 'bilinear' or 'bicubic'")
        self.max_scene_cloud = max_scene_cloud
        self.s2_nir = s2_nir
        self.s2_cs_threshold = s2_cs_threshold
        self.mask_snow = mask_snow
        self.resample = resample

        if self.landsat_keys and self.s2_platforms is not None and not self.hls:
            warnings.warn(
                "Landsat and Sentinel-2 scenes are pooled into one stack without "
                "spectral band adjustment (no HLS-style harmonisation).",
                stacklevel=4,
            )
        if self.hls:
            self._warn_hls_coverage()

    def _warn_hls_coverage(self):
        """Warn when (part of) the period lies before the HLS data of the sensors."""
        first_day, last_day = self.period.start, self.period.end - timedelta(days=1)
        starts = {k: HLS_FIRST_DATE[k] for k in self.landsat_keys}
        if self.s2_platforms == []:  # every platform: from the first one on
            starts["Sentinel-2"] = HLS_FIRST_DATE["Sentinel-2A"]
        for p in self.s2_platforms or []:
            if p in HLS_FIRST_DATE:  # unknown (future) platforms: no check
                starts[p] = HLS_FIRST_DATE[p]
        if not starts:
            return
        listing = ", ".join(f"{k} from {d}" for k, d in starts.items())
        earliest = min(starts.values())
        if earliest > last_day:
            warnings.warn(
                f"No HLS data in {first_day} .. {last_day} for the selected sensors "
                f"(HLS has {listing}); the output will be all NoData. For older "
                "dates use use_harmonized_landsat_s2=False (Landsat Collection 2, "
                "back to 1982).", stacklevel=5)
            return
        notes = []
        if first_day < earliest:
            notes.append(f"nothing before {earliest}, so that part of the period is NoData")
        none = [k for k, d in starts.items() if d > last_day]
        if none:
            notes.append(f"no data at all in the period for {', '.join(none)}")
        if notes:
            warnings.warn(
                f"HLS covers only part of {first_day} .. {last_day} ({listing}): "
                + "; ".join(notes) + ".", stacklevel=5)

    def metadata(self) -> dict:
        sensors = list(self.landsat_keys)
        if self.s2_platforms is not None:
            sensors += self.s2_platforms or ["Sentinel-2 (all)"]
        meta = {
            "sensors": ",".join(sensors),
            "start_date": self.period.start.isoformat(),
            "end_date": (self.period.end - timedelta(days=1)).isoformat(),
        }
        if self.hls:
            meta["source"] = f"HLS v2.0 ({HLS_L30_COLLECTION}, {HLS_S30_COLLECTION})"
        return meta

    # -- collections -------------------------------------------------------
    def _filter(self, coll, region, cloud_property):
        import ee

        coll = coll.filterBounds(region).filterDate(self.period.start.isoformat(),
                                                   self.period.end.isoformat())
        if self.max_scene_cloud is not None:
            coll = coll.filter(ee.Filter.lte(cloud_property, self.max_scene_cloud))
        return coll

    def _raw_landsat(self, key, region):
        import ee

        if self.hls:
            # HLSL30 holds L8 and L9 together; the input scene ID (LC08_... /
            # LC09_...) tells them apart
            coll = self._filter(ee.ImageCollection(HLS_L30_COLLECTION), region, "CLOUD_COVERAGE")
            return coll.filter(ee.Filter.stringStartsWith("LANDSAT_PRODUCT_ID", f"LC0{key[1]}"))
        return self._filter(ee.ImageCollection(LANDSAT_COLLECTIONS[key][0]), region, "CLOUD_COVER")

    def _raw_landsat_all(self, region):
        """Every selected Landsat sensor in one collection."""
        import ee

        if self.hls and set(self.landsat_keys) == set(HLS_LANDSAT_KEYS):
            # all of HLSL30: no need to split it by spacecraft
            return self._filter(ee.ImageCollection(HLS_L30_COLLECTION), region, "CLOUD_COVERAGE")
        cols = [self._raw_landsat(k, region) for k in self.landsat_keys]
        merged = cols[0]
        for c in cols[1:]:
            merged = merged.merge(c)
        return merged

    @staticmethod
    def _hls_s2_platform(image):
        """'S2A' / 'S2B' / ... from the HLSS30 input granule name (PRODUCT_URI)."""
        import ee

        uri = ee.Algorithms.If(image.propertyNames().contains("PRODUCT_URI"),
                               image.get("PRODUCT_URI"), "S2?")
        return image.set("eetool_platform", ee.String(uri).slice(0, 3))

    def _raw_s2(self, region):
        import ee

        if self.hls:
            s2 = self._filter(ee.ImageCollection(HLS_S30_COLLECTION), region, "CLOUD_COVERAGE")
            if self.s2_platforms:
                s2 = s2.filter(ee.Filter.Or(*[
                    ee.Filter.stringStartsWith("PRODUCT_URI", f"S2{p[-1]}")
                    for p in self.s2_platforms]))
            return s2
        s2 = self._filter(ee.ImageCollection(S2_COLLECTION), region, "CLOUDY_PIXEL_PERCENTAGE")
        if self.s2_platforms:
            s2 = s2.filter(ee.Filter.inList("SPACECRAFT_NAME", self.s2_platforms))
        return s2

    def _s2_names_and_sources(self):
        """(output band names, Sentinel-2 source bands) for the S2 stack."""
        names = S2_BANDS if self.s2_only else COMMON_BANDS
        band_map = dict(S2_BAND_MAP) if self.s2_only else {**S2_BAND_MAP, "nir": self.s2_nir}
        return names, [band_map[b] for b in names]

    def _prep_hls(self, image, src_bands, names):
        import ee

        # Fmask bits: 1 cloud, 2 adjacent to cloud/shadow, 3 cloud shadow, 4 snow/ice
        bits = 0b1110 | ((1 << 4) if self.mask_snow else 0)
        clear = image.select("Fmask").bitwiseAnd(bits).eq(0)
        optical = image.select(src_bands, names)
        if self.resample:
            optical = optical.resample(self.resample)  # masks stay nearest-neighbour
        optical = optical.toFloat().updateMask(clear)
        return ee.Image(optical.copyProperties(image, ["system:time_start"]))

    def _prep_landsat(self, image, src_bands):
        import ee

        # QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow, 5 snow
        bits = 0b11111 | ((1 << 5) if self.mask_snow else 0)
        clear = image.select("QA_PIXEL").bitwiseAnd(bits).eq(0)
        unsaturated = image.select("QA_RADSAT").eq(0)
        optical = image.select(src_bands, COMMON_BANDS)
        if self.resample:
            optical = optical.resample(self.resample)  # masks stay nearest-neighbour
        # toFloat: one band type for Landsat and S2, so the merged stack can be reduced
        optical = (optical.multiply(0.0000275).add(-0.2).toFloat()
                   .updateMask(clear).updateMask(unsaturated))
        return ee.Image(optical.copyProperties(image, ["system:time_start"]))

    def _prep_s2(self, image):
        import ee

        clear = image.select("cs_cdf").gte(self.s2_cs_threshold)
        bad_scl = [0, 1] + ([11] if self.mask_snow else [])  # no data, defective, snow
        scl_ok = image.select("SCL").remap(bad_scl, [0] * len(bad_scl), 1)
        names, src_bands = self._s2_names_and_sources()
        optical = image.select(src_bands, names)
        if self.resample:
            optical = optical.resample(self.resample)
        optical = optical.divide(10000).toFloat().updateMask(clear).updateMask(scl_ok)
        return ee.Image(optical.copyProperties(image, ["system:time_start"]))

    def collection(self, region):
        """Masked, scaled, merged image collection (bands = ``self.bands``)."""
        import ee

        if self.hls:
            return self._hls_collection(region)
        cols = []
        for key in self.landsat_keys:
            src_bands = LANDSAT_COLLECTIONS[key][1]
            cols.append(self._raw_landsat(key, region)
                        .map(lambda img, b=src_bands: self._prep_landsat(img, b)))
        if self.s2_platforms is not None:
            cols.append(
                self._raw_s2(region)
                .linkCollection(ee.ImageCollection(S2_CLOUD_SCORE), ["cs_cdf"])
                # keep only scenes for which a Cloud Score+ image exists
                .filter(ee.Filter.listContains("system:band_names", "cs_cdf"))
                .map(self._prep_s2)
            )
        merged = cols[0]
        for c in cols[1:]:
            merged = merged.merge(c)
        return merged.select(self.bands)

    def _hls_collection(self, region):
        """HLSL30 + HLSS30, Fmask-masked (no Cloud Score+: HLS has its own grid)."""
        cols = []
        if self.landsat_keys:
            cols.append(self._raw_landsat_all(region)
                        .map(lambda img: self._prep_hls(img, _HLS_L30_BANDS, COMMON_BANDS)))
        if self.s2_platforms is not None:
            names, src = self._s2_names_and_sources()
            cols.append(self._raw_s2(region)
                        .map(lambda img: self._prep_hls(img, src, names)))
        merged = cols[0]
        for c in cols[1:]:
            merged = merged.merge(c)
        return merged.select(self.bands)

    def scene_counts(self, region) -> dict:
        """{sensor: number of scenes intersecting ``region`` in the period}."""
        import ee

        info = {}
        if self.landsat_keys:
            info["landsat"] = ee.Dictionary.fromLists(
                self.landsat_keys, [self._raw_landsat(k, region).size() for k in self.landsat_keys])
        if self.s2_platforms is not None:
            if self.hls:
                info["s2"] = (self._raw_s2(region).map(self._hls_s2_platform)
                              .aggregate_histogram("eetool_platform"))
            else:
                info["s2"] = self._raw_s2(region).aggregate_histogram("SPACECRAFT_NAME")
        info = ee.Dictionary(info).getInfo()
        s2 = info.get("s2", {})
        if self.hls:  # 'S2A' -> 'Sentinel-2A', as SPACECRAFT_NAME reads
            s2 = {(f"Sentinel-2{k[-1]}" if re.fullmatch(r"S2[A-Z]", k) else k): v
                  for k, v in s2.items()}
        return {**info.get("landsat", {}), **s2}

    def prepare(self, grid, verbose=True):
        if not verbose:
            return
        counts = self.scene_counts(grid.ee_geometry())
        print("[eetool] scenes intersecting the extent: "
              + (", ".join(f"{k}={v}" for k, v in counts.items()) or "none"))
        missing = [p for p in (self.s2_platforms or []) if p not in counts]
        if missing:
            print(f"[eetool]   no scenes for: {', '.join(missing)}")

    @staticmethod
    def _empty(names):
        """Fully masked image with the given band names (-> NoData everywhere)."""
        import ee

        return ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image.constant(0))


@register
class LandsatS2STM(_LandsatS2Base):
    """Cloud-masked per-pixel percentiles of Landsat and/or Sentinel-2 SR."""

    name = "landsat_s2_stm"

    def __init__(self, start_date, end_date, percentiles: Sequence[float] = (0.5,), **kwargs):
        self.percentiles = normalize_percentiles(percentiles)
        super().__init__(start_date, end_date, **kwargs)

    @property
    def times(self) -> list[str]:
        """One step per percentile (``"p10"``, ``"p50"``, ...), in the order given."""
        return [percentile_label(p) for p in self.percentiles]

    @property
    def channels(self) -> list[str]:
        return list(self.bands)

    def metadata(self) -> dict:
        return {**super().metadata(),
                "percentiles": ",".join(f"{p:g}" for p in self.percentiles)}

    def build_image(self, region):
        import ee

        coll = self.collection(region)
        order = np.argsort(self.percentiles)
        reducer = ee.Reducer.percentile(
            [self.percentiles[i] * 100 for i in order],
            outputNames=[f"q{i}" for i in order],
        )
        # time-major: all bands of percentile 0, then percentile 1, ...
        out = [f"{b}_q{i}" for i in range(len(self.percentiles)) for b in self.bands]
        return ee.Image(ee.Algorithms.If(coll.size().gt(0),
                                         coll.reduce(reducer).select(out), self._empty(out)))


@register
class LandsatS2TE(_LandsatS2Base):
    """
    Temporal encoding: one cloud-masked composite of Landsat and/or
    Sentinel-2 SR per ``time_step`` days. Steps without any clear
    observation are NoData (``NoDataOut``, default -9999).
    """

    name = "landsat_s2_te"

    def __init__(self, start_date, end_date, time_step: int = 7, reducer: str = "mean",
                 NoDataOut: int = DEFAULT_NODATA, **kwargs):
        super().__init__(start_date, end_date, **kwargs)
        self.encoding = reflectance_encoding(NoDataOut)
        if time_step is None or int(time_step) < 1:
            raise ValueError("time_step must be an integer >= 1 (days)")
        if reducer not in TE_REDUCERS:
            raise ValueError(f"reducer must be one of {TE_REDUCERS}")
        self.time_step = int(time_step)
        self.reducer = reducer
        self.windows = split_period(self.period, self.time_step)

    @property
    def times(self) -> list[str]:
        """First day of every time step (ISO)."""
        return [w.start.isoformat() for w in self.windows]

    @property
    def channels(self) -> list[str]:
        return list(self.bands)

    def metadata(self) -> dict:
        return {**super().metadata(), "time_step_days": self.time_step,
                "reducer": self.reducer, "n_steps": len(self.windows),
}

    def build_image(self, region):
        import ee

        coll = self.collection(region)
        steps = []
        # time-major: all bands of step 0, then all bands of step 1, ...
        for w, d in zip(self.windows, self.times):
            sub = coll.filterDate(w.start.isoformat(), w.end.isoformat())
            names = [f"{b}_{d}" for b in self.bands]
            reduced = getattr(sub, self.reducer)().select(self.bands, names)
            steps.append(ee.Image(ee.Algorithms.If(sub.size().gt(0), reduced,
                                                   self._empty(names))))
        return ee.Image.cat(steps)

    def prepare(self, grid, verbose=True):
        super().prepare(grid, verbose)
        if verbose:
            last = self.windows[-1]
            print(f"[eetool] {len(self.windows)} time step(s) of {self.time_step} day(s) "
                  f"x {len(self.bands)} band(s); last step {last.start} .. "
                  f"{last.end - timedelta(days=1)} ({last.days} day(s))")


@register
class LandsatS2Raw(_LandsatS2Base):
    """
    Every Landsat and/or Sentinel-2 scene that touches the grid, masked and
    scaled like :class:`LandsatS2TE` but not composited. Nothing is merged or
    dropped: scenes of one overpass stay separate, and a scene without any
    clear pixel is all NoData.
    """

    name = "landsat_s2_raw"

    def __init__(self, start_date, end_date, NoDataOut: int = DEFAULT_NODATA, **kwargs):
        super().__init__(start_date, end_date, **kwargs)
        self.encoding = reflectance_encoding(NoDataOut)
        self.scenes: list[dict] = []  # filled by discover()

    # -- scene list --------------------------------------------------------
    def _sources(self, region):
        """(source, ee.ImageCollection whose images have ``eetool_platform``)."""
        import ee

        out = [(key, self._raw_landsat(key, region).map(
            lambda im, k=key: im.set("eetool_platform", k))) for key in self.landsat_keys]
        if self.s2_platforms is not None:
            s2 = self._raw_s2(region)
            if self.hls:
                s2 = s2.map(self._hls_s2_platform)
            else:  # as in collection(): only scenes with a Cloud Score+ image
                s2 = (s2.linkCollection(ee.ImageCollection(S2_CLOUD_SCORE), ["cs_cdf"])
                      .filter(ee.Filter.listContains("system:band_names", "cs_cdf"))
                      .map(lambda im: im.set("eetool_platform", im.get("SPACECRAFT_NAME"))))
            out.append(("S2", s2))
        return out

    def discover(self, grid):
        import ee

        sources = self._sources(grid.ee_geometry())
        props = ("system:index", "system:time_start", "eetool_platform")
        info = ee.List([ee.List([c.aggregate_array(p) for p in props])
                        for _, c in sources]).getInfo()
        self._set_scenes([(src, *row) for (src, _), cols in zip(sources, info)
                          for row in zip(*cols)])
        if not self.scenes:
            raise ValueError(f"No scenes of the selected sensors in {self.period.start} .. "
                             f"{self.period.end - timedelta(days=1)} for this area.")

    def _set_scenes(self, rows):
        """``rows``: (source, system:index, time in ms, platform), in any order."""
        scenes = []
        for source, index, ms, platform in rows:
            day = (datetime(1970, 1, 1) + timedelta(milliseconds=ms)).strftime("%Y%m%d")
            if source == "S2":  # 'Sentinel-2A' / 'S2A'; 'S2?' = platform unknown
                sensor = "S2" if platform.endswith("?") else f"S2{platform[-1]}"
            else:
                sensor = source
            parts = index.split("_")
            if self.hls:             # T10SFG_20170105T184616
                tile = parts[0]
            elif source == "S2":     # 20170110T185742_20170110T190341_T10SFG
                tile = parts[-1]
            else:                    # LC08_044033_20170105 (WRS path + row)
                tile = parts[1]
            scenes.append({"source": source, "index": index, "ms": ms, "date": day,
                           "sensor": sensor, "label": f"{day}_{sensor}_{tile}"})
        scenes.sort(key=lambda s: (s["ms"], s["sensor"], s["index"]))
        seen = {}
        for s in scenes:  # same date, sensor and tile twice: number the repeats
            n = seen[s["label"]] = seen.get(s["label"], 0) + 1
            if n > 1:
                s["label"] += f"_{n}"
        self.scenes = scenes

    # -- axes --------------------------------------------------------------
    @property
    def times(self) -> list[str]:
        """``"<date>_<sensor>_<tile>"`` of every scene, in order of acquisition."""
        return [s["label"] for s in self.scenes]

    @property
    def time_info(self) -> dict:
        return {"dates": [s["date"] for s in self.scenes],
                "sensors": [s["sensor"] for s in self.scenes]}

    @property
    def channels(self) -> list[str]:
        return list(self.bands)

    def metadata(self) -> dict:
        # "sensors" is the per-image list here; keep the request under another name
        meta = super().metadata()
        return {"sensors_requested": meta.pop("sensors"), **meta, "n_images": len(self.scenes)}

    # -- pixels ------------------------------------------------------------
    def _scene_image(self, scene):
        """Masked, scaled image of one scene (bands = ``self.bands``)."""
        import ee

        source, index = scene["source"], scene["index"]
        if self.hls and source == "S2":
            names, src = self._s2_names_and_sources()
            img = self._prep_hls(ee.Image(f"{HLS_S30_COLLECTION}/{index}"), src, names)
        elif self.hls:
            img = self._prep_hls(ee.Image(f"{HLS_L30_COLLECTION}/{index}"),
                                 _HLS_L30_BANDS, COMMON_BANDS)
        elif source == "S2":
            cs = ee.Image(f"{S2_CLOUD_SCORE}/{index}").select("cs_cdf")
            img = self._prep_s2(ee.Image(f"{S2_COLLECTION}/{index}").addBands(cs))
        else:
            collection, src = LANDSAT_COLLECTIONS[source]
            img = self._prep_landsat(ee.Image(f"{collection}/{index}"), src)
        return img.select(self.bands, [f"{b}_{scene['label']}" for b in self.bands])

    def build_image(self, region):
        import ee

        return ee.Image.cat([self._scene_image(s) for s in self.scenes])


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------
_COMMON_DOC = """    sensors : sequence of str, optional
        Any mix of ``"L4"``, ``"L5"``, ``"L7"``, ``"L8"``, ``"L9"`` and
        Sentinel-2 platforms ``"S2A"``, ``"S2B"``, ``"S2C"``, ... (``"S2"`` = all).
        All scenes are pooled into one stack. Default: L4-L9, or
        ``("L8", "L9", "S2")`` with ``use_harmonized_landsat_s2=True``.
    bands : sequence of str, optional
        Sentinel-2 only: any of ``S2_BANDS`` (blue, green, red, re1, re2,
        re3, bnir, nir, swir1, swir2), default all ten. With any Landsat
        sensor: any of ``COMMON_BANDS`` (blue, green, red, nir, swir1, swir2),
        default all six; re1-re3 / bnir then raise a ValueError.
    max_scene_cloud : float, optional
        Drop whole scenes whose cloud cover (%) exceeds this before pixel masking.
    s2_nir : {"B8A", "B8"}
        Only when Landsat and Sentinel-2 are mixed: the Sentinel-2 band used
        as nir (B8A matches Landsat NIR better). Sentinel-2 alone always has
        nir = B8A and bnir = B8.
    s2_cs_threshold : float
        Cloud Score+ ``cs_cdf`` threshold (0.5-0.65 typical, higher = stricter).
    mask_snow : bool
        Mask snow/ice (Landsat QA bit 5, Sentinel-2 SCL class 11).
    resample : {None, "bilinear", "bicubic"}
        Resampling of optical bands when warping scenes to the grid
        (None = nearest neighbour).
    use_harmonized_landsat_s2 : bool
        False (default): Landsat Collection 2 L2 and Sentinel-2 L2A as above.
        True: NASA HLS v2.0 instead — ``NASA/HLS/HLSL30/v002`` (Landsat 8/9)
        and ``NASA/HLS/HLSS30/v002`` (Sentinel-2), both 30 m, BRDF-normalised
        and bandpass-adjusted to Landsat OLI, masked with the HLS ``Fmask``
        (cloud, adjacent cloud, shadow, plus snow with ``mask_snow``).
        Only L8 / L9 and Sentinel-2 can be selected; ``s2_cs_threshold`` is
        not used. Sentinel-2 nir = B8A is the bandpass-adjusted band (B8 and
        the red-edge bands are not adjusted).
    res, path_out, layout, tile_size, n_workers, max_retries, showProgress
        Options shared by every eetool function — see :func:`eetool.get`."""


def ee_get_landsat_s2_stm(
    reference: GridLike,
    start_date,
    end_date,
    percentiles: Sequence[float] = (0.5,),
    sensors: Sequence[str] | None = None,
    bands: Sequence[str] | None = None,
    max_scene_cloud: float | None = None,
    s2_nir: str = "B8A",
    s2_cs_threshold: float = 0.6,
    mask_snow: bool = True,
    resample: str | None = None,
    use_harmonized_landsat_s2: bool = False,
    *,
    res: float | None = None,
    path_out=None,
    layout: str = "stack",
    tile_size: int | None = None,
    n_workers: int = 4,
    max_retries: int = 5,
    showProgress: bool = False,
):
    product = LandsatS2STM(
        start_date, end_date, percentiles=percentiles, sensors=sensors, bands=bands,
        max_scene_cloud=max_scene_cloud, s2_nir=s2_nir, s2_cs_threshold=s2_cs_threshold,
        mask_snow=mask_snow, resample=resample,
        use_harmonized_landsat_s2=use_harmonized_landsat_s2,
    )
    return run(product, reference, res=res, path_out=path_out, layout=layout,
               tile_size=tile_size, n_workers=n_workers, max_retries=max_retries,
               showProgress=showProgress)


ee_get_landsat_s2_stm.__doc__ = """
    Cloud-masked per-pixel percentile composite (spectral-temporal metrics) of
    Landsat and/or Sentinel-2 surface reflectance.

    Parameters
    ----------
    reference : str | Path | GeoDataFrame | eetool.Grid
        Defines the output grid: a raster file (its extent and CRS), a vector
        file (``.gpkg``, ``.shp``, ``.geojson``, ...; the extent of all its
        features), a GeoDataFrame / GeoSeries, or an :class:`eetool.Grid`.
    start_date, end_date : str | datetime.date
        First and last day, BOTH INCLUSIVE: ``"20150101"`` / ``"2015-12-31"``.
    percentiles : sequence of float
        Fractions in [0, 1], e.g. ``[0.1, 0.5, 0.9]`` (0 / 1 = min / max).
        Output keeps the order given.
""" + _COMMON_DOC + """

    Returns
    -------
    RasterResult | str | list[str]
        ``path_out is None`` -> :class:`eetool.RasterResult` with ``data`` of
        shape (n_percentiles, H, W, n_bands), int16 = reflectance * 10000,
        NoData = -9999; ``result.times`` = percentile labels (``"p10"``, ...),
        ``result.channels`` = bands. Otherwise the GeoTIFF path(s).
"""


def ee_get_landsat_s2_te(
    reference: GridLike,
    start_date,
    end_date,
    time_step: int = 7,
    sensors: Sequence[str] | None = None,
    bands: Sequence[str] | None = None,
    reducer: str = "mean",
    max_scene_cloud: float | None = None,
    s2_nir: str = "B8A",
    s2_cs_threshold: float = 0.6,
    mask_snow: bool = True,
    resample: str | None = None,
    NoDataOut: int = DEFAULT_NODATA,
    use_harmonized_landsat_s2: bool = False,
    *,
    res: float | None = None,
    path_out=None,
    layout: str = "stack",
    tile_size: int | None = None,
    n_workers: int = 4,
    max_retries: int = 5,
    showProgress: bool = False,
):
    product = LandsatS2TE(
        start_date, end_date, time_step=time_step, reducer=reducer, NoDataOut=NoDataOut,
        sensors=sensors,
        bands=bands, max_scene_cloud=max_scene_cloud, s2_nir=s2_nir,
        s2_cs_threshold=s2_cs_threshold, mask_snow=mask_snow, resample=resample,
        use_harmonized_landsat_s2=use_harmonized_landsat_s2,
    )
    return run(product, reference, res=res, path_out=path_out, layout=layout,
               tile_size=tile_size, n_workers=n_workers, max_retries=max_retries,
               showProgress=showProgress)


ee_get_landsat_s2_te.__doc__ = """
    Temporal encoding: a regular time series of cloud-masked composites of
    Landsat and/or Sentinel-2 surface reflectance, one per ``time_step`` days.

    The period is cut into consecutive steps starting at ``start_date`` (the
    last step is cut at ``end_date`` and may be shorter; days left over only
    because of a leap year are added to the last step, so ``time_step=5`` gives
    73 steps in every year). Within each step all
    clear observations are combined with ``reducer`` (default mean). Pixels
    with no clear observation in a step — clouds, shadow, snow, saturation,
    or no scene at all in that step — are NoData (``NoDataOut``, default -9999).

    Parameters
    ----------
    reference : str | Path | GeoDataFrame | eetool.Grid
        Defines the output grid: a raster file (its extent and CRS), a vector
        file (``.gpkg``, ``.shp``, ``.geojson``, ...; the extent of all its
        features), a GeoDataFrame / GeoSeries, or an :class:`eetool.Grid`.
    start_date, end_date : str | datetime.date
        First and last day, BOTH INCLUSIVE: ``"20150101"`` / ``"2015-12-31"``.
    time_step : int
        Length of each step in days (e.g. 7 = weekly composites).
    reducer : {"mean", "median", "min", "max"}
        How clear observations within a step are combined.
    NoDataOut : int
        Value written where there is no data (default -9999). Any integer in
        the int16 range; values inside the valid reflectance range
        (-2000..16000 stored) trigger a warning because they can clash with
        real pixels.
""" + _COMMON_DOC + """

    Returns
    -------
    RasterResult | str | list[str]
        ``path_out is None`` -> :class:`eetool.RasterResult` with ``data`` of
        shape (n_steps, H, W, n_bands), int16 = reflectance * 10000,
        NoData = ``NoDataOut`` (``result.nodata``); ``result.times`` = first day of each step,
        ``result.channels`` = bands. Otherwise the GeoTIFF path(s).
"""


def ee_get_landsat_s2_raw(
    reference: GridLike,
    start_date,
    end_date,
    sensors: Sequence[str] | None = None,
    bands: Sequence[str] | None = None,
    max_scene_cloud: float | None = None,
    s2_nir: str = "B8A",
    s2_cs_threshold: float = 0.6,
    mask_snow: bool = True,
    resample: str | None = None,
    NoDataOut: int = DEFAULT_NODATA,
    use_harmonized_landsat_s2: bool = False,
    *,
    res: float | None = None,
    path_out=None,
    layout: str = "stack",
    tile_size: int | None = None,
    n_workers: int = 4,
    max_retries: int = 5,
    showProgress: bool = False,
):
    product = LandsatS2Raw(
        start_date, end_date, NoDataOut=NoDataOut, sensors=sensors, bands=bands,
        max_scene_cloud=max_scene_cloud, s2_nir=s2_nir, s2_cs_threshold=s2_cs_threshold,
        mask_snow=mask_snow, resample=resample,
        use_harmonized_landsat_s2=use_harmonized_landsat_s2,
    )
    return run(product, reference, res=res, path_out=path_out, layout=layout,
               tile_size=tile_size, n_workers=n_workers, max_retries=max_retries,
               showProgress=showProgress)


ee_get_landsat_s2_raw.__doc__ = """
    Every Landsat and/or Sentinel-2 scene that touches the reference, scaled
    and cloud-masked exactly as in :func:`ee_get_landsat_s2_te` but not
    composited, with the date and sensor of each image.

    No scene is merged or dropped: an overpass that covers the area with two
    scenes gives two images with the same date and sensor, and a scene
    without any clear pixel is all NoData. The number of images therefore
    depends on the area and the period.

    Parameters
    ----------
    reference : str | Path | GeoDataFrame | eetool.Grid
        Defines the output grid, see :func:`ee_get_landsat_s2_te`.
    start_date, end_date : str | datetime.date
        First and last day, BOTH INCLUSIVE: ``"20150101"`` / ``"2015-12-31"``.
    NoDataOut : int
        Value written where there is no data (default -9999).
""" + _COMMON_DOC + """

    Returns
    -------
    RasterResult | str | list[str]
        ``path_out is None`` -> :class:`eetool.RasterResult` with ``data`` of
        shape (n_images, H, W, n_bands), int16 = reflectance * 10000, in order
        of acquisition; ``result.dates`` = ``["YYYYMMDD", ...]``,
        ``result.sensors`` = ``["L8", "S2A", ...]``, ``result.times`` = unique
        labels ``"<date>_<sensor>_<tile>"`` (tile = MGRS tile, or WRS path and
        row). Otherwise the GeoTIFF path(s); the lists are stored in the tags
        ``eetool_dates`` and ``eetool_sensors``.
"""

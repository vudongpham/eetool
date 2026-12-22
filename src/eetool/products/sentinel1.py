"""
Sentinel-1 GRD (COPERNICUS/S1_GRD, IW mode, backscatter in dB) composites
one per ``time_step`` days: (time step, H, W, polarisation).

Storage: uint16 linear mapping of ``db_range`` (default -40..10 dB) onto
0..65534, NoData = 65535 (~0.0008 dB step). ``RasterResult.decode()`` or
:func:`dequantize_s1` gives float32 dB back.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Sequence

from ..core import (Encoding, Product, check_resample, register, resolve_period, run,
                    split_period)
from ..core.grid import GridLike

COLLECTION = "COPERNICUS/S1_GRD"
POLARIZATIONS = ("VV", "VH", "HH", "HV")
REDUCERS = ("mean", "median", "min", "max")
DEFAULT_DB_RANGE = (-40.0, 10.0)
_LN10 = 2.302585092994046


def s1_encoding(db_range=DEFAULT_DB_RANGE) -> Encoding:
    return Encoding.from_range(float(db_range[0]), float(db_range[1]), dtype="uint16")


def quantize_s1(x_db, db_range=DEFAULT_DB_RANGE):
    """float dB -> uint16 (values outside db_range are clipped, NaN -> 65535)."""
    return s1_encoding(db_range).encode(x_db)


def dequantize_s1(q, db_range=DEFAULT_DB_RANGE):
    """uint16 -> float32 dB; 65535 -> NaN."""
    return s1_encoding(db_range).decode(q)


def _parse_orbit(orbit):
    if orbit is None:
        return None
    o = str(orbit).strip().upper()
    if o in ("BOTH", "ALL", "ANY", ""):
        return None
    if o in ("ASC", "ASCENDING", "A"):
        return "ASCENDING"
    if o in ("DESC", "DESCENDING", "D"):
        return "DESCENDING"
    raise ValueError(f"orbit must be 'ASCENDING', 'DESCENDING' or 'BOTH', got {orbit!r}")


@register
class S1Composite(Product):
    """Sentinel-1 GRD backscatter composites per time step."""

    name = "s1_composite"
    default_res = 10

    def __init__(
        self,
        start_date,
        end_date,
        polarizations: Sequence[str] = ("VV",),
        orbit: str | None = "ASCENDING",
        time_step: int | None = 10,
        reducer: str = "mean",
        linear: bool = False,
        relative_orbits: Sequence[int] | None = None,
        platforms: Sequence[str] | None = None,
        mask_border_noise: bool = True,
        db_range: tuple[float, float] = DEFAULT_DB_RANGE,
        resample: str | None = None,
    ):
        self.period = resolve_period(start_date, end_date)
        self.windows = split_period(self.period, time_step)
        self.time_step = time_step

        pols = [polarizations] if isinstance(polarizations, str) else list(polarizations)
        pols = list(dict.fromkeys(p.upper() for p in pols))
        bad = [p for p in pols if p not in POLARIZATIONS]
        if not pols or bad:
            raise ValueError(f"polarizations must be a subset of {POLARIZATIONS}, got {polarizations}")
        self.polarizations = pols

        self.orbit = _parse_orbit(orbit)
        if reducer not in REDUCERS:
            raise ValueError(f"reducer must be one of {REDUCERS}")
        self.reducer = reducer
        self.linear = bool(linear)
        self.relative_orbits = None if relative_orbits is None else [int(r) for r in (
            [relative_orbits] if isinstance(relative_orbits, int) else relative_orbits)]
        if platforms is None:
            self.platforms = None
        else:
            plats = [platforms] if isinstance(platforms, str) else list(platforms)
            # accept "A", "S1A", "Sentinel-1A"
            self.platforms = [str(p).upper().replace("SENTINEL-1", "").replace("S1", "")
                              for p in plats]
        self.mask_border_noise = mask_border_noise
        self.db_range = (float(db_range[0]), float(db_range[1]))
        self.encoding = s1_encoding(self.db_range)
        self.resample = check_resample(resample)

    @property
    def times(self) -> list[str]:
        """Start date (ISO) of every time step."""
        return [w.start.isoformat() for w in self.windows]

    @property
    def channels(self) -> list[str]:
        return list(self.polarizations)

    def metadata(self) -> dict:
        return {
            "collection": COLLECTION,
            "polarizations": ",".join(self.polarizations),
            "orbit": self.orbit or "BOTH",
            "time_step_days": self.time_step if self.time_step else self.period.days,
            "reducer": self.reducer + (" (linear power)" if self.linear and self.reducer == "mean" else ""),
            "start_date": self.period.start.isoformat(),
            "end_date": (self.period.end - timedelta(days=1)).isoformat(),
            "units": "dB",
        }

    def collection(self, region):
        """Filtered (not yet windowed) collection with the selected polarisations."""
        import ee

        coll = (ee.ImageCollection(COLLECTION)
                .filterBounds(region)
                .filterDate(self.period.start.isoformat(), self.period.end.isoformat())
                .filter(ee.Filter.eq("instrumentMode", "IW")))
        for p in self.polarizations:
            coll = coll.filter(ee.Filter.listContains("transmitterReceiverPolarisation", p))
        if self.orbit:
            coll = coll.filter(ee.Filter.eq("orbitProperties_pass", self.orbit))
        if self.relative_orbits:
            coll = coll.filter(ee.Filter.inList("relativeOrbitNumber_start", self.relative_orbits))
        if self.platforms:
            coll = coll.filter(ee.Filter.inList("platform_number", self.platforms))
        return coll

    def _prep(self, image):
        img = image.select(self.polarizations)
        # Low-value artefacts at swath edges (Earth Engine S1 guide)
        clean = img.gte(-30) if self.mask_border_noise else None
        if clean is not None:
            img = img.updateMask(clean)
        # Masked already, so that noise is not blended into its neighbours. Passing
        # the mask again removes the pixels that interpolation fills in.
        # Interpolate in dB also with linear=True: bicubic overshoots to negative power.
        if self.resample != "average":
            img = self.resampled(img, clean)
        if self.linear:
            img = img.multiply(0.1 * _LN10).exp()  # 10 ** (dB / 10), keeps band names
        if self.resample == "average":  # in linear power with linear=True
            img = self.resampled(img)
        return img.copyProperties(image, ["system:time_start"])

    def build_image(self, region):
        import ee

        coll = self.collection(region).map(lambda im: ee.Image(self._prep(im)))
        n_pol = len(self.polarizations)
        per_window = []
        for w in self.windows:
            sub = coll.filterDate(w.start.isoformat(), w.end.isoformat())
            names = [f"{p}_{w.start.isoformat()}" for p in self.polarizations]
            reduced = getattr(sub, self.reducer)()
            if self.linear:
                reduced = reduced.log10().multiply(10)
            empty = (ee.Image.constant([0] * n_pol).rename(names)
                     .updateMask(ee.Image.constant(0)))
            per_window.append(ee.Image(ee.Algorithms.If(
                sub.size().gt(0), reduced.select(self.polarizations, names), empty)))
        # time-major: all polarisations of window 0, then window 1, ...
        return ee.Image.cat(per_window)

    def prepare(self, grid, verbose=True):
        if not verbose:
            return
        import ee

        coll = self.collection(grid.ee_geometry())
        info = ee.Dictionary({
            "n": coll.size(),
            "pass": coll.aggregate_histogram("orbitProperties_pass"),
            "platform": coll.aggregate_histogram("platform_number"),
        }).getInfo()
        print(f"[eetool] {info['n']} Sentinel-1 scene(s); orbit pass {info['pass']}, "
              f"platform {info['platform']}; {len(self.windows)} time step(s) x "
              f"{len(self.polarizations)} polarisation(s)")


def ee_get_s1_composite(
    reference: GridLike,
    start_date,
    end_date,
    polarizations: Sequence[str] = ("VV",),
    orbit: str | None = "ASCENDING",
    time_step: int | None = 10,
    reducer: str = "mean",
    linear: bool = False,
    relative_orbits: Sequence[int] | None = None,
    platforms: Sequence[str] | None = None,
    mask_border_noise: bool = True,
    db_range: tuple[float, float] = DEFAULT_DB_RANGE,
    *,
    res: float | None = None,
    resample: str | None = None,
    path_out=None,
    layout: str = "stack",
    tile_size: int | None = None,
    n_workers: int = 4,
    max_retries: int = 5,
    showProgress: bool = False,
):
    """
    Sentinel-1 GRD backscatter composites, one per ``time_step`` days
    (e.g. 10-day means over a year).

    Parameters
    ----------
    reference : str | Path | GeoDataFrame | eetool.Grid
        Defines the output grid: a raster file (its extent and CRS), a vector
        file (``.gpkg``, ``.shp``, ``.geojson``, ...; the extent of all its
        features), a GeoDataFrame / GeoSeries, or an :class:`eetool.Grid`.
    start_date, end_date : str | datetime.date
        First and last day, BOTH INCLUSIVE: ``"20240101"`` / ``"2024-12-31"``.
    polarizations : sequence of str
        Any of "VV", "VH", "HH", "HV". Only scenes having all of them are used.
    orbit : {"ASCENDING", "DESCENDING", "BOTH"}
    time_step : int or None
        Days per step (same meaning as in ``ee_get_landsat_s2_te``), starting
        at ``start_date``; the last step is cut at ``end_date``, and days left
        over only because of a leap year are added to it. ``None`` =
        one composite over the whole period.
    reducer : {"mean", "median", "min", "max"}
    linear : bool
        Average in linear power instead of dB (only changes ``reducer="mean"``
        and ``resample="average"``).
    relative_orbits : sequence of int, optional
        Keep only these relative orbit numbers (consistent viewing geometry).
    platforms : sequence of str, optional
        e.g. ``["A", "C"]`` for Sentinel-1A and 1C.
    mask_border_noise : bool
        Mask values below -30 dB (swath-edge noise) in every scene.
    db_range : (float, float)
        dB range mapped onto uint16 for storage.
    res, resample, path_out, layout, tile_size, n_workers, max_retries, showProgress
        Options shared by all eetool functions (default res: 10 m);
        see :func:`eetool.get`.

    Returns
    -------
    RasterResult | str | list[str]
        ``path_out is None`` -> :class:`eetool.RasterResult` with ``data`` of
        shape (n_steps, H, W, n_polarizations) uint16; ``result.times`` =
        first day of each step, ``result.channels`` = polarisations;
        ``result.decode()`` -> float32 dB. Otherwise the GeoTIFF path(s).
    """
    product = S1Composite(
        start_date, end_date, polarizations=polarizations,
        orbit=orbit, time_step=time_step, reducer=reducer, linear=linear,
        relative_orbits=relative_orbits, platforms=platforms,
        mask_border_noise=mask_border_noise, db_range=db_range, resample=resample,
    )
    return run(product, reference, res=res, path_out=path_out, layout=layout,
               tile_size=tile_size, n_workers=n_workers, max_retries=max_retries,
               showProgress=showProgress)

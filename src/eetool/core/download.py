"""
Generic tiled downloader shared by every product.

The grid is split into tiles; each tile is fetched with
``ee.data.computePixels`` (exact output grid, no reprojection guesswork),
in parallel, with retries. Each tile comes back as a (time * channel, h, w)
band stack and is reshaped to (time, h, w, channel). Tiles are assembled in
memory (-> :class:`RasterResult` with a 4-D array) or streamed straight into
GeoTIFF(s), see :mod:`eetool.core.io` for the file layouts.
"""

from __future__ import annotations

import os
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Union

import numpy as np

from .grid import Grid, GridLike, Tile, resolve_grid
from .io import LAYOUTS, RasterWriter
from .product import Product, get_product
from .result import RasterResult

#: Earth Engine's computePixels limit. EE counts (dtype size + 1) bytes per
#: value, whatever the dtype and mask: int16 = 3, uint16 = 3, float32 = 5.
EE_REQUEST_LIMIT = 48 * 1024 ** 2
#: budget used to size tiles (a margin below the limit)
MAX_REQUEST_BYTES = int(EE_REQUEST_LIMIT * 0.9)

#: bands per request. Earth Engine allows 1024, but numpy refuses to load the
#: answer above ~550 (its header grows past 10,000 characters).
MAX_REQUEST_BANDS = 500

# Error messages that will not go away by retrying.
_NON_RETRYABLE = (
    "not found",
    "did not match any bands",
    "does not have",
    "invalid argument",
    "unrecognized argument",
    "permission",
    "not authorized",
    "please authorize",
    "not been initialized",
    "no project found",
    "total request size",
    "memory limit exceeded",
)

# Errors that a smaller tile avoids: the tile is split in four and retried.
_TOO_LARGE = ("total request size", "memory limit exceeded")

DOWNLOAD_OPTIONS = ("res", "path_out", "layout", "tile_size", "n_workers", "max_retries",
                    "showProgress")


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return not any(s in msg for s in _NON_RETRYABLE)


def fetch_pixels(image, band_ids, grid_request, max_retries=5):
    """One computePixels call -> (bands, h, w) array, with exponential back-off."""
    import ee

    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": list(band_ids),
        "grid": grid_request,
    }
    for attempt in range(max_retries + 1):
        try:
            arr = ee.data.computePixels(request)
            # structured array (h, w) with one field per band -> (bands, h, w)
            return np.stack([arr[b] for b in band_ids], axis=0)
        except (ee.EEException, OSError, TimeoutError) as exc:
            if attempt == max_retries or not _is_retryable(exc):
                raise
            time.sleep(min(2 ** attempt, 60) * (0.75 + 0.5 * random.random()))


def _is_too_large(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in _TOO_LARGE)


def max_tile_size(n_bands: int, itemsize: int) -> int:
    """Largest square tile side (pixels, multiple of 16 when >= 16) whose
    ``computePixels`` request stays under the Earth Engine size limit."""
    side = int(np.sqrt(MAX_REQUEST_BYTES / (n_bands * (itemsize + 1))))
    return side // 16 * 16 if side >= 16 else max(1, side)


def choose_tile_size(requested: int | None, default: int, n_bands: int, itemsize: int) -> int:
    """
    ``requested=None`` -> ``default``, shrunk to fit the request limit (silent).
    An explicit ``requested`` that is too large is shrunk with a warning.
    """
    limit = max_tile_size(n_bands, itemsize)
    if requested is None:
        return min(default, limit)
    requested = int(requested)
    if requested < 1:
        raise ValueError("tile_size must be >= 1")
    if requested > limit:
        warnings.warn(
            f"tile_size={requested} with {n_bands} bands exceeds the Earth Engine "
            f"request limit; using tile_size={limit}.", stacklevel=4,
        )
        return limit
    return requested


def _split(tile: Tile) -> list[Tile]:
    """Split a tile in four (or two, if it is one pixel thin)."""
    h1, w1 = (tile.height + 1) // 2, (tile.width + 1) // 2
    rows = [(tile.row, h1), (tile.row + h1, tile.height - h1)] if tile.height > 1 \
        else [(tile.row, 1)]
    cols = [(tile.col, w1), (tile.col + w1, tile.width - w1)] if tile.width > 1 \
        else [(tile.col, 1)]
    return [Tile(r, c, h, w) for r, h in rows for c, w in cols]


def _fmt_seconds(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def _progress(done, total, t0, width=30):
    """One-line progress bar, redrawn in place: [#####-----]  12/40 tiles  30%  00:12<00:28"""
    elapsed = time.time() - t0
    frac = done / total if total else 1.0
    eta = elapsed / done * (total - done) if done else 0.0
    bar = "#" * int(round(frac * width))
    sys.stdout.write(f"\r[eetool] [{bar:-<{width}}] {done:>{len(str(total))}}/{total} tiles "
                     f"{frac:4.0%}  {_fmt_seconds(elapsed)}<{_fmt_seconds(eta)}")
    sys.stdout.flush()


def run(
    product: Product,
    reference: GridLike,
    *,
    res: float | None = None,
    path_out: str | os.PathLike | None = None,
    layout: str = "stack",
    tile_size: int | None = None,
    n_workers: int = 4,
    max_retries: int = 5,
    showProgress: bool = False,
) -> Union[RasterResult, str, list]:
    """
    Download ``product`` on the grid of ``reference``.

    Returns a :class:`RasterResult` whose ``data`` is (time, H, W, channel)
    when ``path_out`` is None. Otherwise streams the tiles to disk without
    holding the whole array in memory and returns the GeoTIFF path
    (``layout="stack"``) or list of paths (``layout="per_time"``: one file
    per time step; ``layout="per_band"``: one file per channel).

    ``tile_size=None`` picks the tile side automatically: ``product.default_tile``
    (256), shrunk so that one request (time * channel bands, at most
    ``MAX_REQUEST_BANDS`` at a time) fits the Earth Engine limit. A tile Earth Engine still refuses as too large (request size
    or memory) is split in four and fetched again.

    ``showProgress=True`` prints the grid size, scene counts and a progress
    bar of the tiles received from Earth Engine; ``False`` (default) prints
    nothing and skips the extra scene-count queries.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if res is None and not isinstance(reference, Grid):
        res = product.default_res
    grid = resolve_grid(reference, res)

    product.discover(grid)
    times, channels = list(product.times), list(product.channels)
    time_info = product.time_info
    n_t, n_c = len(times), len(channels)
    n_bands = n_t * n_c
    if n_bands == 0:
        raise ValueError(f"{product!r} has no output bands")
    band_ids = [f"b{i:04d}" for i in range(n_bands)]
    itemsize = np.dtype(product.encoding.dtype).itemsize
    # more bands than one request can hold: several requests per tile
    chunks = [band_ids[i:i + MAX_REQUEST_BANDS] for i in range(0, n_bands, MAX_REQUEST_BANDS)]
    tile_size = choose_tile_size(tile_size, product.default_tile, len(chunks[0]), itemsize)
    tiles = grid.tiles(tile_size)

    if showProgress:
        size_mb = grid.width * grid.height * n_bands * itemsize / 1024 ** 2
        print(f"[eetool] {product.name}: {n_t} time(s) x {n_c} channel(s), grid "
              f"{grid.width} x {grid.height} px @ {grid.res:g}, "
              f"{len(tiles)} tiles of {tile_size} px, ~{size_mb:,.0f} MB "
              f"{product.encoding.dtype}")

    product.prepare(grid, showProgress)

    tags = {"eetool_product": product.name, **product.metadata()}

    def fetch_tile(tile):
        """(time * channel, h, w); a tile Earth Engine finds too large is split."""
        image = product.request_image(grid, tile, band_ids)
        try:
            parts = [fetch_pixels(image, ids, grid.tile_grid_request(tile), max_retries)
                     for ids in chunks]
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        except Exception as exc:
            if not _is_too_large(exc) or tile.height * tile.width == 1:
                raise
        out = np.empty((n_bands, tile.height, tile.width), dtype=product.encoding.dtype)
        for sub in _split(tile):
            r, c = sub.row - tile.row, sub.col - tile.col
            out[:, r:r + sub.height, c:c + sub.width] = fetch_tile(sub)
        return out

    def work(tile):
        try:
            data = fetch_tile(tile)
        except Exception as exc:
            raise RuntimeError(f"Tile {tile} failed: {exc}") from exc
        # (time * channel, h, w), time-major -> (time, h, w, channel)
        return tile, data.reshape(n_t, n_c, tile.height, tile.width).transpose(0, 2, 3, 1)

    def iterate():
        t0 = time.time()
        if showProgress:
            _progress(0, len(tiles), t0)
        with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as pool:
            futures = [pool.submit(work, t) for t in tiles]
            try:
                for done, fut in enumerate(as_completed(futures), start=1):
                    yield fut.result()
                    if showProgress:
                        _progress(done, len(tiles), t0)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
            finally:
                if showProgress:
                    print()

    if path_out is None:
        out = np.full((n_t, grid.height, grid.width, n_c), product.encoding.nodata,
                      dtype=product.encoding.dtype)
        for t, data in iterate():
            out[:, t.row:t.row + t.height, t.col:t.col + t.width, :] = data
        return RasterResult(out, times, channels, grid, product.encoding, product.name, tags,
                            time_info)

    with RasterWriter(path_out, grid, times, channels, product.encoding, tags,
                      layout=layout, time_info=time_info) as writer:
        for t, data in iterate():
            writer.write(t.row, t.col, data)
        paths = writer.close()
    if showProgress:
        print(f"[eetool] wrote {paths[0]}" if len(paths) == 1
              else f"[eetool] wrote {len(paths)} files: {paths[0]} ... {paths[-1]}")
    return paths[0] if layout == "stack" else paths


def get(product, reference: GridLike, **kwargs):
    """
    Get any registered product by name (or a :class:`Product` instance).

    Keyword arguments named in ``DOWNLOAD_OPTIONS`` (``res``, ``path_out``,
    ``layout``, ``tile_size``, ``n_workers``, ``max_retries``, ``showProgress``) control the
    download; all others are passed to the product's constructor::

        eetool.get("s1_composite", "ref.tif", start_date="20240101",
                        end_date="20241231",
                        polarizations=["VV", "VH"], path_out="s1.tif")

    Every eetool product also takes ``resample``: how source pixels are warped
    to the grid. ``None`` (default) is nearest neighbour, ``"bilinear"`` and
    ``"bicubic"`` interpolate the nearest few pixels (quality masks stay nearest
    neighbour), and ``"average"`` is the mean of all valid source pixels inside
    each output pixel, the one to use for ``res`` coarser than the data.
    """
    options = {k: kwargs.pop(k) for k in list(kwargs) if k in DOWNLOAD_OPTIONS}
    if isinstance(product, str):
        product = get_product(product)(**kwargs)
    elif kwargs:
        raise TypeError(f"Unexpected arguments for a Product instance: {sorted(kwargs)}")
    if not isinstance(product, Product):
        raise TypeError("product must be a registered name or a Product instance")
    return run(product, reference, **options)


#: old name of :func:`get`
download = get

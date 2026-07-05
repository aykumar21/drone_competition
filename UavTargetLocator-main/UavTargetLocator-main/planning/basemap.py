"""Satellite basemap: fetch + stitch Esri World Imagery tiles for a bbox.

Single responsibility: the only network-touching module of the planning
package. Tiles are cached on disk so repeated renders are offline. The
imagery is used for mission visualisation only; keep the attribution
string on any published figure.
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ATTRIBUTION = "Imagery: Esri World Imagery (Esri, Maxar, Earthstar Geographics)"
_TILE = 256


def _global_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """WGS84 -> global Web-Mercator pixel coordinates at a zoom level."""
    world = _TILE * (1 << zoom)
    x = (lon + 180.0) / 360.0 * world
    siny = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + siny) / (1 - siny)) / (4 * math.pi)) * world
    return x, y


@dataclass
class Basemap:
    image: Image.Image
    zoom: int
    origin_px: tuple[float, float]  # global pixel of image top-left

    def to_pixel(self, lat: float, lon: float) -> tuple[float, float]:
        gx, gy = _global_px(lat, lon, self.zoom)
        return gx - self.origin_px[0], gy - self.origin_px[1]

    def meters_per_pixel(self, lat: float) -> float:
        return (
            156543.03392 * math.cos(math.radians(lat)) / (1 << self.zoom)
        )


def fetch_basemap(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    zoom: int,
    cache_dir: str | Path,
) -> Basemap:
    cache = Path(cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)

    x0, y1 = _global_px(lat_min, lon_min, zoom)   # note: y grows southward
    x1, y0 = _global_px(lat_max, lon_max, zoom)
    tx0, tx1 = int(x0 // _TILE), int(x1 // _TILE)
    ty0, ty1 = int(y0 // _TILE), int(y1 // _TILE)

    mosaic = Image.new(
        "RGB", ((tx1 - tx0 + 1) * _TILE, (ty1 - ty0 + 1) * _TILE)
    )
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            tile_file = cache / f"esri_{zoom}_{tx}_{ty}.jpg"
            if not tile_file.exists():
                req = urllib.request.Request(
                    TILE_URL.format(z=zoom, y=ty, x=tx),
                    headers={"User-Agent": "uav-target-locator-planning/0.1"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    tile_file.write_bytes(resp.read())
            with Image.open(tile_file) as tile:
                mosaic.paste(tile.convert("RGB"), ((tx - tx0) * _TILE, (ty - ty0) * _TILE))
    return Basemap(mosaic, zoom, (tx0 * _TILE, ty0 * _TILE))

"""Region, 1-degree cell and depth band for an image or section."""
from __future__ import annotations

import math
from typing import Optional, Tuple

# Approximate boxes, not survey strata: Georges Bank is east of 69.9 W and
# north of 40.4 N; Southern New England is the rest north of 40.2 N.
GB_LON_MIN, GB_LAT_MIN, SNE_LAT_MIN = -69.9, 40.4, 40.2

DEPTH_BANDS = {
    "GB": [(None, 50, "<=50"), (50, 70, "50-70"), (70, 90, "70-90"), (90, None, ">90")],
    "MAB": [(None, 50, "<=50"), (50, 70, "50-70"), (70, None, ">70")],
    "SNE": [(None, 50, "<=50"), (50, None, ">50")],
}


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def region_of(lat, lon) -> Optional[str]:
    if not (_ok(lat) and _ok(lon)):
        return None
    if lon > GB_LON_MIN and lat > GB_LAT_MIN:
        return "GB"
    if lat > SNE_LAT_MIN:
        return "SNE"
    return "MAB"


def cell_of(lat, lon) -> Tuple[Optional[int], Optional[int]]:
    if not (_ok(lat) and _ok(lon)):
        return None, None
    return math.floor(lat), math.floor(lon)


def depth_band(region, depth) -> Optional[str]:
    if region not in DEPTH_BANDS or not _ok(depth):
        return None
    for lo, hi, name in DEPTH_BANDS[region]:
        if (lo is None or depth > lo) and (hi is None or depth <= hi):
            return name
    return None

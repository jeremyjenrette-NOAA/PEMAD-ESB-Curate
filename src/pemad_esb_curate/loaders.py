"""Turn the existing training files (a dataset_split CSV plus a ground-truth
CSV) into rows for the local database.

Pure functions only: no database here, so the mapping can be tested without
Postgres. `db.write_annotation_set` writes what `build_annotation_set` returns.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from . import geo, taxa

# Ground-truth column spellings seen so far, mapped onto one set.
GT_COLUMNS = {
    "imagename": "imagename", "tlx": "x1", "tly": "y1", "brx": "x2", "bry": "y2",
    "classname": "label",
}

# dataset_split columns -> images columns
SPLIT_TO_IMAGE = {
    "latitude": "lat", "longitude": "lon", "altitude": "altitude_m",
    "bottom_depth": "bottom_depth_m", "field_of_view_sq_meter": "fov_m2",
    "millimeter_per_pixel": "mm_per_px", "ctd_temperature_celsius": "temperature_c",
    "fluorometer_backscatter_ntu": "backscatter_ntu", "platform": "platform",
    "cruise": "cruise_id",
}


def _clean(v):
    """NaN -> None, numpy scalars -> plain Python."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
    return v


def parse_imagename(imagename: str) -> Dict:
    """'202203.20220515.040027999.2549.png' -> cruise prefix, year, UTC timestamp."""
    parts = Path(imagename).name.split(".")
    out = {"cruise_prefix": None, "year": None, "ts": None}
    if len(parts) >= 3:
        out["cruise_prefix"] = parts[0]
        try:
            out["year"] = int(parts[1][:4])
            t = parts[2]
            out["ts"] = datetime.strptime(parts[1] + t[:6], "%Y%m%d%H%M%S").replace(
                microsecond=int(t[6:9].ljust(3, "0")) * 1000 if t[6:9].isdigit() else 0,
                tzinfo=timezone.utc)
        except (ValueError, IndexError):
            pass
    return out


def read_ground_truth(path) -> pd.DataFrame:
    """Read a ground-truth CSV in either known layout into imagename, x1, y1, x2, y2, label."""
    df = pd.read_csv(path)
    df = df.rename(columns={c: GT_COLUMNS[c.lower()] for c in df.columns if c.lower() in GT_COLUMNS})
    missing = {"imagename", "x1", "y1", "x2", "y2", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["_row"] = range(len(df))
    return df


@dataclass
class AnnotationSet:
    system: str
    dataset: str
    images: List[Dict] = field(default_factory=list)
    annotations: List[Dict] = field(default_factory=list)
    status: List[Dict] = field(default_factory=list)
    splits: List[Dict] = field(default_factory=list)
    problems: Counter = field(default_factory=Counter)
    unmapped_labels: Counter = field(default_factory=Counter)
    gt_images_without_split: List[str] = field(default_factory=list)
    images_not_on_disk: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{self.dataset} ({self.system}): {len(self.images)} images, "
            f"{len(self.annotations)} boxes, {len(self.splits)} split rows",
        ]
        by_label = Counter(a["label"] for a in self.annotations)
        lines.append("  boxes by label: " + ", ".join(f"{k} {v}" for k, v in sorted(by_label.items())))
        if self.unmapped_labels:
            lines.append(f"  UNMAPPED labels (boxes skipped): {dict(self.unmapped_labels)}")
        if self.problems:
            lines.append(f"  skipped boxes: {dict(self.problems)}")
        if self.gt_images_without_split:
            lines.append(f"  {len(self.gt_images_without_split)} images have boxes but no split row "
                         f"(loaded without metadata or split): {self.gt_images_without_split[:5]}...")
        if self.images_not_on_disk:
            lines.append(f"  {len(self.images_not_on_disk)} images not found under the image folder")
        return "\n".join(lines)


def training_side(year) -> str:
    """Eye the annotated training images were cut from: right in 2024, left otherwise."""
    try:
        return "right" if int(_clean(year)) == 2024 else "left"
    except (TypeError, ValueError):
        return "left"


def build_annotation_set(system: str, dataset: str, split: pd.DataFrame, gt: pd.DataFrame,
                         gt_file: str, image_dir: Optional[Path] = None,
                         image_root: Optional[Path] = None, on_disk: Optional[Iterable[str]] = None,
                         sha1: bool = False, stereo_side: Optional[str] = None) -> AnnotationSet:
    """Rows for one existing training set.

    Every image in the split table (positives and empties) and every image in
    the ground truth is marked complete for `system`: these sets were
    annotated in full for that system, and only for that system.
    """
    if system not in ("crab", "star"):
        raise ValueError("system must be 'crab' or 'star'")
    out = AnnotationSet(system=system, dataset=dataset)
    names_on_disk = set(on_disk) if on_disk is not None else (
        {p.name for p in image_dir.iterdir()} if image_dir and image_dir.is_dir() else set())

    def rel_path(name):
        if name not in names_on_disk or image_dir is None:
            return None
        p = image_dir / name
        if image_root is not None:
            try:
                return str(p.relative_to(image_root))
            except ValueError:
                pass
        return str(p)

    split = split.drop_duplicates("imagename")
    seen = set()
    for row in split.to_dict("records"):
        name = row["imagename"]
        seen.add(name)
        out.images.append(_image_row(name, row, rel_path(name), image_dir, sha1))
        out.splits.append({"imagename": name, "split": row.get("dataset"),
                           "transect_block_id": _clean(row.get("transect_block_id"))})

    for name in sorted(set(gt["imagename"]) - seen):
        out.gt_images_without_split.append(name)
        out.images.append(_image_row(name, {}, rel_path(name), image_dir, sha1))
        seen.add(name)

    year_of = {img["imagename"]: img["year"] for img in out.images}
    side_of = lambda name: stereo_side or training_side(year_of.get(name))
    for name in seen:
        out.status.append({"imagename": name, "system": system, "complete": True,
                           "completed_by": f"original annotation ({dataset})", "stereo_side": side_of(name)})
        if names_on_disk and name not in names_on_disk:
            out.images_not_on_disk.append(name)

    for row in gt.to_dict("records"):
        label = taxa.normalize_label(row["label"])
        if label is None:
            out.unmapped_labels[row["label"]] += 1
            continue
        if taxa.labels()[label]["system"] != system:
            out.problems[f"label of the other system: {label}"] += 1
            continue
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (x2 > x1 and y2 > y1):
            out.problems["zero or negative size box"] += 1
            continue
        out.annotations.append({
            "imagename": row["imagename"], "label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "source": "manual_original", "source_key": f"{dataset}:{Path(gt_file).name}:{row['_row']}",
            "annotator": None, "stereo_side": side_of(row["imagename"]),
        })
    return out


def _image_row(name: str, row: Dict, rel: Optional[str], image_dir: Optional[Path], sha1: bool) -> Dict:
    parsed = parse_imagename(name)
    img = {"imagename": name, "year": parsed["year"], "ts": parsed["ts"], "rel_path": rel, "sha1": None}
    for src, dst in SPLIT_TO_IMAGE.items():
        img[dst] = _clean(row.get(src))
    if img["cruise_id"] is not None:
        img["cruise_id"] = str(img["cruise_id"])
    if _clean(row.get("year")) is not None:
        img["year"] = int(row["year"])
    img["region"] = geo.region_of(img["lat"], img["lon"])
    img["cell_lat"], img["cell_lon"] = geo.cell_of(img["lat"], img["lon"])
    if sha1 and rel and image_dir is not None:
        img["sha1"] = file_sha1(image_dir / name)
    return img


def file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

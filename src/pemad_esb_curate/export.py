"""Training files from the database, in the layout ScalTrain reads.

For one system (crab or star):

- groundtruth_<system>.csv     imagename, tlx, tly, brx, bry, classname
    every accepted box on images marked complete for the system (original,
    confirmed and relabeled alike), classname in the taxonomy JSON's class
    names. Only complete images can teach the detector what is *not* an animal.
- dataset_split_<system>.csv   one row per complete image with its metadata and
    split. Images already in a dataset version keep that split; new ones get
    split "unassigned" for you to place (transect-block rule) before training.
- classifier_extra_<system>.csv  accepted boxes on images that are NOT complete
    (e.g. reviewed detections from a survey run): good for the classifier,
    unsafe for the detector.
- images_to_fetch_<system>.txt  gs:// paths of every exported image that is not
    in the earlier dataset version, for copying onto the training workstation.

Boxes are in the coordinates of one stereo eye (annotations.stereo_side): the
training images were cut from the left eye, except 2024 (right). A box counts
toward a complete image only if it is in the eye the image was completed in;
classifier_extra and dataset_split carry the eye so crops come from the right half.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

# Curate label -> class name used in the ScalTrain taxonomy JSONs
CLASS_NAME = {
    "Cancer_borealis": "jonah_crab", "Cancer_irroratus": "rock_crab", "Cancer": "cancer_sp",
    "Asterias_forbesi": "asterias_forbesi", "Asterias_vulgaris": "asterias_vulgaris",
    "Astropecten_americanus": "astropecten_americanus", "Leptasterias_tenera": "leptasterias_tenera",
    "Henricia": "henricia", "Sclerasterias": "sclerasterias",
    # a confirmed star of unknown genus: a real box for the detector, but the
    # classifier must treat it as unlabeled (ScalTrain has no such class yet)
    "Asteroidea": "asteroidea",
}

SPLIT_COLUMNS = {"imagename": "imagename", "year": "year", "lat": "latitude", "lon": "longitude",
                 "region": "region", "platform": "platform", "cruise_id": "cruise",
                 "altitude_m": "altitude", "bottom_depth_m": "bottom_depth", "fov_m2": "field_of_view_sq_meter",
                 "mm_per_px": "millimeter_per_pixel", "temperature_c": "ctd_temperature_celsius",
                 "backscatter_ntu": "fluorometer_backscatter_ntu", "section_id": "section_id"}


def export_training(conn, system: str, out_dir, base_dataset: Optional[str] = None,
                    habcam_base: Optional[str] = None) -> Dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q = lambda sql, p=None: pd.read_sql(sql, conn, params=p)

    # a box counts toward a complete image only in the eye the image was completed in
    boxes = q("""SELECT i.imagename, a.x1, a.y1, a.x2, a.y2, t.label, a.source, a.image_id, a.stereo_side,
                        COALESCE(st.complete AND st.stereo_side = a.stereo_side, FALSE) AS complete
                 FROM annotations a
                 JOIN taxa t USING (taxon_id)
                 JOIN images i USING (image_id)
                 LEFT JOIN image_status st ON st.image_id = a.image_id AND st.system = %(s)s
                 WHERE a.qa_status = 'accepted' AND t.system = %(s)s""", {"s": system})
    boxes["classname"] = boxes["label"].map(CLASS_NAME)
    unmapped = boxes[boxes["classname"].isna()]
    boxes = boxes[boxes["classname"].notna()]

    complete = q("""SELECT i.*, st.stereo_side, sp.split, sp.transect_block_id, dv.name AS dataset
                    FROM image_status st JOIN images i USING (image_id)
                    LEFT JOIN splits sp ON sp.image_id = i.image_id
                    LEFT JOIN dataset_versions dv ON dv.dataset_version_id = sp.dataset_version_id
                                                  AND dv.system = %(s)s
                    WHERE st.system = %(s)s AND st.complete""", {"s": system})
    # an image can sit in several dataset versions: keep the base one if given, else any
    if base_dataset:
        complete = complete.sort_values("dataset", key=lambda c: c != base_dataset)
    complete = complete.drop_duplicates("image_id")
    in_base = complete["dataset"].eq(base_dataset) if base_dataset else complete["dataset"].notna()
    complete["split"] = complete["split"].where(in_base, "unassigned")

    gt = boxes[boxes["complete"]]
    gt_out = gt.rename(columns={"x1": "tlx", "y1": "tly", "x2": "brx", "y2": "bry"})[
        ["imagename", "tlx", "tly", "brx", "bry", "classname"]]
    gt_out.to_csv(out / f"groundtruth_{system}.csv", index=False)

    n_boxes = gt.groupby("image_id").size()
    split = complete.rename(columns=SPLIT_COLUMNS)
    split["total_annotations"] = split["image_id"].map(n_boxes).fillna(0).astype(int)
    split["is_empty"] = split["total_annotations"].eq(0)
    split["dataset"] = complete["split"].values
    split["transect_block_id"] = complete["transect_block_id"].values
    for cls in sorted(set(CLASS_NAME.values())):
        if cls in set(gt["classname"]):
            counts = gt[gt["classname"] == cls].groupby("image_id").size()
            split[f"n_{cls}"] = split["image_id"].map(counts).fillna(0).astype(int)
    keep = [c for c in ["imagename", "year", "stereo_side", "is_empty", "total_annotations", "dataset",
                        "transect_block_id"]
            + [v for k, v in SPLIT_COLUMNS.items() if k not in ("imagename", "year")]
            + [c for c in split.columns if c.startswith("n_")] if c in split.columns]
    split[keep].to_csv(out / f"dataset_split_{system}.csv", index=False)

    extra = boxes[~boxes["complete"]][["imagename", "stereo_side", "x1", "y1", "x2", "y2", "classname", "source"]]
    extra.to_csv(out / f"classifier_extra_{system}.csv", index=False)

    new_images = sorted(set(complete.loc[~in_base, "imagename"]) | set(extra["imagename"]))
    if habcam_base:
        lines = [_habcam_uri(n, habcam_base) or f"# unresolved {n}" for n in new_images]
    else:
        lines = new_images
    (out / f"images_to_fetch_{system}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    return {"complete_images": len(complete), "boxes_on_complete_images": len(gt),
            "unassigned_split": int((complete["split"] == "unassigned").sum()),
            "classifier_extra_boxes": len(extra), "images_to_fetch": len(new_images),
            "boxes_without_class_name": len(unmapped)}


def _habcam_uri(imagename: str, base: str) -> Optional[str]:
    """Landing-bucket path: <base>/<YYYY>/<YYYYMM>/<YYYYMMDD>/<YYYYMMDD>_<HH>/<YYYYMMDD>_<HH><M0>/<name>
    (the layout pemad's habcam_paths uses; confirmed against the bucket 2026-12-04)."""
    parts = imagename.split(".")
    if len(parts) < 4 or len(parts[1]) != 8 or len(parts[2]) < 4:
        return None
    day, hh, mm = parts[1], parts[2][:2], parts[2][2:4]
    return f"{base.rstrip('/')}/{day[:4]}/{day[:6]}/{day}/{day}_{hh}/{day}_{hh}{int(mm) // 10 * 10:02d}/{imagename}"

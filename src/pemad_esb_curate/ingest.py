"""Load a `pemad-infer export-viewer-assets` folder (manifest.json, crops/,
context/) into the local database.

The manifest's boxes are [x, y, w, h] in the coordinates of the image the
detector saw (one stereo eye when `stereo_side` is left or right). They are
stored as x1, y1, x2, y2 in those same coordinates; `run_images` keeps each
image's `stereo_crop_x_offset` to map back to the full frame.

Older runs carry only the top genus and species with their confidences, so
`detection_probs` gets two rows per detection and `runs.probs_complete` stays
FALSE. Runs from the updated cascade also carry `genus_all_probs` and
`species_all_probs` (each head's full softmax, keyed by taxonomy name); those
are stored as the tree: every genus probability, and for each genus the
probability of each resolvable species *given that genus* (the species head's
mass on that genus's species, renormalized). Genus-only placeholders such as
`cancer_sp` are not species, so they are left out of the conditional.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from . import taxa
from .loaders import parse_imagename


def read_manifest(assets_dir) -> Dict:
    path = Path(assets_dir) / "manifest.json"
    raw = path.read_bytes()
    m = json.loads(raw)
    m["_sha1"] = hashlib.sha1(raw).hexdigest()
    return m


def detection_label(genus: Optional[str], species: Optional[str]) -> Optional[str]:
    """('Asterias', 'vulgaris') -> 'Asterias_vulgaris'; ('Cancer', 'cancer_sp') -> 'Cancer';
    ('Henricia', 'henricia_sp') -> 'Henricia'."""
    if species:
        for candidate in (species, f"{genus}_{species}" if genus else None):
            lab = taxa.normalize_label(candidate) if candidate else None
            if lab and (genus is None or lab.split("_")[0] == genus):
                return lab
    return taxa.normalize_label(genus) if genus else None


def tree_probs(genus_all: Dict[str, float], species_all: Dict[str, float]) -> List:
    """Full softmaxes -> [(label, prob)]: p(genus) for every genus, and
    p(species | genus) over each genus's resolvable species."""
    out, by_genus = [], {}
    for name, p in (genus_all or {}).items():
        lab = taxa.normalize_label(name)
        if lab and "_" not in lab:
            out.append((lab, float(p)))
    for name, p in (species_all or {}).items():
        lab = taxa.normalize_label(name)
        if lab and "_" in lab:                    # a real species, not a genus-only placeholder
            by_genus.setdefault(lab.split("_")[0], []).append((lab, float(p)))
    for genus, items in by_genus.items():
        total = sum(p for _, p in items)
        if total > 0:
            out.extend((lab, p / total) for lab, p in items)
    return out


def build_run_rows(m: Dict, assets_dir, image_root: Optional[Path] = None) -> Dict:
    """Pure function: manifest -> rows for runs, images, run_images, detections, probs."""
    assets_dir = Path(assets_dir)
    rel_assets = str(assets_dir)
    if image_root is not None:
        try:
            rel_assets = str(assets_dir.resolve().relative_to(Path(image_root).resolve()))
        except ValueError:
            pass
    run = {
        "run_card_uri": m.get("run_card"), "run_card_sha1": m["_sha1"],
        "run_card": json.dumps({k: v for k, v in m.items() if k not in ("images", "annotations", "_sha1")}),
        "created_at": m.get("created_at"), "assets_dir": rel_assets,
        "model_type": m.get("model_type"), "stereo_side": m.get("stereo_side"),
        "input_file_uri": m.get("input_file"), "output_file_uri": m.get("output_file"),
        "yaml_config": m.get("yaml_config_snapshot"),
        "image_count": len(m.get("images", [])), "detection_count": len(m.get("annotations", [])),
    }
    images, run_images = [], []
    id_to_name = {}
    for im in m.get("images", []):
        name = Path(im["file_name"]).name
        id_to_name[im["id"]] = name
        p = parse_imagename(name)
        images.append({"imagename": name, "year": p["year"], "ts": p["ts"]})
        run_images.append({"imagename": name, "stereo_crop_x_offset": im.get("stereo_crop_x_offset") or 0,
                           "context_path": im.get("context_thumb"),
                           "width": im.get("width"), "height": im.get("height")})
    detections, unmapped, full = [], {}, 0
    for a in m.get("annotations", []):
        x, y, w, h = a["bbox"]
        label = detection_label(a.get("genus"), a.get("species"))
        if label is None:
            key = f"{a.get('genus')}/{a.get('species')}"
            unmapped[key] = unmapped.get(key, 0) + 1
        genus_label = taxa.normalize_label(a.get("genus")) if a.get("genus") else None
        if a.get("genus_all_probs") or a.get("species_all_probs"):
            probs = tree_probs(a.get("genus_all_probs"), a.get("species_all_probs"))
            full += 1
        else:
            probs = []
            if genus_label and a.get("genus_confidence") is not None:
                probs.append((genus_label, float(a["genus_confidence"])))
            if label and label != genus_label and a.get("species_confidence") is not None:
                probs.append((label, float(a["species_confidence"])))
        detections.append({
            "manifest_id": a["id"], "imagename": id_to_name[a["image_id"]],
            "x1": x, "y1": y, "x2": x + w, "y2": y + h, "det_conf": float(a["score"]),
            "label": label, "crop_path": a.get("crop_thumb"), "probs": probs,
        })
    run["probs_complete"] = bool(detections) and full == len(detections)
    return {"run": run, "images": images, "run_images": run_images, "detections": detections,
            "unmapped": unmapped}


def write_run(conn, rows: Dict, model_name: str, system: str) -> Dict:
    """One transaction. A run whose manifest hash is already loaded is skipped."""
    from psycopg2.extras import execute_values

    with conn, conn.cursor() as cur:
        cur.execute("SELECT run_id FROM runs WHERE run_card_sha1 = %s", (rows["run"]["run_card_sha1"],))
        hit = cur.fetchone()
        if hit:
            return {"run_id": hit[0], "skipped": "already loaded"}
        cur.execute("SELECT label, taxon_id FROM taxa")
        tid = dict(cur.fetchall())

        cur.execute("INSERT INTO models (name, system) VALUES (%s, %s) ON CONFLICT (name) DO UPDATE "
                    "SET system = EXCLUDED.system RETURNING model_id", (model_name, system))
        model_id = cur.fetchone()[0]
        r = rows["run"]
        cur.execute(
            """INSERT INTO runs (model_id, run_card_uri, run_card_sha1, run_card, created_at, assets_dir,
                                 model_type, stereo_side, input_file_uri, output_file_uri, yaml_config,
                                 image_count, detection_count, probs_complete)
               VALUES (%(model_id)s, %(run_card_uri)s, %(run_card_sha1)s, %(run_card)s, %(created_at)s,
                       %(assets_dir)s, %(model_type)s, %(stereo_side)s, %(input_file_uri)s,
                       %(output_file_uri)s, %(yaml_config)s, %(image_count)s, %(detection_count)s, %(probs_complete)s)
               RETURNING run_id""", {**r, "model_id": model_id})
        run_id = cur.fetchone()[0]

        # Images: insert new ones, then fill metadata from the frame index.
        execute_values(cur, "INSERT INTO images (imagename, year, ts) VALUES %s ON CONFLICT (imagename) DO NOTHING",
                       [(i["imagename"], i["year"], i["ts"]) for i in rows["images"]], page_size=2000)
        names = [i["imagename"] for i in rows["images"]]
        cur.execute(r"""UPDATE images i SET
                           frame_key = regexp_replace(i.imagename, '\.(png|tif|tiff|jpg|jpeg)$', '', 'i'),
                           lat = COALESCE(i.lat, f.lat), lon = COALESCE(i.lon, f.lon),
                           bottom_depth_m = COALESCE(i.bottom_depth_m, f.bottom_depth_m),
                           altitude_m = COALESCE(i.altitude_m, f.altitude_m),
                           region = COALESCE(i.region, f.region), cruise_id = COALESCE(i.cruise_id, f.cruise_id),
                           cell_lat = COALESCE(i.cell_lat, f.cell_lat), cell_lon = COALESCE(i.cell_lon, f.cell_lon),
                           section_id = COALESCE(i.section_id, f.section_id)
                        FROM frames f
                        WHERE f.frame_key = regexp_replace(i.imagename, '\.(png|tif|tiff|jpg|jpeg)$', '', 'i')
                          AND i.imagename = ANY(%s)""", (names,))
        with_meta = cur.rowcount
        cur.execute("SELECT imagename, image_id FROM images WHERE imagename = ANY(%s)", (names,))
        iid = dict(cur.fetchall())
        execute_values(cur, "INSERT INTO run_images (run_id, image_id, stereo_crop_x_offset, context_path, "
                            "width, height) VALUES %s",
                       [(run_id, iid[x["imagename"]], x["stereo_crop_x_offset"], x["context_path"],
                         x.get("width"), x.get("height")) for x in rows["run_images"]], page_size=2000)

        dets = rows["detections"]
        new_ids = execute_values(
            cur, "INSERT INTO detections (run_id, image_id, x1, y1, x2, y2, det_conf, top_taxon_id, crop_path) "
                 "VALUES %s RETURNING det_id",
            [(run_id, iid[d["imagename"]], d["x1"], d["y1"], d["x2"], d["y2"], d["det_conf"],
              tid.get(d["label"]), d["crop_path"]) for d in dets], page_size=len(dets) or 1, fetch=True)
        det_ids = [x[0] for x in new_ids]
        execute_values(cur, "INSERT INTO detection_probs (det_id, taxon_id, prob) VALUES %s",
                       [(did, tid[lab], p) for did, d in zip(det_ids, dets) for lab, p in d["probs"]],
                       page_size=5000)
    return {"run_id": run_id, "images": len(names), "images_with_frame_metadata": with_meta,
            "detections": len(det_ids)}

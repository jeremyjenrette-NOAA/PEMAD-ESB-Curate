"""Bring reviews made in the old Cloud SQL viewer (viewer_dev) into the local
database, from a pg_dump .sql file.

Old detections are matched to locally ingested ones by run card URI, image
name and box, so the same run must be ingested locally first. Each review
keeps its decision, reviewer and time; confirmed and relabeled detections also
become annotations (source review_confirmed / review_relabeled). Rejected
ones stay as reviews: they are the known false positives.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterator, List, Tuple

from . import taxa


def copy_blocks(path) -> Dict[str, List[Dict]]:
    """{table: [row dicts]} from the COPY ... FROM stdin blocks of a pg_dump file."""
    out, table, cols = {}, None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if table is None:
                if line.startswith("COPY "):
                    head = line[5:line.index(" FROM stdin")]
                    table = head.split(" (")[0].replace("public.", "")
                    cols = [c.strip() for c in head[head.index("(") + 1:head.rindex(")")].split(",")]
                    out[table] = []
                continue
            if line == "\\.":
                table = None
                continue
            vals = [None if v == "\\N" else v for v in line.split("\t")]
            out[table].append(dict(zip(cols, vals)))
    return out


def box_key(run_card_uri: str, file_name: str, x: float, y: float, w: float, h: float) -> Tuple:
    return (run_card_uri, file_name, round(float(x), 1), round(float(y), 1),
            round(float(x) + float(w), 1), round(float(y) + float(h), 1))


def old_review_rows(blocks: Dict) -> Tuple[List[Dict], Counter]:
    """Each old review with the key of the detection it is about, and its label."""
    runs = {r["id"]: r["run_card_uri"] for r in blocks["runs"]}
    images = {r["id"]: r["file_name"] for r in blocks["images"]}
    dets = {r["id"]: r for r in blocks["detections"]}
    out, problems = [], Counter()
    for rv in blocks["reviews"]:
        d = dets.get(rv["detection_id"])
        if d is None:
            problems["review of a missing detection"] += 1
            continue
        corrected = None
        if rv["decision"] == "relabeled":
            g, s = rv.get("corrected_genus"), rv.get("corrected_species")
            corrected = taxa.normalize_label(f"{g}_{s}" if g and s else g)
            if corrected is None:
                problems[f"unknown corrected label {g}/{s}"] += 1
                continue
        out.append({
            "source_key": f"viewer_dev:review:{rv['id']}",
            "key": box_key(runs[d["run_id"]], images[d["image_id"]], d["bbox_x"], d["bbox_y"],
                           d["bbox_w"], d["bbox_h"]),
            "decision": rv["decision"], "corrected": corrected, "reviewer": rv["reviewer"],
            "reviewed_at": rv["reviewed_at"], "notes": rv.get("notes"),
        })
    return out, problems


def write_reviews(conn, rows: List[Dict]) -> Dict:
    with conn, conn.cursor() as cur:
        cur.execute("SELECT label, taxon_id FROM taxa")
        tid = dict(cur.fetchall())
        cur.execute("""SELECT d.det_id, r.run_card_uri, i.imagename, d.x1, d.y1, d.x2, d.y2, d.image_id,
                              d.top_taxon_id, COALESCE(r.stereo_side, 'left')
                       FROM detections d JOIN runs r USING (run_id) JOIN images i USING (image_id)
                       WHERE r.run_card_uri = ANY(%s)""", (sorted({r["key"][0] for r in rows}),))
        local = {}
        for det_id, uri, name, x1, y1, x2, y2, image_id, top, side in cur.fetchall():
            local[(uri, name, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))] = (det_id, image_id, top, x1, y1, x2, y2, side)
        counts = Counter()
        for r in rows:
            hit = local.get(r["key"])
            if hit is None:
                counts["no matching local detection (ingest that run first)"] += 1
                continue
            det_id, image_id, top, x1, y1, x2, y2, side = hit
            cur.execute("""INSERT INTO reviews (det_id, decision, corrected_taxon_id, reviewer, reviewed_at,
                                                notes, source_key)
                           VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (source_key) DO NOTHING""",
                        (det_id, r["decision"], tid.get(r["corrected"]), r["reviewer"], r["reviewed_at"],
                         r["notes"], r["source_key"]))
            counts[f"reviews {r['decision']}"] += cur.rowcount
            if r["decision"] in ("confirmed", "relabeled"):
                taxon = tid[r["corrected"]] if r["decision"] == "relabeled" else top
                cur.execute("""INSERT INTO annotations (image_id, taxon_id, x1, y1, x2, y2, source, det_id,
                                                        source_key, annotator, created_at, stereo_side)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                               ON CONFLICT (source_key) DO NOTHING""",
                            (image_id, taxon, x1, y1, x2, y2, f"review_{r['decision']}", det_id,
                             r["source_key"], r["reviewer"], r["reviewed_at"], side))
                counts["annotations"] += cur.rowcount
    return dict(counts)

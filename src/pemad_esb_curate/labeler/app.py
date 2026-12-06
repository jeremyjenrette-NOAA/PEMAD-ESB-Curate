"""Labeler web app over the local Curate database.

Queues are filtered views of `detection_queue`: one run's detections, the
boxes on which two runs disagree, or every detection of one predicted label
across runs (for balancing rare taxa). Each decision is a new row in
`reviews` and keeps exactly one annotation per detection in step with it:
confirmed or relabeled -> an accepted annotation; rejected or uncertain ->
that annotation (if any) excluded. Box coordinates are those of the image the
detector saw (one stereo eye); run_images.stereo_crop_x_offset maps them back.

Run with `curate serve` (DSN from CURATE_DSN, images from CURATE_IMAGE_ROOT).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import config, db

STATIC = Path(__file__).parent / "static"
REVIEW_SOURCES = ("review_confirmed", "review_relabeled")
SORTS = {"score_desc": "q.det_conf DESC", "score_asc": "q.det_conf ASC",
         "image": "q.imagename, q.x1", "random": "random()"}

app = FastAPI(title="Curate labeler")


def _rows(sql: str, params=None) -> list:
    from psycopg2.extras import RealDictCursor
    conn = db.connect()
    try:
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params or {})
            return [dict(r) for r in cur.fetchall()] if cur.description else []
    finally:
        conn.close()


def _file(rel: Optional[str], base: Optional[str] = None) -> FileResponse:
    if not rel:
        raise HTTPException(404, "no file recorded")
    p = Path(rel)
    if base:
        p = Path(base) / rel
    if not p.is_absolute():
        p = config.image_root() / p
    if not p.is_file():
        raise HTTPException(404, f"not found: {p}")
    return FileResponse(p)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "labeler.html")


@app.get("/api/meta")
def meta():
    runs = _rows("""SELECT r.run_id, m.name AS model_name, m.system, r.created_at, r.detection_count,
                           r.image_count, r.probs_complete, r.run_card_uri,
                           count(lr.det_id) AS reviewed
                    FROM runs r LEFT JOIN models m USING (model_id)
                    LEFT JOIN detections d USING (run_id)
                    LEFT JOIN latest_reviews lr ON lr.det_id = d.det_id
                    GROUP BY r.run_id, m.name, m.system ORDER BY r.run_id""")
    taxa = _rows("SELECT taxon_id, system, rank, label, genus, species, common_name, report_level "
                 "FROM taxa ORDER BY system, genus, rank, label")
    return {"runs": runs, "taxa": taxa}


@app.get("/api/detections")
def detections(run_id: Optional[int] = None, compare_run_id: Optional[int] = None,
               system: Optional[str] = None, label: Optional[str] = None,
               status: str = Query("unreviewed", pattern="^(unreviewed|reviewed|all)$"),
               min_score: float = 0.0, max_score: float = 1.0,
               year: Optional[int] = None, region: Optional[str] = None,
               sort: str = "score_desc", limit: int = Query(120, le=1000), offset: int = 0):
    where = ["q.det_conf BETWEEN %(min_score)s AND %(max_score)s"]
    p = {"min_score": min_score, "max_score": max_score, "limit": limit, "offset": offset}
    if run_id is not None:
        where.append("q.run_id = %(run_id)s"); p["run_id"] = run_id
    if system:
        where.append("q.system = %(system)s"); p["system"] = system
    if label:   # a genus matches its own label and all its species
        where.append("(q.pred_label = %(label)s OR q.pred_genus = %(label)s)"); p["label"] = label
    # "reviewed" means the box is already labeled in any run: a review of an
    # overlapping detection, or an overlapping accepted annotation (detection_known)
    if status == "unreviewed":
        where.append("k.known_decision IS NULL AND k.ann_label IS NULL")
    elif status == "reviewed":
        where.append("(k.known_decision IS NOT NULL OR k.ann_label IS NOT NULL)")
    if year is not None:
        where.append("q.year = %(year)s"); p["year"] = year
    if region:
        where.append("q.region = %(region)s"); p["region"] = region
    join, other_cols = "", ""
    if compare_run_id is not None:
        # same image, same box (within 1 px), different predicted label
        join = """JOIN detection_queue o ON o.run_id = %(compare_run_id)s AND o.image_id = q.image_id
                    AND abs(o.x1 - q.x1) < 1 AND abs(o.y1 - q.y1) < 1
                    AND abs(o.x2 - q.x2) < 1 AND abs(o.y2 - q.y2) < 1
                    AND o.pred_label IS DISTINCT FROM q.pred_label"""
        other_cols = ", o.det_id AS other_det_id, o.pred_label AS other_label"
        p["compare_run_id"] = compare_run_id
    base = (f"FROM detection_queue q JOIN detection_known k ON k.det_id = q.det_id {join} "
            f"WHERE {' AND '.join(where)}")
    total = _rows(f"SELECT count(*) AS n {base}", p)[0]["n"]
    items = _rows(f"SELECT q.*, k.known_decision, k.known_label, k.known_run_id, k.ann_label, k.ann_source "
                  f"{other_cols} {base} ORDER BY {SORTS.get(sort, SORTS['score_desc'])}, q.det_id "
                  f"LIMIT %(limit)s OFFSET %(offset)s", p)
    return {"total": total, "items": items}


@app.get("/api/detections/{det_id}")
def detection(det_id: int):
    rows = _rows("SELECT * FROM detection_queue WHERE det_id = %(d)s", {"d": det_id})
    if not rows:
        raise HTTPException(404, "no such detection")
    item = rows[0]
    item["probs"] = _rows("""SELECT t.label, t.rank, t.genus, p.prob FROM detection_probs p
                             JOIN taxa t USING (taxon_id) WHERE p.det_id = %(d)s
                             ORDER BY t.genus, t.rank, p.prob DESC""", {"d": det_id})
    item["history"] = _rows("""SELECT r.review_id, r.decision, t.label AS corrected_label, r.reviewer,
                                      r.reviewed_at, r.notes, r.source_key
                               FROM reviews r LEFT JOIN taxa t ON t.taxon_id = r.corrected_taxon_id
                               WHERE r.det_id = %(d)s ORDER BY r.reviewed_at DESC, r.review_id DESC""",
                            {"d": det_id})
    item["same_image"] = _rows("""SELECT det_id, run_id, model_name, pred_label, det_conf, decision,
                                         x1, y1, x2, y2
                                  FROM detection_queue WHERE image_id = %(i)s AND det_id <> %(d)s
                                  ORDER BY run_id, det_conf DESC""", {"i": item["image_id"], "d": det_id})
    item["annotations"] = _rows("""SELECT a.ann_id, t.label, a.x1, a.y1, a.x2, a.y2, a.source, a.qa_status
                                   FROM annotations a JOIN taxa t USING (taxon_id)
                                   WHERE a.image_id = %(i)s ORDER BY a.ann_id""", {"i": item["image_id"]})
    return item


class ReviewIn(BaseModel):
    det_ids: List[int]
    decision: str                      # confirmed | rejected | relabeled | uncertain
    corrected_label: Optional[str] = None
    reviewer: str
    notes: Optional[str] = None


@app.post("/api/reviews", status_code=201)
def review(body: ReviewIn):
    if body.decision not in ("confirmed", "rejected", "relabeled", "uncertain"):
        raise HTTPException(400, "decision must be confirmed, rejected, relabeled or uncertain")
    if not body.reviewer.strip():
        raise HTTPException(400, "reviewer is required")
    if (body.decision == "relabeled") != bool(body.corrected_label):
        raise HTTPException(400, "a relabel needs corrected_label, and only a relabel takes one")
    conn = db.connect()
    try:
        with conn, conn.cursor() as cur:
            corrected = None
            if body.corrected_label:
                cur.execute("SELECT taxon_id FROM taxa WHERE label = %s", (body.corrected_label,))
                hit = cur.fetchone()
                if not hit:
                    raise HTTPException(400, f"unknown label {body.corrected_label}")
                corrected = hit[0]
            done = []
            for det_id in body.det_ids:
                cur.execute("SELECT d.image_id, d.top_taxon_id, d.x1, d.y1, d.x2, d.y2, "
                            "COALESCE(r.stereo_side, 'left') FROM detections d JOIN runs r USING (run_id) "
                            "WHERE d.det_id = %s", (det_id,))
                det = cur.fetchone()
                if det is None:
                    raise HTTPException(404, f"no detection {det_id}")
                image_id, top, x1, y1, x2, y2, side = det
                cur.execute("""INSERT INTO reviews (det_id, decision, corrected_taxon_id, reviewer, notes)
                               VALUES (%s, %s, %s, %s, %s) RETURNING review_id""",
                            (det_id, body.decision, corrected, body.reviewer.strip(), body.notes))
                review_id = cur.fetchone()[0]
                if body.decision in ("confirmed", "relabeled"):
                    taxon = corrected if body.decision == "relabeled" else top
                    if taxon is None:
                        raise HTTPException(400, f"detection {det_id} has no predicted label; relabel it instead")
                    cur.execute("""INSERT INTO annotations (image_id, taxon_id, x1, y1, x2, y2, source, det_id,
                                                            source_key, annotator, stereo_side)
                                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                   ON CONFLICT (det_id) WHERE source IN ('review_confirmed', 'review_relabeled')
                                   DO UPDATE SET taxon_id = EXCLUDED.taxon_id, source = EXCLUDED.source,
                                                 annotator = EXCLUDED.annotator, qa_status = 'accepted',
                                                 created_at = now()""",
                                (image_id, taxon, x1, y1, x2, y2, f"review_{body.decision}", det_id,
                                 f"labeler:det:{det_id}", body.reviewer.strip(), side))
                else:
                    cur.execute("UPDATE annotations SET qa_status = 'excluded' WHERE det_id = %s "
                                "AND source IN %s", (det_id, REVIEW_SOURCES))
                done.append({"det_id": det_id, "review_id": review_id})
        return {"reviewed": done}
    finally:
        conn.close()


@app.get("/media/crop/{det_id}", include_in_schema=False)
def crop(det_id: int):
    r = _rows("SELECT d.crop_path, r.assets_dir FROM detections d JOIN runs r USING (run_id) "
              "WHERE d.det_id = %(d)s", {"d": det_id})
    if not r:
        raise HTTPException(404, "no such detection")
    return _file(r[0]["crop_path"], r[0]["assets_dir"])


@app.get("/media/context/{run_id}/{image_id}", include_in_schema=False)
def context(run_id: int, image_id: int):
    # this run's thumbnail first; otherwise any run's thumbnail of the same eye of
    # the same frame (exports with --context-for detections skip empty images)
    r = _rows("""SELECT ri.context_path, r.assets_dir FROM run_images ri JOIN runs r USING (run_id)
                 WHERE ri.image_id = %(i)s AND ri.context_path IS NOT NULL
                   AND ri.stereo_crop_x_offset = (SELECT stereo_crop_x_offset FROM run_images
                                                  WHERE run_id = %(r)s AND image_id = %(i)s)
                 ORDER BY (ri.run_id = %(r)s) DESC, ri.run_id DESC LIMIT 1""", {"r": run_id, "i": image_id})
    if not r:
        raise HTTPException(404, "no context thumbnail for this image in any run")
    return _file(r[0]["context_path"], r[0]["assets_dir"])


@app.get("/media/image/{image_id}", include_in_schema=False)
def image(image_id: int):
    r = _rows("SELECT rel_path FROM images WHERE image_id = %(i)s", {"i": image_id})
    if not r:
        raise HTTPException(404, "no such image")
    return _file(r[0]["rel_path"])

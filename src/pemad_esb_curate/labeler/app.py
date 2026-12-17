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
TAGS = ("predation", "scallop", "scallop_live", "scallop_clapper", "scallop_dead", "prey_scallop_live", "prey_scallop_clapper",
        "prey_scallop_dead", "hermit_crab", "brittle_star", "other_taxon", "interesting", "poor_image", "partial", "check_later")
SORTS = {"score_desc": "q.det_conf DESC", "score_asc": "q.det_conf ASC",
         "uncertain": "u.cls_margin ASC NULLS LAST, q.det_conf DESC",
         "image": "q.imagename, q.x1", "random": "random()"}

app = FastAPI(title="Curate labeler")


def _connect():
    conn = db.connect()
    with conn.cursor() as cur:
        # JIT compiles every big-looking plan (seconds of overhead on sub-second
        # queries); the timeout keeps a bad query from tying up the server
        cur.execute("SET jit = off; SET statement_timeout = '30s'")
    return conn


def _rows(sql: str, params=None) -> list:
    from psycopg2.extras import RealDictCursor
    conn = _connect()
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
    # never cached, so a labeler update shows on the next reload
    return FileResponse(STATIC / "labeler.html", headers={"Cache-Control": "no-store"})


@app.get("/api/meta")
def meta():
    runs = _rows("""SELECT r.run_id, m.name AS model_name, m.system, r.created_at, r.detection_count,
                           r.image_count, r.probs_complete, r.run_card_uri,
                           count(lr.det_id) AS reviewed, p.name AS plan_name, p.purpose
                    FROM runs r LEFT JOIN models m USING (model_id)
                    LEFT JOIN run_plans p ON p.run_id = r.run_id
                    LEFT JOIN detections d ON d.run_id = r.run_id
                    LEFT JOIN latest_reviews lr ON lr.det_id = d.det_id
                    GROUP BY r.run_id, m.name, m.system, p.name, p.purpose ORDER BY r.run_id""")
    taxa = _rows("SELECT taxon_id, system, rank, label, genus, species, common_name, report_level "
                 "FROM taxa ORDER BY system, (rank = 'class') DESC, genus, rank, label")
    # years and regions that have detections, for the queue filters
    places = _rows("""SELECT DISTINCT i.year, i.region FROM images i
                      WHERE EXISTS (SELECT 1 FROM detections d WHERE d.image_id = i.image_id)""")
    years = sorted({r["year"] for r in places if r["year"] is not None})
    regions = sorted({r["region"] for r in places if r["region"]})
    return {"runs": runs, "taxa": taxa, "years": years, "regions": regions}


def _filters(run_id, compare_run_id, system, label, status, decision, tag, min_score, max_score, year, region,
             note=None, image=None, complete=None, started=None):
    where = ["q.det_conf BETWEEN %(min_score)s AND %(max_score)s"]
    p = {"min_score": min_score, "max_score": max_score}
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
    if decision:   # latest decision on this box, here or carried over from another run
        where.append("k.known_decision = %(decision)s"); p["decision"] = decision
    if tag:   # on this box's latest review, or on an annotation covering the box (an original box, say)
        where.append("""(%(tag)s = ANY(lr.tags) OR EXISTS (
            SELECT 1 FROM annotations ta WHERE ta.image_id = q.image_id AND ta.stereo_side = q.stereo_side
              AND ta.qa_status = 'accepted' AND %(tag)s = ANY(ta.tags)
              AND box_iou(q.x1, q.y1, q.x2, q.y2, ta.x1, ta.y1, ta.x2, ta.y2) >= 0.5))""")
        p["tag"] = tag
    if note:   # words in this box's latest note
        where.append("lr.notes ILIKE %(note)s"); p["note"] = f"%{note.strip()}%"
    if image and image.strip():   # any part of the image name
        where.append("q.imagename ILIKE %(image)s"); p["image"] = f"%{image.strip()}%"
    if year is not None:
        where.append("q.year = %(year)s"); p["year"] = year
    # image marked complete (image_status, same eye and system): hide those
    # boxes, or show only them
    if complete == "exclude":
        where.append("ist.image_id IS NULL")
    elif complete == "only":
        where.append("ist.image_id IS NOT NULL")
    # image already started: some box on it (same eye and system, any run) has a
    # review, or a box was drawn in the labeler. Original annotations don't
    # count, so training images aren't all "started". With status=unreviewed
    # this lists the boxes still left on images partly audited.
    if started in ("only", "exclude"):
        where.append(("" if started == "only" else "NOT ") + """(EXISTS (
            SELECT 1 FROM detections sd JOIN runs sr ON sr.run_id = sd.run_id
              JOIN models sm ON sm.model_id = sr.model_id
            WHERE sd.image_id = q.image_id AND COALESCE(sr.stereo_side, 'left') = q.stereo_side
              AND sm.system IS NOT DISTINCT FROM q.system
              AND EXISTS (SELECT 1 FROM reviews srv WHERE srv.det_id = sd.det_id))
          OR EXISTS (
            SELECT 1 FROM annotations sa JOIN taxa st ON st.taxon_id = sa.taxon_id
            WHERE sa.image_id = q.image_id AND sa.stereo_side = q.stereo_side
              AND sa.source = 'manual_labeler' AND sa.qa_status = 'accepted'
              AND st.system IS NOT DISTINCT FROM q.system))""")
    if region == "none":   # images with no position on record yet
        where.append("q.region IS NULL")
    elif region:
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
    base = (f"FROM detection_queue q {KNOWN} {LATEST_NOTE} "
            f"LEFT JOIN image_status ist ON ist.image_id = q.image_id AND ist.system = q.system "
            f"AND ist.stereo_side = q.stereo_side AND ist.complete {join} "
            f"WHERE {' AND '.join(where)}")
    return base, p, other_cols


# Is this box already labeled? A review of an overlapping detection (IoU >= 0.5,
# same eye, same system) in any run, or an overlapping accepted annotation of
# the same system. Written as a lateral on the queue's own rows, so it is
# worked out only for the boxes being listed (the detection_known view works
# it out for every detection in the database: minutes once there are many runs).
KNOWN = """LEFT JOIN LATERAL (
    SELECT kr.known_decision, kr.known_label, kr.known_run_id, ka.ann_label, ka.ann_source
    FROM (SELECT 1) one
    LEFT JOIN LATERAL (
        SELECT lr.decision::text AS known_decision,
               CASE lr.decision WHEN 'relabeled' THEN ct.label WHEN 'confirmed' THEN rt.label END AS known_label,
               d2.run_id AS known_run_id
        FROM (SELECT * FROM detections dd WHERE dd.image_id = q.image_id
                AND box_iou(q.x1, q.y1, q.x2, q.y2, dd.x1, dd.y1, dd.x2, dd.y2) >= 0.5
              OFFSET 0) d2      -- OFFSET 0: start from this image's own boxes, then check run and system
        JOIN runs r2 ON r2.run_id = d2.run_id
        JOIN models m2 ON m2.model_id = r2.model_id
        JOIN LATERAL (SELECT rv.decision, rv.corrected_taxon_id, rv.reviewed_at, rv.review_id FROM reviews rv
                      WHERE rv.det_id = d2.det_id
                      ORDER BY rv.reviewed_at DESC, rv.review_id DESC LIMIT 1) lr ON TRUE
        LEFT JOIN taxa ct ON ct.taxon_id = lr.corrected_taxon_id
        LEFT JOIN taxa rt ON rt.taxon_id = d2.top_taxon_id
        WHERE COALESCE(r2.stereo_side, 'left') = q.stereo_side
          AND m2.system IS NOT DISTINCT FROM q.system
        ORDER BY lr.reviewed_at DESC, lr.review_id DESC LIMIT 1) kr ON TRUE
    LEFT JOIN LATERAL (
        SELECT t.label AS ann_label, a.source AS ann_source
        FROM (SELECT * FROM annotations aa WHERE aa.image_id = q.image_id AND aa.qa_status = 'accepted'
                AND aa.stereo_side = q.stereo_side
                AND box_iou(q.x1, q.y1, q.x2, q.y2, aa.x1, aa.y1, aa.x2, aa.y2) >= 0.5
              OFFSET 0) a
        JOIN taxa t USING (taxon_id)
        WHERE t.system IS NOT DISTINCT FROM q.system
        ORDER BY a.created_at DESC LIMIT 1) ka ON TRUE) k ON TRUE"""


# this detection's own latest review: its notes and tags
LATEST_NOTE = """LEFT JOIN LATERAL (SELECT rv.review_id, rv.notes, rv.tags FROM reviews rv WHERE rv.det_id = q.det_id
                    ORDER BY rv.reviewed_at DESC, rv.review_id DESC LIMIT 1) lr ON TRUE"""

# How unsure the classifier is about a detection: the gap between its top two
# genus probabilities, or, when the top genus has several species, between its
# top two species (conditional on that genus), whichever is smaller. 0 = a
# coin flip, 1 = certain. Runs stored before full probabilities
# (probs_complete = FALSE) hold only the top genus and species; their runner-up
# is taken as everything left over (1 - top), so their gap is a lower bound.
UNC = """LEFT JOIN LATERAL (
    SELECT greatest(0, least(g.m, coalesce(s.m, 1))) AS cls_margin
    FROM (SELECT (array_agg(t.genus ORDER BY dp.prob DESC))[1] AS top_genus,
                 max(dp.prob) - coalesce((array_agg(dp.prob ORDER BY dp.prob DESC))[2], 1 - max(dp.prob)) AS m
          FROM detection_probs dp JOIN taxa t USING (taxon_id)
          WHERE dp.det_id = q.det_id AND t.rank = 'genus') g
    LEFT JOIN LATERAL (
          SELECT max(dp.prob) - coalesce((array_agg(dp.prob ORDER BY dp.prob DESC))[2], 1 - max(dp.prob)) AS m
          FROM detection_probs dp JOIN taxa t USING (taxon_id)
          WHERE dp.det_id = q.det_id AND t.rank = 'species' AND t.genus = g.top_genus
            AND (SELECT count(*) FROM taxa ts WHERE ts.rank = 'species' AND ts.genus = g.top_genus) > 1
          HAVING count(*) > 0) s ON TRUE) u ON TRUE"""


def _iou(a, b) -> float:
    iw = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    ih = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = iw * ih
    union = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / union if union > 0 else 0.0


def _image_boxes(image_id: int, system: str, side: str) -> list:
    """The physical boxes on one eye of one image for one system: detections from
    every run, grouped when they overlap (IoU >= 0.5), plus accepted annotations
    (original, reviewed or drawn). A box is labeled when any of its detections
    carries a review (here or carried over) or an annotation covers it."""
    p = {"i": image_id, "s": system, "e": side}
    dets = _rows(f"""SELECT q.det_id, q.run_id, q.pred_label, q.det_conf, q.x1, q.y1, q.x2, q.y2,
                            k.known_decision, k.known_label, k.known_run_id, k.ann_label
                     FROM detection_queue q {KNOWN}
                     WHERE q.image_id = %(i)s AND q.system = %(s)s AND q.stereo_side = %(e)s
                     ORDER BY q.det_conf DESC""", p)
    anns = _rows("""SELECT a.ann_id, t.label, a.x1, a.y1, a.x2, a.y2, a.source, a.annotator, a.det_id, a.confidence,
                           a.tags, a.notes
                    FROM annotations a JOIN taxa t USING (taxon_id)
                    WHERE a.image_id = %(i)s AND t.system = %(s)s AND a.stereo_side = %(e)s
                      AND a.qa_status = 'accepted' ORDER BY a.ann_id""", p)
    boxes = []
    for d in dets:
        hit = next((b for b in boxes if _iou(b, d) >= 0.5), None)
        if hit is None:
            hit = {"x1": d["x1"], "y1": d["y1"], "x2": d["x2"], "y2": d["y2"], "dets": [], "anns": []}
            boxes.append(hit)
        hit["dets"].append({k: d[k] for k in ("det_id", "run_id", "pred_label", "det_conf")})
        if d["known_decision"] and not hit.get("decision"):
            hit.update(decision=d["known_decision"], label=d["known_label"], via_run=d["known_run_id"])
    for a in anns:
        hit = next((b for b in boxes if _iou(b, a) >= 0.5), None)
        if hit is None:
            hit = {"x1": a["x1"], "y1": a["y1"], "x2": a["x2"], "y2": a["y2"], "dets": [], "anns": []}
            boxes.append(hit)
        hit["anns"].append({k: a[k] for k in ("ann_id", "label", "source", "annotator", "confidence", "tags", "notes")})
    for b in boxes:
        b["labeled"] = bool(b.get("decision") or b["anns"])
        b["ann_tags"] = sorted({t for a in b["anns"] for t in (a["tags"] or [])})
        if not b.get("label") and b["anns"]:
            b["label"] = b["anns"][0]["label"]
    return boxes


@app.get("/api/detections")
def detections(run_id: Optional[int] = None, compare_run_id: Optional[int] = None,
               system: Optional[str] = None, label: Optional[str] = None,
               status: str = Query("unreviewed", pattern="^(unreviewed|reviewed|all)$"),
               decision: Optional[str] = Query(None, pattern="^(confirmed|rejected|relabeled|uncertain)$"),
               tag: Optional[str] = None, note: Optional[str] = None,
               min_score: float = 0.0, max_score: float = 1.0,
               year: Optional[int] = None, region: Optional[str] = None, image: Optional[str] = None,
               complete: Optional[str] = Query(None, pattern="^(exclude|only)$"),
               started: Optional[str] = Query(None, pattern="^(exclude|only)$"),
               sort: str = "score_desc", limit: int = Query(120, le=1000), offset: int = 0):
    base, p, other_cols = _filters(run_id, compare_run_id, system, label, status, decision, tag,
                                   min_score, max_score, year, region, note, image, complete, started)
    p.update(limit=limit, offset=offset)
    total = _rows(f"SELECT count(*) AS n {base}", p)[0]["n"]
    item_base = base.replace("FROM detection_queue q ", f"FROM detection_queue q {UNC} ", 1)
    items = _rows(f"SELECT q.*, k.known_decision, k.known_label, k.known_run_id, k.ann_label, k.ann_source, "
                  f"lr.review_id AS latest_review_id, lr.notes, lr.tags, (ist.image_id IS NOT NULL) AS image_complete, "
                  f"u.cls_margin {other_cols} {item_base} ORDER BY {SORTS.get(sort, SORTS['score_desc'])}, q.det_id "
                  f"LIMIT %(limit)s OFFSET %(offset)s", p)
    keys = {(it["image_id"], it["system"], it["stereo_side"]) for it in items}
    if keys:
        left = _rows(f"""SELECT q.image_id, q.system, q.stereo_side,
                                count(*) FILTER (WHERE k.known_decision IS NULL AND k.ann_label IS NULL) AS n
                         FROM detection_queue q {KNOWN}
                         WHERE q.image_id = ANY(%(ids)s) GROUP BY 1, 2, 3""",
                     {"ids": sorted({k[0] for k in keys})})
        n = {(r["image_id"], r["system"], r["stereo_side"]): r["n"] for r in left}
        for it in items:
            it["image_unlabeled"] = n.get((it["image_id"], it["system"], it["stereo_side"]), 0)
    return {"total": total, "items": items}


@app.get("/api/progress")
def progress(run_id: Optional[int] = None, compare_run_id: Optional[int] = None,
             system: Optional[str] = None, label: Optional[str] = None,
             min_score: float = 0.0, max_score: float = 1.0,
             year: Optional[int] = None, region: Optional[str] = None, reviewer: Optional[str] = None,
             image: Optional[str] = None):
    """How far the current queue (ignoring the status, decision and tag filters) is labeled."""
    base, p, _ = _filters(run_id, compare_run_id, system, label, "all", None, None,
                          min_score, max_score, year, region, image=image)
    row = _rows(f"""WITH b AS MATERIALIZED (
                        SELECT q.image_id, k.known_decision, (k.ann_label IS NOT NULL) AS annotated, lr.tags,
                               (ist.image_id IS NOT NULL) AS image_complete {base})
                    SELECT count(*) AS total,
                           count(*) FILTER (WHERE known_decision IS NOT NULL OR annotated) AS labeled,
                           count(*) FILTER (WHERE known_decision = 'confirmed') AS confirmed,
                           count(*) FILTER (WHERE known_decision = 'relabeled') AS relabeled,
                           count(*) FILTER (WHERE known_decision = 'rejected') AS rejected,
                           count(*) FILTER (WHERE known_decision = 'uncertain') AS uncertain,
                           count(*) FILTER (WHERE known_decision IS NULL AND annotated) AS annotated,
                           count(DISTINCT image_id) AS images_total,
                           (SELECT count(*) FROM (SELECT image_id FROM b GROUP BY image_id
                              HAVING bool_and(known_decision IS NOT NULL OR annotated)) x) AS images_done,
                           count(DISTINCT image_id) FILTER (WHERE image_complete) AS images_complete,
                           (SELECT COALESCE(json_object_agg(tag, n), '{{}}') FROM
                              (SELECT tag, count(*) AS n FROM b, unnest(b.tags) tag GROUP BY tag) t) AS tags
                    FROM b""", p)[0]
    who = (reviewer or "").strip()
    mine = _rows("""SELECT count(*) FILTER (WHERE reviewed_at >= date_trunc('day', now())) AS today,
                           count(*) FILTER (WHERE reviewed_at >= now() - interval '1 hour') AS last_hour,
                           count(*) AS all_time
                    FROM reviews WHERE reviewer = %(w)s""", {"w": who})[0] if who else {}
    row["mine"] = mine
    return row


@app.get("/api/images/suggest")
def suggest_images(q: str = Query(..., min_length=3), run_id: Optional[int] = None, limit: int = Query(20, le=50)):
    """Image names containing q that have detections (in the run, if given), for the search box."""
    return _rows("""SELECT i.imagename, count(*) AS n FROM detections d JOIN images i USING (image_id)
                    WHERE i.imagename ILIKE %(q)s AND (%(r)s::int IS NULL OR d.run_id = %(r)s)
                    GROUP BY i.imagename ORDER BY i.imagename LIMIT %(l)s""",
                 {"q": f"%{q.strip()}%", "r": run_id, "l": limit})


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
                                      r.reviewed_at, r.notes, r.tags, r.source_key
                               FROM reviews r LEFT JOIN taxa t ON t.taxon_id = r.corrected_taxon_id
                               WHERE r.det_id = %(d)s ORDER BY r.reviewed_at DESC, r.review_id DESC""",
                            {"d": det_id})
    item["boxes"] = _image_boxes(item["image_id"], item["system"], item["stereo_side"])
    # the other system's boxes on the same eye (a star on a crab's image, say), so
    # their tags (predation) can be seen and set from either queue
    item["other_anns"] = _rows("""SELECT a.ann_id, t.label, t.system, a.x1, a.y1, a.x2, a.y2, a.source, a.annotator,
                                         a.confidence, a.tags, a.notes
                                  FROM annotations a JOIN taxa t USING (taxon_id)
                                  WHERE a.image_id = %(i)s AND a.stereo_side = %(e)s AND a.qa_status = 'accepted'
                                    AND t.system IS DISTINCT FROM %(s)s ORDER BY a.ann_id""",
                               {"i": item["image_id"], "e": item["stereo_side"], "s": item["system"]})
    for b in item["boxes"]:
        b["current"] = any(d["det_id"] == det_id for d in b["dets"])
    st = _rows("""SELECT complete, completed_by, completed_at, stereo_side FROM image_status
                  WHERE image_id = %(i)s AND system = %(s)s""", {"i": item["image_id"], "s": item["system"]})
    item["image_status"] = st[0] if st else None
    item["image_unlabeled"] = sum(not b["labeled"] for b in item["boxes"])
    return item


class ReviewIn(BaseModel):
    det_ids: List[int]
    decision: str                      # confirmed | rejected | relabeled | uncertain
    corrected_label: Optional[str] = None
    reviewer: str
    notes: Optional[str] = None
    tags: List[str] = []


class NoteIn(BaseModel):
    notes: Optional[str] = None
    tags: List[str] = []


def _clean_tags(tags: List[str]) -> List[str]:
    out = sorted({t.strip().lower().replace(" ", "_") for t in tags if t and t.strip()})
    if any(len(t) > 40 for t in out):
        raise HTTPException(400, "tags are short words such as hermit_crab")
    return out


def _sync_annotation(cur, det_id: int) -> None:
    """Keep the detection's one review annotation in step with its latest review."""
    cur.execute("""SELECT rv.decision, rv.corrected_taxon_id, rv.reviewer, d.image_id, d.top_taxon_id,
                          d.x1, d.y1, d.x2, d.y2, COALESCE(r.stereo_side, 'left')
                   FROM detections d JOIN runs r USING (run_id)
                   LEFT JOIN LATERAL (SELECT * FROM reviews WHERE det_id = d.det_id
                                      ORDER BY reviewed_at DESC, review_id DESC LIMIT 1) rv ON TRUE
                   WHERE d.det_id = %s""", (det_id,))
    decision, corrected, reviewer, image_id, top, x1, y1, x2, y2, side = cur.fetchone()
    if decision in ("confirmed", "relabeled"):
        taxon = corrected if decision == "relabeled" else top
        cur.execute("""INSERT INTO annotations (image_id, taxon_id, x1, y1, x2, y2, source, det_id,
                                                source_key, annotator, stereo_side)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (det_id) WHERE source IN ('review_confirmed', 'review_relabeled')
                       DO UPDATE SET taxon_id = EXCLUDED.taxon_id, source = EXCLUDED.source,
                                     annotator = EXCLUDED.annotator, qa_status = 'accepted', created_at = now()""",
                    (image_id, taxon, x1, y1, x2, y2, f"review_{decision}", det_id,
                     f"labeler:det:{det_id}", reviewer, side))
    else:   # rejected, uncertain, or no review left
        cur.execute("UPDATE annotations SET qa_status = 'excluded' WHERE det_id = %s AND source IN %s",
                    (det_id, REVIEW_SOURCES))


@app.delete("/api/reviews/{review_id}")
def undo_review(review_id: int):
    """Undo a decision: remove the review and restore the box to its previous state."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM reviews WHERE review_id = %s RETURNING det_id", (review_id,))
            row = cur.fetchone()
            if row is None:
                raise HTTPException(404, "no such review")
            _sync_annotation(cur, row[0])
        return {"undone": review_id, "det_id": row[0]}
    finally:
        conn.close()


@app.post("/api/reviews", status_code=201)
def review(body: ReviewIn):
    if body.decision not in ("confirmed", "rejected", "relabeled", "uncertain"):
        raise HTTPException(400, "decision must be confirmed, rejected, relabeled or uncertain")
    if not body.reviewer.strip():
        raise HTTPException(400, "reviewer is required")
    tags = _clean_tags(body.tags)
    notes = (body.notes or "").strip() or None
    if (body.decision == "relabeled") != bool(body.corrected_label):
        raise HTTPException(400, "a relabel needs corrected_label, and only a relabel takes one")
    conn = _connect()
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
                cur.execute("""INSERT INTO reviews (det_id, decision, corrected_taxon_id, reviewer, notes, tags)
                               VALUES (%s, %s, %s, %s, %s, %s) RETURNING review_id""",
                            (det_id, body.decision, corrected, body.reviewer.strip(), notes, tags))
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


class CompleteIn(BaseModel):
    run_id: int
    reviewer: str
    complete: bool = True
    force: bool = False


@app.post("/api/images/{image_id}/complete")
def mark_complete(image_id: int, body: CompleteIn):
    """Mark an image complete for the run's system and eye: every crab (or star) in
    that half of the frame is boxed and labeled. Refused while the run still has
    unlabeled boxes on it (force to override), and if the image is already
    complete in the other eye."""
    if not body.reviewer.strip():
        raise HTTPException(400, "reviewer is required")
    run = _rows("""SELECT m.system, COALESCE(r.stereo_side, 'left') AS side FROM runs r
                   JOIN models m USING (model_id) WHERE r.run_id = %(r)s""", {"r": body.run_id})
    if not run or not run[0]["system"]:
        raise HTTPException(404, "run has no model system")
    system, side = run[0]["system"], run[0]["side"]
    if not body.complete:
        _rows("DELETE FROM image_status WHERE image_id = %(i)s AND system = %(s)s AND completed_by LIKE 'labeler:%%'",
              {"i": image_id, "s": system})
        left_ = _rows("SELECT completed_by FROM image_status WHERE image_id = %(i)s AND system = %(s)s",
                      {"i": image_id, "s": system})
        if left_:   # completeness from the original annotations is not the labeler's to remove
            raise HTTPException(409, f"complete from {left_[0]['completed_by']}; only labeler marks can be undone")
        return {"image_id": image_id, "system": system, "complete": False}
    other = _rows("SELECT stereo_side, completed_by FROM image_status WHERE image_id = %(i)s AND system = %(s)s",
                  {"i": image_id, "s": system})
    if other and other[0]["stereo_side"] != side:
        raise HTTPException(409, f"already complete in the {other[0]['stereo_side']} eye ({other[0]['completed_by']})")
    left = sum(not b["labeled"] for b in _image_boxes(image_id, system, side))
    if left and not body.force:
        raise HTTPException(409, f"{left} box(es) on this image are not labeled yet")
    _rows("""INSERT INTO image_status (image_id, system, complete, completed_by, stereo_side)
             VALUES (%(i)s, %(s)s, TRUE, %(by)s, %(side)s)
             ON CONFLICT (image_id, system) DO UPDATE SET complete = TRUE, completed_at = now(),
                 completed_by = CASE WHEN image_status.completed_by LIKE 'original%%'
                                     THEN image_status.completed_by ELSE EXCLUDED.completed_by END""",
          {"i": image_id, "s": system, "by": f"labeler:{body.reviewer.strip()}", "side": side})
    return {"image_id": image_id, "system": system, "stereo_side": side, "complete": True}


class DrawIn(BaseModel):
    run_id: int
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    reviewer: str
    confidence: Optional[float] = None   # the annotator's confidence in the label, 0-1


@app.post("/api/images/{image_id}/annotations", status_code=201)
def draw_box(image_id: int, body: DrawIn):
    """A box the detector missed, drawn on the run's eye image (eye pixel coordinates)."""
    import uuid
    if not body.reviewer.strip():
        raise HTTPException(400, "reviewer is required")
    run = _rows("""SELECT m.system, COALESCE(r.stereo_side, 'left') AS side, ri.width, ri.height
                   FROM runs r JOIN models m USING (model_id)
                   LEFT JOIN run_images ri ON ri.run_id = r.run_id AND ri.image_id = %(i)s
                   WHERE r.run_id = %(r)s""", {"r": body.run_id, "i": image_id})
    if not run:
        raise HTTPException(404, "no such run")
    system, side, W, H = run[0]["system"], run[0]["side"], run[0]["width"], run[0]["height"]
    taxon = _rows("SELECT taxon_id, system FROM taxa WHERE label = %(l)s", {"l": body.label})
    if not taxon or taxon[0]["system"] != system:
        raise HTTPException(400, f"{body.label} is not a {system} label")
    x1, x2 = sorted((body.x1, body.x2)); y1, y2 = sorted((body.y1, body.y2))
    if W and H:
        x1, x2 = max(0.0, x1), min(float(W), x2); y1, y2 = max(0.0, y1), min(float(H), y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        raise HTTPException(400, "box too small")
    if body.confidence is not None and not 0 <= body.confidence <= 1:
        raise HTTPException(400, "confidence is between 0 and 1")
    row = _rows("""INSERT INTO annotations (image_id, taxon_id, x1, y1, x2, y2, source, source_key, annotator,
                                            stereo_side, confidence)
                   VALUES (%(i)s, %(t)s, %(x1)s, %(y1)s, %(x2)s, %(y2)s, 'manual_labeler', %(k)s, %(a)s, %(e)s, %(c)s)
                   RETURNING ann_id""",
                {"i": image_id, "t": taxon[0]["taxon_id"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                 "k": f"labeler:draw:{uuid.uuid4()}", "a": body.reviewer.strip(), "e": side,
                 "c": body.confidence})
    return {"ann_id": row[0]["ann_id"] if row else None}


@app.delete("/api/annotations/{ann_id}")
def delete_drawn(ann_id: int):
    """Remove a box drawn in the labeler (other annotations are not the labeler's to delete)."""
    row = _rows("DELETE FROM annotations WHERE ann_id = %(a)s AND source = 'manual_labeler' RETURNING ann_id",
                {"a": ann_id})
    if not row:
        raise HTTPException(404, "no drawn box with that id")
    return {"deleted": ann_id}


@app.patch("/api/reviews/{review_id}")
def edit_note(review_id: int, body: NoteIn):
    """Change the notes and tags of a review without a new decision."""
    rows = _rows("UPDATE reviews SET notes = %(n)s, tags = %(t)s WHERE review_id = %(r)s "
                 "RETURNING review_id, det_id, notes, tags",
                 {"n": (body.notes or "").strip() or None, "t": _clean_tags(body.tags), "r": review_id})
    if not rows:
        raise HTTPException(404, "no such review")
    return rows[0]


@app.patch("/api/annotations/{ann_id}")
def tag_annotation(ann_id: int, body: NoteIn):
    """Set the notes and tags of an annotation itself: how an original box (one no
    detection review covers, such as a star24 training box) carries predation and
    the other tags. Reviewed detections keep theirs on the review."""
    rows = _rows("UPDATE annotations SET notes = %(n)s, tags = %(t)s WHERE ann_id = %(a)s "
                 "RETURNING ann_id, notes, tags",
                 {"n": (body.notes or "").strip() or None, "t": _clean_tags(body.tags), "a": ann_id})
    if not rows:
        raise HTTPException(404, "no such annotation")
    return rows[0]


@app.get("/api/tags")
def tags():
    used = _rows("""SELECT tag, count(*) AS n FROM (
                        SELECT unnest(tags) AS tag FROM reviews
                        UNION ALL SELECT unnest(tags) FROM annotations) x
                     GROUP BY tag ORDER BY n DESC""")
    preset = [t for t in TAGS if t not in {u["tag"] for u in used}]
    return {"preset": list(TAGS), "used": used + [{"tag": t, "n": 0} for t in preset]}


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

-- A box reviewed in one run counts as reviewed in every run: runs create their
-- own detections for the same animal, so "already labeled" is decided by
-- overlap (IoU >= 0.5 on the same image), not by detection id.

CREATE OR REPLACE FUNCTION box_iou(ax1 float8, ay1 float8, ax2 float8, ay2 float8,
                                   bx1 float8, by1 float8, bx2 float8, by2 float8)
RETURNS float8 LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN inter <= 0 THEN 0
                ELSE inter / NULLIF((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter, 0) END
    FROM (SELECT GREATEST(0, LEAST(ax2, bx2) - GREATEST(ax1, bx1))
               * GREATEST(0, LEAST(ay2, by2) - GREATEST(ay1, by1)) AS inter) s
$$;

-- What is already known about each detection's box, from any run or annotation:
-- the latest review of an overlapping detection, and an overlapping accepted annotation.
CREATE VIEW detection_known AS
SELECT q.det_id,
       kr.known_decision, kr.known_label, kr.known_det_id, kr.known_run_id,
       ka.ann_label, ka.ann_source
FROM detection_queue q
LEFT JOIN LATERAL (
    SELECT lr.decision::text AS known_decision,
           CASE lr.decision WHEN 'relabeled' THEN ct.label
                            WHEN 'confirmed' THEN rt.label END AS known_label,
           d2.det_id AS known_det_id, d2.run_id AS known_run_id
    FROM detections d2
    JOIN latest_reviews lr ON lr.det_id = d2.det_id
    LEFT JOIN taxa ct ON ct.taxon_id = lr.corrected_taxon_id
    LEFT JOIN taxa rt ON rt.taxon_id = d2.top_taxon_id
    WHERE d2.image_id = q.image_id
      AND box_iou(q.x1, q.y1, q.x2, q.y2, d2.x1, d2.y1, d2.x2, d2.y2) >= 0.5
    ORDER BY lr.reviewed_at DESC, lr.review_id DESC
    LIMIT 1) kr ON TRUE
LEFT JOIN LATERAL (
    SELECT t.label AS ann_label, a.source AS ann_source
    FROM annotations a JOIN taxa t USING (taxon_id)
    WHERE a.image_id = q.image_id AND a.qa_status = 'accepted'
      AND box_iou(q.x1, q.y1, q.x2, q.y2, a.x1, a.y1, a.x2, a.y2) >= 0.5
    ORDER BY a.created_at DESC
    LIMIT 1) ka ON TRUE;

-- Labeler support.
-- 1) The size of the image a run's detector saw (one stereo eye), so boxes can
--    be drawn on that run's context thumbnail at the right scale.
ALTER TABLE run_images ADD COLUMN width INTEGER, ADD COLUMN height INTEGER;

-- 2) One annotation per reviewed detection, updated when the decision changes:
--    a later rejection marks it excluded rather than leaving a stale label.
--    Old viewer imports can hold two review annotations for one detection (it was
--    reviewed twice): keep the newest, and exclude it if the latest decision is
--    no longer a confirm or relabel. Every review row is kept either way.
DELETE FROM annotations a USING annotations b
WHERE a.det_id = b.det_id
  AND a.source IN ('review_confirmed', 'review_relabeled')
  AND b.source IN ('review_confirmed', 'review_relabeled')
  AND (a.created_at, a.ann_id) < (b.created_at, b.ann_id);

UPDATE annotations a SET qa_status = 'excluded'
FROM (SELECT DISTINCT ON (det_id) det_id, decision FROM reviews
      ORDER BY det_id, reviewed_at DESC, review_id DESC) lr
WHERE a.det_id = lr.det_id
  AND a.source IN ('review_confirmed', 'review_relabeled')
  AND lr.decision NOT IN ('confirmed', 'relabeled');

CREATE UNIQUE INDEX IF NOT EXISTS idx_annotations_det_review
    ON annotations (det_id) WHERE source IN ('review_confirmed', 'review_relabeled');

-- 3) Each detection with its predicted label and latest review, the base of every queue.
CREATE VIEW detection_queue AS
SELECT d.det_id, d.run_id, d.image_id, d.x1, d.y1, d.x2, d.y2, d.det_conf, d.crop_path,
       r.assets_dir, r.model_id, m.name AS model_name, m.system,
       t.label AS pred_label, t.genus AS pred_genus,
       i.imagename, i.year, i.region, i.cell_lat, i.cell_lon, i.section_id,
       ri.context_path, ri.width AS eye_width, ri.height AS eye_height, ri.stereo_crop_x_offset,
       lr.decision, lr.corrected_taxon_id, ct.label AS corrected_label, lr.reviewer, lr.reviewed_at
FROM detections d
JOIN runs r USING (run_id)
LEFT JOIN models m USING (model_id)
LEFT JOIN taxa t ON t.taxon_id = d.top_taxon_id
JOIN images i USING (image_id)
LEFT JOIN run_images ri ON ri.run_id = d.run_id AND ri.image_id = d.image_id
LEFT JOIN latest_reviews lr ON lr.det_id = d.det_id
LEFT JOIN taxa ct ON ct.taxon_id = lr.corrected_taxon_id;

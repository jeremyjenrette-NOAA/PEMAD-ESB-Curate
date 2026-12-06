-- Box coordinates are relative to the stereo eye they were measured in.
-- Training images were cut from the LEFT eye, except 2024, cut from the RIGHT.
-- A run's detections use the run's --stereo-side. Record the eye on every
-- annotation and on each image's completeness, and only compare or export
-- boxes from the same eye.

ALTER TABLE annotations  ADD COLUMN stereo_side TEXT CHECK (stereo_side IN ('left', 'right', 'full'));
ALTER TABLE image_status ADD COLUMN stereo_side TEXT CHECK (stereo_side IN ('left', 'right', 'full'));

-- reviewed boxes: the eye of the run that produced the detection
UPDATE annotations a SET stereo_side = COALESCE(r.stereo_side, 'left')
FROM detections d JOIN runs r USING (run_id)
WHERE a.det_id = d.det_id AND a.stereo_side IS NULL;

-- original training annotations and completeness: 2024 right, every other year left
UPDATE annotations a SET stereo_side = CASE WHEN i.year = 2024 THEN 'right' ELSE 'left' END
FROM images i WHERE a.image_id = i.image_id AND a.stereo_side IS NULL;
UPDATE image_status st SET stereo_side = CASE WHEN i.year = 2024 THEN 'right' ELSE 'left' END
FROM images i WHERE st.image_id = i.image_id AND st.stereo_side IS NULL;

ALTER TABLE annotations  ALTER COLUMN stereo_side SET NOT NULL;
ALTER TABLE image_status ALTER COLUMN stereo_side SET NOT NULL;

-- detection_queue: carry the run's eye
CREATE OR REPLACE VIEW detection_queue AS
SELECT d.det_id, d.run_id, d.image_id, d.x1, d.y1, d.x2, d.y2, d.det_conf, d.crop_path,
       r.assets_dir, r.model_id, m.name AS model_name, m.system,
       t.label AS pred_label, t.genus AS pred_genus,
       i.imagename, i.year, i.region, i.cell_lat, i.cell_lon, i.section_id,
       ri.context_path, ri.width AS eye_width, ri.height AS eye_height, ri.stereo_crop_x_offset,
       lr.decision, lr.corrected_taxon_id, ct.label AS corrected_label, lr.reviewer, lr.reviewed_at,
       COALESCE(r.stereo_side, 'left') AS stereo_side
FROM detections d
JOIN runs r USING (run_id)
LEFT JOIN models m USING (model_id)
LEFT JOIN taxa t ON t.taxon_id = d.top_taxon_id
JOIN images i USING (image_id)
LEFT JOIN run_images ri ON ri.run_id = d.run_id AND ri.image_id = d.image_id
LEFT JOIN latest_reviews lr ON lr.det_id = d.det_id
LEFT JOIN taxa ct ON ct.taxon_id = lr.corrected_taxon_id;

-- detection_known: overlap only counts within the same eye
CREATE OR REPLACE VIEW detection_known AS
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
    JOIN runs r2 ON r2.run_id = d2.run_id
    JOIN latest_reviews lr ON lr.det_id = d2.det_id
    LEFT JOIN taxa ct ON ct.taxon_id = lr.corrected_taxon_id
    LEFT JOIN taxa rt ON rt.taxon_id = d2.top_taxon_id
    WHERE d2.image_id = q.image_id
      AND COALESCE(r2.stereo_side, 'left') = q.stereo_side
      AND box_iou(q.x1, q.y1, q.x2, q.y2, d2.x1, d2.y1, d2.x2, d2.y2) >= 0.5
    ORDER BY lr.reviewed_at DESC, lr.review_id DESC
    LIMIT 1) kr ON TRUE
LEFT JOIN LATERAL (
    SELECT t.label AS ann_label, a.source AS ann_source
    FROM annotations a JOIN taxa t USING (taxon_id)
    WHERE a.image_id = q.image_id AND a.qa_status = 'accepted' AND a.stereo_side = q.stereo_side
      AND box_iou(q.x1, q.y1, q.x2, q.y2, a.x1, a.y1, a.x2, a.y2) >= 0.5
    ORDER BY a.created_at DESC
    LIMIT 1) ka ON TRUE;

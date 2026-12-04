-- 1) Frame sources differ in density: metadata1.csv holds about one recorded
--    frame in five, allimg_2026 holds every frame. `frame_stride` records that,
--    so sampling can be asked for as "one recorded frame in N" everywhere.
ALTER TABLE sections ADD COLUMN frame_stride INTEGER;
UPDATE sections SET frame_stride = CASE source WHEN 'metadata1' THEN 5 ELSE 1 END;
ALTER TABLE frames ADD COLUMN frame_stride INTEGER;
UPDATE frames SET frame_stride = CASE source WHEN 'metadata1' THEN 5 ELSE 1 END;

-- 2) What a run was, and which images it looked at (an image with no
--    detections is information too).
ALTER TABLE runs
    ADD COLUMN model_type       TEXT,
    ADD COLUMN stereo_side      TEXT,
    ADD COLUMN input_file_uri   TEXT,
    ADD COLUMN output_file_uri  TEXT,
    ADD COLUMN yaml_config      TEXT,
    ADD COLUMN image_count      INTEGER,
    ADD COLUMN detection_count  INTEGER,
    ADD COLUMN probs_complete   BOOLEAN NOT NULL DEFAULT FALSE;   -- TRUE once runs carry every node's probability

CREATE TABLE run_images (
    run_id            INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    image_id          BIGINT NOT NULL REFERENCES images(image_id),
    stereo_crop_x_offset INTEGER NOT NULL DEFAULT 0,
    context_path      TEXT,
    PRIMARY KEY (run_id, image_id)
);

-- Where an old viewer review came from, so re-importing adds nothing.
ALTER TABLE reviews ADD COLUMN source_key TEXT UNIQUE;

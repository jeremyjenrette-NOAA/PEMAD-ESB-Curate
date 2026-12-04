-- Frame index: every recorded frame we have metadata for, assigned to a tow
-- and a one-hour section. Annotated or inferred images live in `images`;
-- `frames` is the much larger pool that inference input lists are drawn from.

CREATE TABLE frames (
    frame_key       TEXT PRIMARY KEY,                    -- image name without extension
    imagename       TEXT NOT NULL,                       -- as the source table spells it
    year            INTEGER NOT NULL,
    cruise_id       TEXT,
    ts              TIMESTAMPTZ NOT NULL,                -- from the image name
    lat             DOUBLE PRECISION NOT NULL,
    lon             DOUBLE PRECISION NOT NULL,
    bottom_depth_m  DOUBLE PRECISION,
    altitude_m      DOUBLE PRECISION,
    region          TEXT,
    depth_band      TEXT,
    cell_lat        INTEGER,
    cell_lon        INTEGER,
    tow_id          TEXT NOT NULL REFERENCES tows(tow_id),
    section_id      TEXT NOT NULL REFERENCES sections(section_id),
    source          TEXT NOT NULL                        -- metadata1 | allimg_2026 | ...
);
CREATE INDEX idx_frames_section ON frames (section_id);
CREATE INDEX idx_frames_year_region ON frames (year, region);

ALTER TABLE sections
    ADD COLUMN lat            DOUBLE PRECISION,
    ADD COLUMN lon            DOUBLE PRECISION,
    ADD COLUMN depth_median_m DOUBLE PRECISION,
    ADD COLUMN source         TEXT;

-- Which image belongs to which frame (annotated images are a subset of frames).
ALTER TABLE images ADD COLUMN frame_key TEXT;
CREATE INDEX idx_images_frame_key ON images (frame_key);

-- Sections with their annotation coverage, for choosing where to work next.
CREATE VIEW section_coverage AS
SELECT s.section_id, s.year, s.region, s.depth_band, s.cell_lat, s.cell_lon, s.n_frames,
       count(DISTINCT i.image_id) FILTER (WHERE st.system = 'crab' AND st.complete) AS crab_complete_images,
       count(DISTINCT i.image_id) FILTER (WHERE st.system = 'star' AND st.complete) AS star_complete_images,
       (SELECT string_agg(design, ',') FROM selections sel WHERE sel.section_id = s.section_id) AS selected_as
FROM sections s
LEFT JOIN images i ON i.section_id = s.section_id
LEFT JOIN image_status st ON st.image_id = i.image_id
GROUP BY s.section_id;

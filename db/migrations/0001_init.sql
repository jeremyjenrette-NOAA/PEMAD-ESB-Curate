-- PEMAD-ESB-Curate: local archive of crab and sea star annotations, model
-- detections and reviews. One row per image, labels as taxon ids, provenance
-- on every annotation. Applied by `curate init-db`.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The genus -> species tree. `label` is the only label string anywhere in
-- the database: 'Cancer', 'Cancer_borealis', 'Asterias_forbesi', ...
CREATE TABLE taxa (
    taxon_id     SERIAL PRIMARY KEY,
    system       TEXT NOT NULL CHECK (system IN ('crab', 'star')),
    rank         TEXT NOT NULL CHECK (rank IN ('genus', 'species')),
    label        TEXT NOT NULL UNIQUE,
    genus        TEXT NOT NULL,
    species      TEXT,                                  -- epithet; NULL for a genus
    common_name  TEXT,
    parent_id    INTEGER REFERENCES taxa(taxon_id),     -- species -> its genus
    report_level TEXT NOT NULL DEFAULT 'species'
                 CHECK (report_level IN ('genus', 'species')),
    CHECK ((rank = 'genus') = (species IS NULL)),
    CHECK ((rank = 'genus') = (parent_id IS NULL))
);

-- Other spellings met in older files and model outputs, mapped onto taxa.
CREATE TABLE taxon_aliases (
    alias     TEXT PRIMARY KEY,                         -- stored lower-case
    taxon_id  INTEGER NOT NULL REFERENCES taxa(taxon_id)
);

-- Sampling units: a tow is continuous imaging; a section is one hour of a tow.
CREATE TABLE tows (
    tow_id      TEXT PRIMARY KEY,                       -- e.g. 202207_t003
    cruise_id   TEXT,
    year        INTEGER NOT NULL,
    start_ts    TIMESTAMPTZ,
    end_ts      TIMESTAMPTZ,
    n_frames    INTEGER
);

CREATE TABLE sections (
    section_id   TEXT PRIMARY KEY,                      -- e.g. 202207_t003_s07
    tow_id       TEXT NOT NULL REFERENCES tows(tow_id),
    year         INTEGER NOT NULL,
    region       TEXT,                                  -- GB | MAB | SNE
    depth_band   TEXT,
    cell_lat     INTEGER,                               -- floor of the section's mean latitude
    cell_lon     INTEGER,
    start_ts     TIMESTAMPTZ,
    end_ts       TIMESTAMPTZ,
    n_frames     INTEGER
);

CREATE TABLE images (
    image_id         BIGSERIAL PRIMARY KEY,
    imagename        TEXT NOT NULL UNIQUE,              -- e.g. 202203.20220515.040027999.2549.png
    year             INTEGER,
    cruise_id        TEXT,
    platform         TEXT,                              -- HabCam | AUV_Polaris | AUV_Stella ...
    section_id       TEXT REFERENCES sections(section_id),
    ts               TIMESTAMPTZ,
    lat              DOUBLE PRECISION,
    lon              DOUBLE PRECISION,
    region           TEXT,
    bottom_depth_m   DOUBLE PRECISION,
    altitude_m       DOUBLE PRECISION,
    fov_m2           DOUBLE PRECISION,
    mm_per_px        DOUBLE PRECISION,
    temperature_c    DOUBLE PRECISION,
    backscatter_ntu  DOUBLE PRECISION,
    cell_lat         INTEGER,
    cell_lon         INTEGER,
    rel_path         TEXT,                              -- relative to CURATE_IMAGE_ROOT; NULL = not on disk
    sha1             TEXT,
    width            INTEGER,
    height           INTEGER
);
CREATE INDEX idx_images_year_region ON images (year, region);
CREATE INDEX idx_images_section ON images (section_id);

-- Whether every animal of a system in an image has been boxed. An image
-- enters detector training for a system only when complete for it.
CREATE TABLE image_status (
    image_id      BIGINT NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    system        TEXT NOT NULL CHECK (system IN ('crab', 'star')),
    complete      BOOLEAN NOT NULL,
    completed_by  TEXT,
    completed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    note          TEXT,
    PRIMARY KEY (image_id, system)
);

-- Which sections were picked, and why. Systematic sections feed calibration
-- and testing; targeted ones feed training only.
CREATE TABLE selections (
    selection_id  SERIAL PRIMARY KEY,
    section_id    TEXT NOT NULL REFERENCES sections(section_id),
    design        TEXT NOT NULL CHECK (design IN ('systematic', 'targeted')),
    incl_prob     DOUBLE PRECISION,
    reason        TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (section_id, design)
);

CREATE TABLE models (
    model_id          SERIAL PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE,              -- e.g. 24star_yolo12m_gcp_20261001_184534
    system            TEXT NOT NULL CHECK (system IN ('crab', 'star')),
    weights_sha1      TEXT,
    classifier_sha1   TEXT,
    taxonomy_version  TEXT,
    dataset_version   TEXT
);

CREATE TABLE runs (
    run_id         SERIAL PRIMARY KEY,
    model_id       INTEGER REFERENCES models(model_id),
    run_card_uri   TEXT UNIQUE,
    run_card_sha1  TEXT UNIQUE,
    run_card       JSONB,
    created_at     TIMESTAMPTZ,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    assets_dir     TEXT                                  -- local folder with crops and context thumbnails
);

CREATE TABLE detections (
    det_id      BIGSERIAL PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    image_id    BIGINT NOT NULL REFERENCES images(image_id),
    x1 DOUBLE PRECISION NOT NULL, y1 DOUBLE PRECISION NOT NULL,
    x2 DOUBLE PRECISION NOT NULL, y2 DOUBLE PRECISION NOT NULL,
    det_conf    DOUBLE PRECISION NOT NULL,
    top_taxon_id INTEGER REFERENCES taxa(taxon_id),      -- convenience; the tree is in detection_probs
    crop_path   TEXT
);
CREATE INDEX idx_detections_image ON detections (image_id);
CREATE INDEX idx_detections_run ON detections (run_id);

-- One row per tree node: genus probabilities and conditional species
-- probabilities (p(species | genus)).
CREATE TABLE detection_probs (
    det_id    BIGINT NOT NULL REFERENCES detections(det_id) ON DELETE CASCADE,
    taxon_id  INTEGER NOT NULL REFERENCES taxa(taxon_id),
    prob      DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (det_id, taxon_id)
);

CREATE TYPE review_decision AS ENUM ('confirmed', 'rejected', 'relabeled', 'uncertain');

CREATE TABLE reviews (
    review_id          BIGSERIAL PRIMARY KEY,
    det_id             BIGINT NOT NULL REFERENCES detections(det_id) ON DELETE CASCADE,
    decision           review_decision NOT NULL,
    corrected_taxon_id INTEGER REFERENCES taxa(taxon_id),
    reviewer           TEXT NOT NULL,
    reviewed_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    notes              TEXT,
    CHECK ((decision = 'relabeled') = (corrected_taxon_id IS NOT NULL))
);
CREATE INDEX idx_reviews_det_latest ON reviews (det_id, reviewed_at DESC);

-- Every box a person labeled, whatever its origin.
CREATE TABLE annotations (
    ann_id      BIGSERIAL PRIMARY KEY,
    image_id    BIGINT NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    taxon_id    INTEGER NOT NULL REFERENCES taxa(taxon_id),
    x1 DOUBLE PRECISION NOT NULL, y1 DOUBLE PRECISION NOT NULL,
    x2 DOUBLE PRECISION NOT NULL, y2 DOUBLE PRECISION NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('manual_original', 'manual_labeler',
                                                'review_confirmed', 'review_relabeled')),
    det_id      BIGINT REFERENCES detections(det_id),
    source_key  TEXT NOT NULL UNIQUE,                    -- makes every loader idempotent
    annotator   TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    qa_status   TEXT NOT NULL DEFAULT 'accepted' CHECK (qa_status IN ('accepted', 'flagged', 'excluded')),
    CHECK (x2 > x1 AND y2 > y1)
);
CREATE INDEX idx_annotations_image ON annotations (image_id);
CREATE INDEX idx_annotations_taxon ON annotations (taxon_id);

-- Frozen training sets: which image went to which split.
CREATE TABLE dataset_versions (
    dataset_version_id  SERIAL PRIMARY KEY,
    name                TEXT NOT NULL UNIQUE,            -- e.g. crab2226, star24
    system              TEXT NOT NULL CHECK (system IN ('crab', 'star')),
    source_file         TEXT,
    sha1                TEXT,
    frozen_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE splits (
    dataset_version_id  INTEGER NOT NULL REFERENCES dataset_versions(dataset_version_id) ON DELETE CASCADE,
    image_id            BIGINT NOT NULL REFERENCES images(image_id),
    split               TEXT NOT NULL,                   -- train | test_GAM_train | test_GAM_test
    transect_block_id   TEXT,
    PRIMARY KEY (dataset_version_id, image_id)
);

-- Views ------------------------------------------------------------------

CREATE VIEW latest_reviews AS
SELECT DISTINCT ON (det_id) *
FROM reviews
ORDER BY det_id, reviewed_at DESC, review_id DESC;

-- Box counts by system, region, year and label: the coverage dashboard.
CREATE VIEW coverage AS
SELECT t.system, i.region, i.year, t.label, t.rank,
       count(*)                   AS boxes,
       count(DISTINCT a.image_id) AS images
FROM annotations a
JOIN images i USING (image_id)
JOIN taxa t USING (taxon_id)
WHERE a.qa_status = 'accepted'
GROUP BY t.system, i.region, i.year, t.label, t.rank;

INSERT INTO schema_migrations (version) VALUES ('0001_init');

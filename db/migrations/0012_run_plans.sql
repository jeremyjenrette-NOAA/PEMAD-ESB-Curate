-- Run plans: what a run is for, and how far `curate run` has carried it.
-- A plan is written from a spec file (runs/specs/<name>.yaml). Each step of
-- `curate run` records what it made here, so the same command picks up where
-- it stopped, and `curate runs` lists every run with its purpose.

CREATE TABLE run_plans (
    plan_id         SERIAL PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,                 -- from the spec; names the assets folder too
    system          TEXT NOT NULL CHECK (system IN ('crab', 'star')),
    purpose         TEXT,                                 -- why the run exists, in the spec's words
    model_type      TEXT,                                 -- key in model_runtime_definitions.json
    model_name      TEXT,                                 -- detector/classifier set, as in models.name
    data_summary    TEXT,                                 -- e.g. '12 sections, one in 5'
    spec_path       TEXT,
    spec_yaml       TEXT,                                 -- the spec as last run
    spec_sha1       TEXT,
    status          TEXT NOT NULL DEFAULT 'planned'
                    CHECK (status IN ('planned', 'frames_ready', 'triggered', 'finished',
                                      'exported', 'ingested', 'failed')),
    failed_step     TEXT,
    error           TEXT,
    frames_path     TEXT,
    frame_count     INTEGER,
    input_file_uri  TEXT,
    input_count     INTEGER,
    missing_count   INTEGER,
    run_card_uri    TEXT,
    output_file_uri TEXT,
    triggered_at    TIMESTAMPTZ,
    batch_job       TEXT,
    batch_state     TEXT,
    assets_dir      TEXT,
    run_id          INTEGER UNIQUE REFERENCES runs(run_id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Runs loaded before plans existed get a plan named after their output
-- folder (e.g. star-on-crab2022), with the purpose left blank to fill in.
INSERT INTO run_plans (name, system, model_type, model_name, status, input_file_uri, input_count,
                       run_card_uri, output_file_uri, triggered_at, assets_dir, run_id, created_at)
SELECT COALESCE(substring(r.output_file_uri FROM '([^/]+)/annotations\.json$'), 'run-' || r.run_id),
       m.system, r.model_type, m.name, 'ingested', r.input_file_uri, r.image_count,
       r.run_card_uri, r.output_file_uri, r.created_at, r.assets_dir, r.run_id, COALESCE(r.created_at, now())
FROM runs r JOIN models m USING (model_id)
ORDER BY r.run_id
ON CONFLICT (name) DO NOTHING;

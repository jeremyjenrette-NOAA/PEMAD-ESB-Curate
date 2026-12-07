# PEMAD-ESB-Curate

Local archive, labeler and data-curation tools for the PEMAD-ESB crab and sea star
(scallop predator) workflow. Images, the database and review stay on this machine;
training and inference stay on GCP (PEMAD-ESB-ScalTrain, PEMAD-ESB-Inference).

## Set up

```bash
conda activate <the pemad environment>
pip install -e ".[dev]"

createdb curate                                   # Homebrew PostgreSQL
export CURATE_DSN="postgresql://localhost:5432/curate"
export CURATE_IMAGE_ROOT="/Volumes/PortableSSD/saltnoaa/images"
curate init-db
```

## Load the existing training sets

```bash
curate load-annotations --system crab --dataset crab2226 \
  --split ~/Downloads/annotations_crab2226/dataset_split_crab_multiclass.csv \
  --gt ~/Downloads/annotations_crab2226/groundtruth_crab.csv \
  --image-dir "$CURATE_IMAGE_ROOT/crabdata2226_annotated" --dry-run

curate load-annotations --system star --dataset star24 \
  --split ~/Downloads/annotations_star24/dataset_split_star.csv \
  --gt ~/Downloads/annotations_star24/groundtruth_star_normalized_existing.csv \
  --image-dir "$CURATE_IMAGE_ROOT/star24_annotated" --dry-run

curate coverage
```

Drop `--dry-run` to write. Loading is idempotent: running it again adds nothing.

## Frame index and sections

```bash
pip install -e ".[frames]"          # pyreadr, to read allimg_2026.RData
curate init-db                      # applies 0002_frames.sql
curate build-frames \
  --metadata1 ~/Downloads/metadata1.csv \
  --allimg-2026 ~/saltnoaa/PEMAD-ESB-ScalPred/data/raw/allimg_2026.RData \
  --fixes-2026 ~/saltnoaa/PEMAD-ESB-ScalPred/data/raw/allimg_2026_position_fixes.csv
```

A tow is a run of frames with no gap over 10 minutes; a section is one hour of a tow.
2022-2024 come from `metadata1.csv`, which holds about one recorded frame in five; 2026 comes from
`allimg_2026.RData`, which holds every frame. Each frame and section records its source's
`frame_stride` (5 or 1), and `export-frames --one-in N` always means one *recorded* frame in N,
so the same N gives the same density in every year. Times are taken from the image name: `image_timestamp` in metadata1.csv
runs 12 hours behind it.

```bash
curate export-frames --sections chosen_sections.csv --one-in 5 --out frames.txt
pemad-infer build-input --model <cascade> --habcam frames.txt --upload gs://.../inputs/<name>.json
```

## One-command inference runs

Write a spec, then run it. The spec lives in `runs/specs/` (not committed) and says what the run is
and why:

```yaml
# runs/specs/star-gb-2022-audit.yaml
name: star-gb-2022-audit            # names the run, its assets folder and its run card
system: star
purpose: Audit the star classifier on 2022 Georges Bank sections.
model:
  type: star-cascade                # key in model_runtime_definitions.json
  dir: ~/saltnoaa/PEMAD-ESB-Inference/models/24star_yolo12m_gcp_20261205_001652_cls
  config: ~/saltnoaa/PEMAD-ESB-Inference/configs/two_stage/template.yaml
stereo_side: left
data:
  sections: gb_2022_sections.csv    # a section_id column (or a list); or images: names.txt
  one_in: 5
gcs_prefix: jeremy                  # or set PEMAD_GCS_PREFIX
export:
  context_for: detections           # the default; `all` writes a thumbnail for every frame
```

`model.dir` is a training output folder: `weights/best.pt` is the detector, and the one
`weights/*_tax.pt` and `weights/*_taxonomy.json` are staged as `classifier_weights` and
`taxonomy_json`. Give `model.name`, `model.weights` and `model.extra_weights` instead to name files
one by one.

```bash
pip install -e ~/saltnoaa/PEMAD-ESB-Inference   # same environment; needs gcloud credentials
curate init-db                                    # applies 0012 (run_plans)
curate run runs/specs/star-gb-2022-audit.yaml --dry-run   # check the spec, count frames, show the trigger
curate run runs/specs/star-gb-2022-audit.yaml             # frames, trigger, wait, export, ingest
curate runs                                       # every run: purpose, status, review progress
```

`curate run` goes through five steps and records each one in `run_plans`; running the same command
again carries on from where it stopped:

| Step | Does | Was |
| --- | --- | --- |
| frames | one recorded frame in N from the sections -> `runs/plans/<name>/frames.txt` | `curate export-frames` |
| trigger | stage weights and config, build the input, write the run card, trigger the DAG | `pemad-infer trigger` |
| wait | find this run's Cloud Batch job and wait for it | `--wait`, `pemad-infer status` |
| export | crops, thumbnails, manifest -> `$CURATE_IMAGE_ROOT/viewer_assets_<name>/` | `pemad-infer export-viewer-assets --no-zip` |
| ingest | load into the database; the labeler's run menu shows the name and purpose | `curate ingest-run` |

- Only `trigger` costs money, so it asks first; `--yes` skips the question.
- `--no-wait` checks the job once and stops if it is still running; Ctrl-C while waiting is safe too.
- A failed step is recorded with its error (`curate runs`), and the next `curate run` starts there.
- `--redo export` (or any step) runs that step again and the ones after it; `--until frames` stops early.
- Rewording `purpose` is always fine. Changing the model, data or settings after a run was triggered is
  refused: give the spec a new name, or pass `--redo trigger` to run it again.
- The purpose is written into the run card and the exported manifest as a `plan` block.
- Runs loaded before 0012 got plans named after their output folder (`star-on-crab2022`); record why
  they exist with `curate runs star-on-crab2022 --purpose "..."`.

## Inference runs and reviews (step by step)

```bash
curate init-db      # applies 0003 (frame stride, run columns, run_images)
curate ingest-run --assets-dir "$CURATE_IMAGE_ROOT/viewer_assets_star-cascade_20261002_star" \
  --model 24star_yolo12m_gcp_20261001_184534 --system star
curate ingest-run --assets-dir "$CURATE_IMAGE_ROOT/viewer_assets_star-cascade_20261124_crab" \
  --model 2226crabdata_yolo12n_gcp_20261110_193459 --system crab
curate import-viewer-reviews --backup ~/Downloads/jeremy_db-backups_viewer_dev_backup_20261202.sql
```

`ingest-run` reads the folder `pemad-infer export-viewer-assets --no-zip` writes; no GCS upload is
needed. A run is skipped if its manifest is already loaded. Reviews are matched to local detections
by run, image and box, so ingest a run before importing its reviews. Confirmed and relabeled
detections become annotations; rejected ones stay as reviews (known false positives).

## Conventions

- Labels are `Genus` or `Genus_species` from `taxa.py` (`Cancer_borealis`, `Asterias_forbesi`, ...).
  A genus-only box (`Cancer`, `Henricia`, `Sclerasterias`) is genus-level evidence, never a species.
- An image is marked complete per system. Only complete images enter detector training for that system.
- Every annotation carries its source (`manual_original`, `manual_labeler`, `review_confirmed`,
  `review_relabeled`) and a unique `source_key`.
- Regions (GB, MAB, SNE) are approximate lat/lon boxes, set in `geo.py`.

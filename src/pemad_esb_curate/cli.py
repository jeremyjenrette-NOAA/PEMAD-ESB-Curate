r"""`curate` command line.

    curate init-db                       create or upgrade the schema, seed the taxa
    curate load-annotations --system crab --dataset crab2226 \
        --split dataset_split_crab_multiclass.csv --gt groundtruth_crab.csv \
        --image-dir /Volumes/PortableSSD/saltnoaa/images/crabdata2226_annotated
    curate coverage                      box and image counts by system, region, year, label
    curate export-tags [--tag predation] tagged or noted boxes with place, depth and time, as CSV
    curate build-frames --metadata1 metadata1.csv \
        --allimg-2026 allimg_2026.RData --fixes-2026 allimg_2026_position_fixes.csv
                                         frame index, tows and one-hour sections
    curate export-frames --sections sel.csv --one-in 5 --out frames.txt
                                         image names for pemad-infer build-input --habcam
    curate ingest-run --assets-dir <export-viewer-assets folder> --model <name> --system star
                                         load a run's detections into the database
    curate import-viewer-reviews --backup viewer_dev_backup.sql
                                         bring the old Cloud SQL viewer's reviews across
    curate run runs/specs/<name>.yaml    one inference run from a spec: frames, trigger, wait,
                                         export, ingest; run it again to continue where it stopped
    curate runs [<name> [--purpose ...]] every run plan with its purpose, status and review progress
    curate backfill                      fill run image sizes for runs ingested before 0004
    curate serve [--port 8001]           the review labeler, at http://localhost:8001
    curate snapshot                      dump the database to runs/curate_<time>.dump (for sharing or backup)
    curate export-training --system star --out-dir runs/export_star_<date> [--base-dataset star24]
                                         groundtruth + dataset_split CSVs for ScalTrain

The database comes from --dsn or CURATE_DSN; image paths are stored relative
to CURATE_IMAGE_ROOT.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import config, loaders


def cmd_init_db(args):
    from . import db
    conn = db.connect(args.dsn)
    applied = db.migrate(conn)
    ids = db.seed_taxa(conn)
    print(f"migrations applied: {applied or 'none (up to date)'}; taxa: {len(ids)}")


def cmd_load_annotations(args):
    split = pd.read_csv(args.split, low_memory=False)
    gt = loaders.read_ground_truth(args.gt)
    image_dir = Path(args.image_dir) if args.image_dir else None
    s = loaders.build_annotation_set(args.system, args.dataset, split, gt, gt_file=args.gt,
                                     image_dir=image_dir, image_root=config.image_root(), sha1=args.sha1)
    print(s.summary())
    if args.dry_run:
        print("dry run: nothing written")
        return
    if s.unmapped_labels and not args.allow_unmapped:
        sys.exit("stopping: unmapped labels (add them to taxa.ALIASES, or pass --allow-unmapped)")
    from . import db
    counts = db.write_annotation_set(db.connect(args.dsn), s, source_file=str(args.split))
    print(f"written: {counts}")


def cmd_export_tags(args):
    """Every tagged or noted box with where and when it was seen: the latest review
    per detection (kind = review) and annotations tagged themselves, such as
    original training boxes (kind = annotation)."""
    from . import db
    conn = db.connect(args.dsn)
    df = pd.read_sql("""
        SELECT 'review' AS kind, rv.det_id, NULL::bigint AS ann_id, d.run_id, m.name AS model, m.system, i.imagename, i.year, i.region,
               i.lat, i.lon, i.cell_lat, i.cell_lon, i.bottom_depth_m, i.ts,
               COALESCE(r.stereo_side, 'left') AS stereo_side, d.x1, d.y1, d.x2, d.y2, d.det_conf,
               pt.label AS predicted, rv.decision::text AS decision, ct.label AS corrected,
               array_to_string(rv.tags, ';') AS tags, rv.notes, rv.reviewer, rv.reviewed_at
        FROM (SELECT DISTINCT ON (det_id) * FROM reviews ORDER BY det_id, reviewed_at DESC, review_id DESC) rv
        JOIN detections d USING (det_id) JOIN runs r USING (run_id) LEFT JOIN models m USING (model_id)
        JOIN images i ON i.image_id = d.image_id
        LEFT JOIN taxa pt ON pt.taxon_id = d.top_taxon_id LEFT JOIN taxa ct ON ct.taxon_id = rv.corrected_taxon_id
        WHERE cardinality(rv.tags) > 0 OR rv.notes IS NOT NULL
        UNION ALL
        SELECT 'annotation', a.det_id, a.ann_id, NULL, NULL, t.system, i.imagename, i.year, i.region,
               i.lat, i.lon, i.cell_lat, i.cell_lon, i.bottom_depth_m, i.ts,
               a.stereo_side, a.x1, a.y1, a.x2, a.y2, NULL, NULL, a.source, t.label,
               array_to_string(a.tags, ';'), a.notes, a.annotator, a.created_at
        FROM annotations a JOIN images i USING (image_id) JOIN taxa t USING (taxon_id)
        WHERE (cardinality(a.tags) > 0 OR a.notes IS NOT NULL) AND a.qa_status = 'accepted'
        ORDER BY year, imagename, det_id, ann_id""", conn)
    df[["det_id", "ann_id", "run_id"]] = df[["det_id", "ann_id", "run_id"]].astype("Int64")
    if args.tag:
        df = df[df["tags"].str.split(";").apply(lambda t: args.tag in t)]
    df.to_csv(args.out, index=False)
    counts = df["tags"].str.split(";").explode().replace("", None).dropna().value_counts()
    print(f"{len(df)} boxes -> {args.out}")
    print(counts.to_string())


def cmd_export_detections(args):
    """One run's detections as CSV, with whether each box's image is marked
    complete (same eye and system); --complete exclude / only filters on it."""
    from . import db
    conn = db.connect(args.dsn)
    cond = {"exclude": "AND st.image_id IS NULL", "only": "AND st.image_id IS NOT NULL"}.get(args.complete, "")
    df = pd.read_sql(f"""
        SELECT d.det_id, d.run_id, m.system, i.imagename, i.year, i.region,
               COALESCE(r.stereo_side, 'left') AS stereo_side, d.x1, d.y1, d.x2, d.y2, d.det_conf,
               pt.label AS predicted, (st.image_id IS NOT NULL) AS image_complete,
               st.completed_by, st.completed_at
        FROM detections d JOIN runs r USING (run_id) LEFT JOIN models m USING (model_id)
        JOIN images i ON i.image_id = d.image_id
        LEFT JOIN taxa pt ON pt.taxon_id = d.top_taxon_id
        LEFT JOIN image_status st ON st.image_id = d.image_id AND st.system = m.system
             AND st.stereo_side = COALESCE(r.stereo_side, 'left') AND st.complete
        WHERE d.run_id = %(r)s AND d.det_conf >= %(c)s {cond}
        ORDER BY i.imagename, d.det_conf DESC""", conn, params={"r": args.run_id, "c": args.min_score})
    df.to_csv(args.out, index=False)
    print(f"{len(df)} detections on {df['imagename'].nunique()} images -> {args.out} "
          f"({int(df['image_complete'].sum())} on images marked complete)")


def cmd_coverage(args):
    from . import db
    conn = db.connect(args.dsn)
    df = pd.read_sql("SELECT * FROM coverage ORDER BY system, region, year, label", conn)
    if df.empty:
        print("no annotations loaded yet")
        return
    for system, d in df.groupby("system"):
        print(f"\n{system}: boxes by region-year (rows) and label (columns)")
        print(d.pivot_table(index=["region", "year"], columns="label", values="boxes",
                            aggfunc="sum", fill_value=0).to_string())


def cmd_build_frames(args):
    from . import frames as F
    parts = []
    if args.allimg_2026:
        parts.append(F.read_allimg_2026(args.allimg_2026, args.fixes_2026))
    if args.metadata1:
        m = F.read_metadata1(args.metadata1)
        if args.allimg_2026:   # 2026 comes from the full table, not the sample
            m = m[F.frame_key(m["imagename"]).str[7:11] != "2026"]
        parts.append(m)
    if not parts:
        sys.exit("give --metadata1 and/or --allimg-2026")
    df = F.combine(*parts)
    fr, tows, sec = F.build_sections(df, gap_s=args.gap_s, section_s=args.section_s)
    print(f"{len(fr)} frames, {len(tows)} tows, {len(sec)} sections")
    print(F.summary(sec, min_frames=args.min_frames).to_string(index=False))
    if args.dry_run:
        print("dry run: nothing written")
        return
    from . import db
    print(f"written: {db.write_frames(db.connect(args.dsn), fr, tows, sec)}")


def cmd_export_frames(args):
    """One recorded frame in N from each chosen section, in time order, as .png
    names. N is in recorded frames whatever the source's density, so the
    sample is equally dense across years."""
    from . import db
    from .frames import read_section_frames, sample_sections
    sections = pd.read_csv(args.sections)["section_id"].dropna().unique().tolist()
    df = read_section_frames(db.connect(args.dsn), sections)
    missing = sorted(set(sections) - set(df["section_id"]))
    if missing:
        print(f"warning: {len(missing)} sections not in the frame index, e.g. {missing[:3]}")
    df = sample_sections(df, args.one_in)
    Path(args.out).write_text("\n".join(df["frame_key"] + args.ext) + "\n")
    print(f"{len(df)} frames from {df['section_id'].nunique()} sections -> {args.out}")


def cmd_ingest_run(args):
    from . import db, ingest
    m = ingest.read_manifest(args.assets_dir)
    rows = ingest.build_run_rows(m, args.assets_dir, image_root=config.image_root())
    print(f"{rows['run']['image_count']} images, {rows['run']['detection_count']} detections "
          f"from {m.get('run_card')}")
    if rows["unmapped"]:
        print(f"labels not in the taxonomy (stored without a top label): {rows['unmapped']}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    print(f"written: {ingest.write_run(db.connect(args.dsn), rows, args.model, args.system)}")


def cmd_import_viewer_reviews(args):
    from . import db, viewer_import as V
    rows, problems = V.old_review_rows(V.copy_blocks(args.backup))
    print(f"{len(rows)} reviews read" + (f"; skipped: {dict(problems)}" if problems else ""))
    if args.dry_run:
        print("dry run: nothing written")
        return
    print(f"written: {V.write_reviews(db.connect(args.dsn), rows)}")


def cmd_run(args):
    from . import db, runplan
    try:
        spec = runplan.load_spec(args.spec)
    except runplan.SpecError as e:
        sys.exit(str(e))
    conn = db.connect(args.dsn)
    ctx = runplan.Context(dry_run=args.dry_run, yes=args.yes, wait=not args.no_wait)
    try:
        plan = runplan.run_plan(conn, spec, ctx, redo=args.redo, until=args.until)
    except runplan.PlanError as e:
        sys.exit(f"{spec.name}: {e}")
    if plan:
        print(f"{plan['name']}: {plan['status']}" + (f", run #{plan['run_id']}" if plan["run_id"] else ""))


def cmd_runs(args):
    from . import db, runplan
    conn = db.connect(args.dsn)
    if args.name:
        plan = runplan.get_plan(conn, args.name)
        if not plan:
            sys.exit(f"no run plan named {args.name}")
        if args.purpose:
            runplan.update_plan(conn, plan["plan_id"], purpose=" ".join(args.purpose.split()))
            plan = runplan.get_plan(conn, args.name)
        for k, v in plan.items():
            if v is not None:
                print(f"{k:16s} {v}")
        return
    rows = runplan.list_plans(conn)
    if not rows:
        print("no run plans yet: write runs/specs/<name>.yaml and run `curate run` on it")
        return
    for r in rows:
        state = r["status"] + (f" at {r['failed_step']}" if r["status"] == "failed" else "")
        run = f"run #{r['run_id']}, {r['reviewed']}/{r['detections']} reviewed" if r["run_id"] else "not loaded"
        print(f"{r['name']}  [{r['system']}, {state}, {run}]")
        print(f"    {r['model_name'] or '?'}; {r['data_summary'] or 'data not recorded'}")
        print(f"    {r['purpose'] or '(no purpose yet: curate runs ' + r['name'] + ' --purpose \'...\')'}")
        if r["status"] == "failed" and r["error"]:
            print(f"    error: {r['error'][:300]}")


def cmd_backfill(args):
    from . import backfill, db
    print(f"run image sizes filled: {backfill.run_image_sizes(db.connect(args.dsn))}")


def cmd_serve(args):
    import os
    import uvicorn
    if args.dsn:
        os.environ["CURATE_DSN"] = args.dsn
    print(f"labeler at http://{args.host}:{args.port}  (database {config.dsn()}, images {config.image_root()})")
    uvicorn.run("pemad_esb_curate.labeler.app:app", host=args.host, port=args.port, reload=False,
                timeout_graceful_shutdown=3)   # Ctrl-C: don't wait on open image requests


def cmd_snapshot(args):
    """pg_dump in custom format: compact, restorable with pg_restore into any Postgres."""
    import subprocess
    from datetime import datetime
    out = Path(args.out_dir) / f"curate_{datetime.now():%Y%m%d_%H%M%S}.dump"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pg_dump", "--format=custom", "--no-owner", "--no-privileges",
                    "--dbname", args.dsn or config.dsn(), "--file", str(out)], check=True)
    print(f"snapshot: {out} ({out.stat().st_size / 1e6:.1f} MB)")


def cmd_export_training(args):
    from . import db
    from .export import export_training
    counts = export_training(db.connect(args.dsn), args.system, args.out_dir,
                             base_dataset=args.base_dataset, habcam_base=args.habcam_base)
    print(f"export to {args.out_dir}: {counts}")
    if counts["unassigned_split"]:
        print(f"note: {counts['unassigned_split']} newly complete images have split 'unassigned'; "
              f"place them (transect-block rule) before training")


def build_parser():
    p = argparse.ArgumentParser(prog="curate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dsn", default=None, help="Postgres DSN (default: CURATE_DSN or %s)" % config.DEFAULT_DSN)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="create or upgrade the schema and seed the taxa").set_defaults(func=cmd_init_db)

    la = sub.add_parser("load-annotations", help="load an existing split + ground-truth pair")
    la.add_argument("--system", required=True, choices=["crab", "star"])
    la.add_argument("--dataset", required=True, help="dataset version name, e.g. crab2226")
    la.add_argument("--split", required=True, help="dataset_split CSV")
    la.add_argument("--gt", required=True, help="ground-truth CSV")
    la.add_argument("--image-dir", help="folder holding the annotated images (on the SSD)")
    la.add_argument("--sha1", action="store_true", help="hash every image file (slower)")
    la.add_argument("--dry-run", action="store_true", help="report what would be loaded, write nothing")
    la.add_argument("--allow-unmapped", action="store_true", help="load even if some labels are unknown")
    la.set_defaults(func=cmd_load_annotations)

    bf = sub.add_parser("build-frames", help="frame index, tows and one-hour sections")
    bf.add_argument("--metadata1", help="metadata1.csv (2022-2024 frames)")
    bf.add_argument("--allimg-2026", help="allimg_2026.RData (every 2026 frame); needs pyreadr")
    bf.add_argument("--fixes-2026", help="allimg_2026_position_fixes.csv")
    bf.add_argument("--gap-s", type=float, default=600, help="a gap longer than this starts a new tow")
    bf.add_argument("--section-s", type=float, default=3600, help="section length in seconds")
    bf.add_argument("--min-frames", type=int, default=2500,
                    help="recorded frames a section needs to be shown in the printed summary")
    bf.add_argument("--dry-run", action="store_true")
    bf.set_defaults(func=cmd_build_frames)

    ef = sub.add_parser("export-frames", help="image list for chosen sections, for pemad-infer")
    ef.add_argument("--sections", required=True, help="CSV with a section_id column")
    ef.add_argument("--one-in", type=int, default=5,
                    help="keep one recorded frame in N (a multiple of 5 works for every source)")
    ef.add_argument("--ext", default=".png", help="extension the bucket uses")
    ef.add_argument("--out", required=True)
    ef.set_defaults(func=cmd_export_frames)

    ir = sub.add_parser("ingest-run", help="load an export-viewer-assets folder")
    ir.add_argument("--assets-dir", required=True, help="folder with manifest.json, crops/, context/")
    ir.add_argument("--model", required=True, help="model name, e.g. 24star_yolo12m_gcp_20261001_184534")
    ir.add_argument("--system", required=True, choices=["crab", "star"])
    ir.add_argument("--dry-run", action="store_true")
    ir.set_defaults(func=cmd_ingest_run)

    iv = sub.add_parser("import-viewer-reviews", help="reviews from a viewer_dev pg_dump file")
    iv.add_argument("--backup", required=True, help="the .sql dump of the old viewer database")
    iv.add_argument("--dry-run", action="store_true")
    iv.set_defaults(func=cmd_import_viewer_reviews)

    rn = sub.add_parser("run", help="one inference run from a spec file, resumable")
    rn.add_argument("spec", help="the run spec, e.g. runs/specs/star-gb-2022.yaml")
    rn.add_argument("--yes", action="store_true", help="trigger without asking (the step that costs money)")
    rn.add_argument("--no-wait", action="store_true",
                    help="check the Cloud Batch job once and stop if it is still running")
    rn.add_argument("--redo", choices=["frames", "trigger", "wait", "export", "ingest"],
                    help="run this step again, then the ones after it")
    rn.add_argument("--until", choices=["frames", "trigger", "wait", "export", "ingest"],
                    help="stop after this step")
    rn.add_argument("--dry-run", action="store_true",
                    help="check the spec, count the frames and show the trigger command; write nothing")
    rn.set_defaults(func=cmd_run)

    rs = sub.add_parser("runs", help="run plans: purpose, status, review progress")
    rs.add_argument("name", nargs="?", help="show one plan in full")
    rs.add_argument("--purpose", help="with a name: record why that run exists (for runs loaded before plans)")
    rs.set_defaults(func=cmd_runs)

    sub.add_parser("backfill", help="fill run image sizes for runs ingested before 0004").set_defaults(
        func=cmd_backfill)

    sv = sub.add_parser("serve", help="run the review labeler")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8001)
    sv.set_defaults(func=cmd_serve)

    sn = sub.add_parser("snapshot", help="dump the database to a file")
    sn.add_argument("--out-dir", default="runs", help="folder for the dump (default: runs/, not committed)")
    sn.set_defaults(func=cmd_snapshot)

    et = sub.add_parser("export-training", help="training CSVs for ScalTrain from the database")
    et.add_argument("--system", required=True, choices=["crab", "star"])
    et.add_argument("--out-dir", required=True)
    et.add_argument("--base-dataset", help="dataset version whose splits are kept, e.g. crab2226 or star24")
    et.add_argument("--habcam-base", default="gs://nmfs-dev-uc1-landing-bucket/NEFSC/HabCam Survey/habcam/proc/Images",
                    help="landing-bucket root for images_to_fetch (empty string: bare image names)")
    et.set_defaults(func=cmd_export_training)

    xt = sub.add_parser("export-tags", help="tagged or noted boxes (predation, scallops, ...) as CSV")
    xt.add_argument("--out", default="runs/tagged_boxes.csv")
    xt.add_argument("--tag", help="only boxes with this tag, e.g. predation")
    xt.set_defaults(func=cmd_export_tags)

    xd = sub.add_parser("export-detections", help="one run's detections as CSV, filtered on image completeness")
    xd.add_argument("run_id", type=int)
    xd.add_argument("--complete", choices=["any", "exclude", "only"], default="any",
                    help="exclude: drop boxes on images marked complete; only: keep just those")
    xd.add_argument("--min-score", type=float, default=0.0)
    xd.add_argument("--out", default="runs/detections.csv")
    xd.set_defaults(func=cmd_export_detections)

    sub.add_parser("coverage", help="annotation counts by system, region, year and label").set_defaults(
        func=cmd_coverage)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

r"""`curate` command line.

    curate init-db                       create or upgrade the schema, seed the taxa
    curate load-annotations --system crab --dataset crab2226 \
        --split dataset_split_crab_multiclass.csv --gt groundtruth_crab.csv \
        --image-dir /Volumes/PortableSSD/saltnoaa/images/crabdata2226_annotated
    curate coverage                      box and image counts by system, region, year, label
    curate build-frames --metadata1 metadata1.csv \
        --allimg-2026 allimg_2026.RData --fixes-2026 allimg_2026_position_fixes.csv
                                         frame index, tows and one-hour sections
    curate export-frames --sections sel.csv --every 5 --out frames.txt
                                         image names for pemad-infer build-input --habcam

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
    """Every Nth frame of the chosen sections, in time order, as .png names."""
    from . import db
    sections = pd.read_csv(args.sections)["section_id"].dropna().unique().tolist()
    conn = db.connect(args.dsn)
    df = pd.read_sql("SELECT section_id, frame_key, ts FROM frames WHERE section_id = ANY(%(s)s) "
                     "ORDER BY section_id, ts", conn, params={"s": sections})
    missing = sorted(set(sections) - set(df["section_id"]))
    if missing:
        print(f"warning: {len(missing)} sections not in the frame index, e.g. {missing[:3]}")
    df = df[df.groupby("section_id").cumcount() % args.every == 0]
    Path(args.out).write_text("\n".join(df["frame_key"] + args.ext) + "\n")
    print(f"{len(df)} frames from {df['section_id'].nunique()} sections -> {args.out}")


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
    bf.add_argument("--min-frames", type=int, default=500, help="only for the printed summary")
    bf.add_argument("--dry-run", action="store_true")
    bf.set_defaults(func=cmd_build_frames)

    ef = sub.add_parser("export-frames", help="image list for chosen sections, for pemad-infer")
    ef.add_argument("--sections", required=True, help="CSV with a section_id column")
    ef.add_argument("--every", type=int, default=5, help="keep every Nth frame of each section")
    ef.add_argument("--ext", default=".png", help="extension the bucket uses")
    ef.add_argument("--out", required=True)
    ef.set_defaults(func=cmd_export_frames)

    sub.add_parser("coverage", help="annotation counts by system, region, year and label").set_defaults(
        func=cmd_coverage)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

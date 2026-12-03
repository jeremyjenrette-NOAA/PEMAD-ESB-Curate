"""`curate` command line.

    curate init-db                       create or upgrade the schema, seed the taxa
    curate load-annotations --system crab --dataset crab2226 \
        --split dataset_split_crab_multiclass.csv --gt groundtruth_crab.csv \
        --image-dir /Volumes/PortableSSD/saltnoaa/images/crabdata2226_annotated
    curate coverage                      box and image counts by system, region, year, label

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

    sub.add_parser("coverage", help="annotation counts by system, region, year and label").set_defaults(
        func=cmd_coverage)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

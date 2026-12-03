"""Database access: migrations, the taxa seed, and writing annotation sets.

Everything that writes is idempotent: running a loader twice changes nothing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from . import config, taxa
from .loaders import AnnotationSet

IMAGE_COLUMNS = ["imagename", "year", "cruise_id", "platform", "ts", "lat", "lon", "region",
                 "bottom_depth_m", "altitude_m", "fov_m2", "mm_per_px", "temperature_c",
                 "backscatter_ntu", "cell_lat", "cell_lon", "rel_path", "sha1"]


def connect(dsn: str = None):
    import psycopg2  # deferred so the pure modules import without it
    return psycopg2.connect(dsn or config.dsn())


def migrate(conn, migrations_dir: Path = None) -> list:
    """Apply every db/migrations/*.sql not yet recorded, in name order."""
    migrations_dir = migrations_dir or config.migrations_dir()
    applied = []
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                    "(version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())")
        cur.execute("SELECT version FROM schema_migrations")
        done = {r[0] for r in cur.fetchall()}
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.stem in done:
            continue
        with conn, conn.cursor() as cur:
            cur.execute(path.read_text())
            cur.execute("INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
                        (path.stem,))
        applied.append(path.stem)
    return applied


def seed_taxa(conn) -> Dict[str, int]:
    """Insert or update the tree and aliases; returns label -> taxon_id."""
    with conn, conn.cursor() as cur:
        for r in taxa.taxon_rows():
            cur.execute(
                """
                INSERT INTO taxa (system, rank, label, genus, species, common_name, parent_id, report_level)
                VALUES (%(system)s, %(rank)s, %(label)s, %(genus)s, %(species)s, %(common_name)s,
                        (SELECT taxon_id FROM taxa WHERE label = %(parent_label)s), %(report_level)s)
                ON CONFLICT (label) DO UPDATE SET common_name = EXCLUDED.common_name,
                                                  report_level = EXCLUDED.report_level
                """, r)
        ids = taxon_ids(cur)
        for alias, label in taxa.ALIASES.items():
            cur.execute("INSERT INTO taxon_aliases (alias, taxon_id) VALUES (%s, %s) "
                        "ON CONFLICT (alias) DO UPDATE SET taxon_id = EXCLUDED.taxon_id",
                        (alias.lower(), ids[label]))
    return ids


def taxon_ids(cur) -> Dict[str, int]:
    cur.execute("SELECT label, taxon_id FROM taxa")
    return dict(cur.fetchall())


def write_annotation_set(conn, s: AnnotationSet, source_file: str = None) -> Dict[str, int]:
    """Write images (merging metadata), completeness, annotations, and the
    dataset version with its splits, in one transaction."""
    from psycopg2.extras import execute_values

    counts = {}
    with conn, conn.cursor() as cur:
        ids = taxon_ids(cur)
        # Images: a later load fills gaps but never blanks a known value.
        cols = ", ".join(IMAGE_COLUMNS)
        updates = ", ".join(f"{c} = COALESCE(images.{c}, EXCLUDED.{c})" for c in IMAGE_COLUMNS[1:])
        execute_values(cur, f"INSERT INTO images ({cols}) VALUES %s "
                            f"ON CONFLICT (imagename) DO UPDATE SET {updates}",
                       [tuple(img.get(c) for c in IMAGE_COLUMNS) for img in s.images], page_size=1000)
        cur.execute("SELECT imagename, image_id FROM images WHERE imagename = ANY(%s)",
                    ([img["imagename"] for img in s.images],))
        image_id = dict(cur.fetchall())
        counts["images"] = len(image_id)

        execute_values(cur, "INSERT INTO image_status (image_id, system, complete, completed_by) VALUES %s "
                            "ON CONFLICT (image_id, system) DO NOTHING",
                       [(image_id[r["imagename"]], r["system"], r["complete"], r["completed_by"])
                        for r in s.status])

        cur.execute("SELECT count(*) FROM annotations")
        before = cur.fetchone()[0]
        execute_values(cur, "INSERT INTO annotations (image_id, taxon_id, x1, y1, x2, y2, source, "
                            "source_key, annotator) VALUES %s ON CONFLICT (source_key) DO NOTHING",
                       [(image_id[a["imagename"]], ids[a["label"]], a["x1"], a["y1"], a["x2"], a["y2"],
                         a["source"], a["source_key"], a["annotator"]) for a in s.annotations],
                       page_size=1000)
        cur.execute("SELECT count(*) FROM annotations")
        counts["new_annotations"] = cur.fetchone()[0] - before

        cur.execute("INSERT INTO dataset_versions (name, system, source_file) VALUES (%s, %s, %s) "
                    "ON CONFLICT (name) DO UPDATE SET source_file = EXCLUDED.source_file "
                    "RETURNING dataset_version_id", (s.dataset, s.system, source_file))
        dv = cur.fetchone()[0]
        execute_values(cur, "INSERT INTO splits (dataset_version_id, image_id, split, transect_block_id) "
                            "VALUES %s ON CONFLICT (dataset_version_id, image_id) DO NOTHING",
                       [(dv, image_id[r["imagename"]], r["split"], r["transect_block_id"]) for r in s.splits])
        counts["split_rows"] = len(s.splits)
    return counts

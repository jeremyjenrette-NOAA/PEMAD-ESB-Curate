"""One-off fixes for data loaded before a migration added a column."""
from __future__ import annotations

from pathlib import Path

from . import config
from .ingest import read_manifest


def run_image_sizes(conn) -> int:
    """Fill run_images.width/height from each run's manifest (added in 0004)."""
    n = 0
    with conn, conn.cursor() as cur:
        cur.execute("SELECT run_id, assets_dir FROM runs WHERE assets_dir IS NOT NULL")
        for run_id, assets in cur.fetchall():
            d = Path(assets)
            if not d.is_absolute():
                d = config.image_root() / d
            if not (d / "manifest.json").exists():
                print(f"run {run_id}: no manifest at {d}, skipped")
                continue
            for im in read_manifest(d)["images"]:
                cur.execute("""UPDATE run_images ri SET width = %s, height = %s FROM images i
                               WHERE ri.image_id = i.image_id AND ri.run_id = %s AND i.imagename = %s
                                 AND ri.width IS NULL""",
                            (im.get("width"), im.get("height"), run_id, Path(im["file_name"]).name))
                n += cur.rowcount
    return n

"""Frame index and one-hour tow sections.

A *frame* is one recorded image (by stem, without the extension, since the
same frame appears as .tif and .png). A *tow* is a run of frames from one
cruise with no gap longer than `gap_s`. A *section* is one hour of a tow,
counted from the tow's first frame; sections are the sampling unit for
choosing where to run inference.

Times come from the image name (YYYYMMDD.HHMMSSmmm), which is the frame's
clock. The `image_timestamp` column in metadata1.csv is 12 hours behind the
name (e.g. 20220516.020229 is stored as 2022-05-15 14:02:29), so it is not used.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import geo

FRAME_COLUMNS = ["frame_key", "imagename", "year", "cruise_id", "ts", "lat", "lon",
                 "bottom_depth_m", "altitude_m", "region", "depth_band", "cell_lat", "cell_lon",
                 "tow_id", "section_id", "source", "frame_stride"]

# How many recorded frames each row of a source stands for. metadata1.csv is
# the scallop model's input list, about one recorded frame in five;
# allimg_2026 lists every frame.
SOURCE_STRIDE = {"metadata1": 5, "allimg_2026": 1}


def step_for(one_in: int, stride: int) -> int:
    """Rows to step through to sample one recorded frame in `one_in`."""
    if one_in % stride:
        raise ValueError(f"one in {one_in} is not a whole number of steps for a source "
                         f"that holds one frame in {stride}")
    return one_in // stride


def read_section_frames(conn, sections) -> pd.DataFrame:
    """Every indexed frame of the given sections, in time order within each section."""
    return pd.read_sql("SELECT section_id, frame_key, ts, frame_stride FROM frames "
                       "WHERE section_id = ANY(%(s)s) ORDER BY section_id, ts", conn,
                       params={"s": list(sections)})


def sample_sections(df: pd.DataFrame, one_in: int) -> pd.DataFrame:
    """One recorded frame in `one_in` from each section, keeping time order.
    `df` is read_section_frames' output; N counts recorded frames whatever the
    source's density, so the sample is equally dense across years."""
    if df.empty:
        return df
    step = df["frame_stride"].map(lambda st: step_for(one_in, int(st)))
    return df[df.groupby("section_id").cumcount() % step == 0]


def frame_key(names: pd.Series) -> pd.Series:
    """'202203.20220515.040027999.2549.png' -> '202203.20220515.040027999.2549'."""
    return names.astype(str).str.replace(r"\.(png|tif|tiff|jpg|jpeg)$", "", regex=True, case=False)


def ts_from_names(keys: pd.Series) -> pd.Series:
    parts = keys.str.split(".", expand=True)
    t = parts[2].str.pad(9, side="right", fillchar="0")
    return pd.to_datetime(parts[1] + t.str[:6] + t.str[6:9], format="%Y%m%d%H%M%S%f",
                          errors="coerce", utc=True)


def read_metadata1(path) -> pd.DataFrame:
    """metadata1.csv: the frames the scallop model ran on in 2022-2024 and 2026."""
    use = ["imagename", "latitude", "longitude", "bottom_depth", "altitude", "year", "cruise_id"]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    df = df.rename(columns={"latitude": "lat", "longitude": "lon", "bottom_depth": "bottom_depth_m",
                            "altitude": "altitude_m"})
    df["cruise_id"] = df["cruise_id"].astype("Int64").astype("string")   # 202207.0 -> "202207"
    df["source"] = "metadata1"
    return df


def read_allimg_2026(path, fixes_path=None) -> pd.DataFrame:
    """allimg_2026.RData (every 2026 frame with a position), with the position
    fixes applied: flipped longitudes corrected, implausible fixes dropped."""
    import pyreadr  # optional dependency: pip install pyreadr
    df = pyreadr.read_r(str(path))["allimg"]
    df = df.rename(columns={"Latitude": "lat", "Longitude": "lon", "Bottom_Depth": "bottom_depth_m",
                            "Altitude": "altitude_m"})[["imagename", "lat", "lon", "bottom_depth_m",
                                                         "altitude_m"]]
    if fixes_path is not None:
        fx = pd.read_csv(fixes_path)
        key = frame_key(df["imagename"])
        flip = fx.loc[fx.action == "flip_longitude_sign"].set_index("image_id")
        m = key.isin(flip.index)
        df.loc[m, "lat"] = key[m].map(flip["latitude"]).values
        df.loc[m, "lon"] = key[m].map(flip["longitude"]).values
        df = df[~key.isin(fx.loc[fx.action == "exclude", "image_id"])]
    # 0 m is the logger's missing value, not a real bottom depth
    df.loc[df["bottom_depth_m"] <= 0, "bottom_depth_m"] = np.nan
    df["year"] = 2026
    df["cruise_id"] = None
    df["source"] = "allimg_2026"
    return df


def combine(*frames: pd.DataFrame) -> pd.DataFrame:
    """Stack sources; where a frame is in more than one, keep the first source given."""
    df = pd.concat(frames, ignore_index=True)
    df["frame_key"] = frame_key(df["imagename"])
    df = df.drop_duplicates("frame_key", keep="first")
    df["frame_stride"] = df["source"].map(SOURCE_STRIDE).fillna(1).astype(int)
    df["ts"] = ts_from_names(df["frame_key"])
    df["cruise_prefix"] = df["frame_key"].str.split(".").str[0]
    df["year"] = df["ts"].dt.year.astype("Int64")
    ok = df["ts"].notna() & df["lat"].between(30, 50) & df["lon"].between(-80, -60)
    return df[ok].reset_index(drop=True)


def regions(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Vectorized geo.region_of."""
    return np.where((lon > geo.GB_LON_MIN) & (lat > geo.GB_LAT_MIN), "GB",
                    np.where(lat > geo.SNE_LAT_MIN, "SNE", "MAB"))


def build_sections(df: pd.DataFrame, gap_s: float = 600, section_s: float = 3600):
    """Assign tows and one-hour sections. Returns (frames, tows, sections)."""
    df = df.sort_values(["cruise_prefix", "ts"]).reset_index(drop=True)
    new_tow = (df["cruise_prefix"] != df["cruise_prefix"].shift()) | \
              (df["ts"].diff().dt.total_seconds() > gap_s)
    tow_num = new_tow.cumsum()
    df["tow_id"] = df["year"].astype(str) + "_" + df["cruise_prefix"] + "_t" + \
        (tow_num - tow_num.groupby(df["cruise_prefix"]).transform("min") + 1).astype(str).str.zfill(3)
    tow_start = df.groupby("tow_id")["ts"].transform("min")
    sec_num = ((df["ts"] - tow_start).dt.total_seconds() // section_s).astype(int)
    df["section_id"] = df["tow_id"] + "_s" + sec_num.astype(str).str.zfill(2)

    df["region"] = regions(df["lat"].to_numpy(), df["lon"].to_numpy())
    cells = np.floor(df[["lat", "lon"]].to_numpy())
    df["cell_lat"], df["cell_lon"] = cells[:, 0].astype(int), cells[:, 1].astype(int)

    tows = df.groupby("tow_id").agg(cruise_id=("cruise_id", "first"), year=("year", "first"),
                                    start_ts=("ts", "min"), end_ts=("ts", "max"),
                                    n_frames=("frame_key", "size")).reset_index()

    g = df.groupby("section_id")
    sections = g.agg(tow_id=("tow_id", "first"), year=("year", "first"),
                     start_ts=("ts", "min"), end_ts=("ts", "max"), n_frames=("frame_key", "size"),
                     lat=("lat", "mean"), lon=("lon", "mean"),
                     depth_median_m=("bottom_depth_m", "median"),
                     source=("source", "first"),
                     frame_stride=("frame_stride", "first")).reset_index()
    # majority region of each section's frames
    counts = df.groupby(["section_id", "region"]).size().reset_index(name="n")
    major = counts.sort_values("n").drop_duplicates("section_id", keep="last").set_index("section_id")["region"]
    sections["region"] = sections["section_id"].map(major)
    sections["cell_lat"] = np.floor(sections["lat"]).astype(int)
    sections["cell_lon"] = np.floor(sections["lon"]).astype(int)
    sections["depth_band"] = [geo.depth_band(r, d) for r, d in
                              zip(sections["region"], sections["depth_median_m"])]
    band = sections.set_index("section_id")["depth_band"]
    df["depth_band"] = df["section_id"].map(band)
    return df, tows, sections


def summary(sections: pd.DataFrame, min_frames: int = 0) -> pd.DataFrame:
    """Counts by year and region; `recorded` scales rows up by the source's stride."""
    s = sections.assign(recorded=sections["n_frames"] * sections["frame_stride"])
    s = s[s["recorded"] >= min_frames]
    return s.groupby(["year", "region", "source"]).agg(
        tows=("tow_id", "nunique"), sections=("section_id", "size"), rows=("n_frames", "sum"),
        recorded_frames=("recorded", "sum"), median_recorded=("recorded", "median")).reset_index()

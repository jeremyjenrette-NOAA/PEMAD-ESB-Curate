import pandas as pd

from pemad_esb_curate import geo, loaders, taxa


def test_labels_normalize():
    assert taxa.normalize_label("jonah_crab") == "Cancer_borealis"
    assert taxa.normalize_label("rock_crab") == "Cancer_irroratus"
    assert taxa.normalize_label("cancer_sp") == "Cancer"
    assert taxa.normalize_label("Astropecten_americanus") == "Astropecten_americanus"
    assert taxa.normalize_label("astropecten americanus") == "Astropecten_americanus"
    assert taxa.normalize_label("Henricia") == "Henricia"
    assert taxa.normalize_label("Sclerasterias") == "Sclerasterias"
    assert taxa.normalize_label("unknown thing") is None


def test_tree_shape():
    rows = taxa.taxon_rows()
    genera = {r["label"] for r in rows if r["rank"] == "genus"}
    assert genera == {"Cancer", "Asterias", "Astropecten", "Leptasterias", "Henricia", "Sclerasterias"}
    assert all(r["parent_label"] in genera for r in rows if r["rank"] == "species")
    assert taxa.labels()["Sclerasterias"]["report_level"] == "genus"


def test_geo():
    assert geo.region_of(41.5, -67.5) == "GB"
    assert geo.region_of(38.5, -74.0) == "MAB"
    assert geo.region_of(41.0, -71.5) == "SNE"
    assert geo.cell_of(41.5, -67.5) == (41, -68)
    assert geo.depth_band("GB", 95) == ">90"
    assert geo.depth_band("MAB", 95) == ">70"
    assert geo.depth_band("MAB", 50) == "<=50"


def test_parse_imagename():
    p = loaders.parse_imagename("202203.20220515.040027999.2549.png")
    assert p["year"] == 2022 and p["cruise_prefix"] == "202203"
    assert p["ts"].isoformat() == "2022-05-15T04:00:27.999000+00:00"


def test_build_annotation_set():
    split = pd.DataFrame({
        "imagename": ["a.png", "b.png"], "year": [2022, 2022], "is_empty": [False, True],
        "dataset": ["train", "test_GAM_test"], "latitude": [41.5, 38.5], "longitude": [-67.5, -74.0],
        "transect_block_id": ["blk0", "blk0"], "bottom_depth": [80.0, 40.0],
    })
    gt = pd.DataFrame({
        "Imagename": ["a.png", "a.png", "c.png", "a.png", "a.png"],
        "TLx": [1, 5, 1, 1, 9], "TLy": [1, 5, 1, 1, 9], "BRx": [3, 9, 4, 3, 9], "BRy": [3, 9, 4, 3, 12],
        "ClassName": ["jonah_crab", "cancer_sp", "rock_crab", "Asterias_forbesi", "rock_crab"],
    })
    gt = gt.rename(columns={c: loaders.GT_COLUMNS[c.lower()] for c in gt.columns})
    gt["_row"] = range(len(gt))
    s = loaders.build_annotation_set("crab", "crabtest", split, gt, gt_file="gt.csv", on_disk=["a.png"])
    labels = sorted(a["label"] for a in s.annotations)
    assert labels == ["Cancer", "Cancer_borealis", "Cancer_irroratus"]   # star box and zero-width box skipped
    assert s.problems["label of the other system: Asterias_forbesi"] == 1
    assert s.problems["zero or negative size box"] == 1
    assert s.gt_images_without_split == ["c.png"]
    assert {i["imagename"] for i in s.images} == {"a.png", "b.png", "c.png"}
    assert all(st["complete"] for st in s.status) and len(s.status) == 3   # empties count as complete
    a = next(i for i in s.images if i["imagename"] == "a.png")
    assert a["region"] == "GB" and a["rel_path"] is None   # no image_dir given
    assert len({x["source_key"] for x in s.annotations}) == len(s.annotations)


def test_sections():
    from pemad_esb_curate import frames as F
    names = ["202203.20220515.040000000.1.png", "202203.20220515.040500000.2.png",
             "202203.20220515.043000000.3.png",            # 25 min gap (> 10): new tow
             "202203.20220515.043800000.4.png",            # 8 min into tow 2: same section
             "202203.20220515.044400000.5.png"]            # 14 min into tow 2: next 10-min section
    df = pd.DataFrame({"imagename": names, "lat": [41.5] * 5, "lon": [-67.5] * 5,
                       "bottom_depth_m": [80.0] * 5, "altitude_m": [1.5] * 5,
                       "cruise_id": ["202207"] * 5, "source": ["test"] * 5})
    fr, tows, sec = F.build_sections(F.combine(df), gap_s=600, section_s=600)
    assert list(fr["section_id"]) == ["2022_202203_t001_s00", "2022_202203_t001_s00",
                                      "2022_202203_t002_s00", "2022_202203_t002_s00",
                                      "2022_202203_t002_s01"]
    assert len(tows) == 2 and set(sec["depth_band"]) == {"70-90"} and set(sec["region"]) == {"GB"}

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


def test_step_for():
    from pemad_esb_curate.frames import step_for
    assert step_for(50, 5) == 10 and step_for(50, 1) == 50 and step_for(5, 5) == 1
    try:
        step_for(7, 5)
    except ValueError:
        pass
    else:
        raise AssertionError("one in 7 cannot be drawn from a one-in-five source")


def test_detection_label():
    from pemad_esb_curate.ingest import detection_label
    assert detection_label("Asterias", "vulgaris") == "Asterias_vulgaris"
    assert detection_label("Cancer", "cancer_sp") == "Cancer"
    assert detection_label("Cancer", "irroratus") == "Cancer_irroratus"
    assert detection_label("Henricia", "henricia_sp") == "Henricia"
    assert detection_label("Asterias", "tenera") == "Asterias"     # heads disagree: keep the genus
    assert detection_label(None, None) is None


def test_build_run_rows(tmp_path=None):
    import json, tempfile, pathlib
    from pemad_esb_curate import ingest
    d = pathlib.Path(tempfile.mkdtemp())
    m = {"run_card": "gs://x/run.json", "model_type": "star-cascade", "stereo_side": "left",
         "images": [{"id": 1, "file_name": "202303.20230615.173047796.3825.png", "stereo_crop_x_offset": 0,
                     "context_thumb": "context/1.jpg"}],
         "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 20, 30, 40], "score": 0.5,
                          "genus": "Asterias", "genus_confidence": 0.9, "species": "vulgaris",
                          "species_confidence": 0.8, "crop_thumb": "crops/1.jpg"}]}
    (d / "manifest.json").write_text(json.dumps(m))
    r = ingest.build_run_rows(ingest.read_manifest(d), d)
    det = r["detections"][0]
    assert (det["x1"], det["y1"], det["x2"], det["y2"]) == (10, 20, 40, 60)
    assert det["probs"] == [("Asterias", 0.9), ("Asterias_vulgaris", 0.8)]
    assert r["run"]["image_count"] == 1 and r["images"][0]["year"] == 2023


def test_tree_probs():
    from pemad_esb_curate.ingest import tree_probs
    star = tree_probs({"Asterias": 0.7, "Astropecten": 0.2, "Henricia": 0.1},
                      {"forbesi": 0.2, "vulgaris": 0.6, "americanus": 0.1, "henricia_sp": 0.1})
    d = dict(star)
    assert d["Asterias"] == 0.7 and "Henricia_sp" not in d and "Henricia" in d
    assert abs(d["Asterias_forbesi"] - 0.25) < 1e-9 and abs(d["Asterias_vulgaris"] - 0.75) < 1e-9
    assert d["Astropecten_americanus"] == 1.0
    crab = dict(tree_probs({"Cancer": 1.0}, {"jonah_crab": 0.1, "rock_crab": 0.3, "cancer_sp": 0.6}))
    assert abs(crab["Cancer_borealis"] - 0.25) < 1e-9 and abs(crab["Cancer_irroratus"] - 0.75) < 1e-9
    assert set(crab) == {"Cancer", "Cancer_borealis", "Cancer_irroratus"}


def test_habcam_uri_and_class_names():
    from pemad_esb_curate.export import _habcam_uri, CLASS_NAME
    from pemad_esb_curate import taxa
    base = "gs://b/Images"
    assert _habcam_uri("202203.20220515.060000190.43115.png", base) == \
        "gs://b/Images/2022/202205/20220515/20220515_06/20220515_0600/202203.20220515.060000190.43115.png"
    assert _habcam_uri("202303.20230615.173047796.3825.png", base).endswith("20230615_17/20230615_1730/202303.20230615.173047796.3825.png")
    assert set(CLASS_NAME) <= set(taxa.labels())          # every mapped label exists
    assert CLASS_NAME["Cancer"] == "cancer_sp" and CLASS_NAME["Henricia"] == "henricia"


def test_training_side_rule():
    from pemad_esb_curate.loaders import training_side
    assert training_side(2024) == "right"
    assert training_side("2024") == "right"
    assert training_side(2022) == "left"
    assert training_side(None) == "left"


def test_annotation_set_carries_eye():
    split = pd.DataFrame({"imagename": ["a24.png", "b22.png"], "year": [2024, 2022], "is_empty": [False, False],
                          "dataset": ["train", "val"], "latitude": [41.5, 38.5], "longitude": [-67.5, -74.0],
                          "transect_block_id": ["blk0", "blk1"], "bottom_depth": [80.0, 40.0]})
    gt = pd.DataFrame({"Imagename": ["a24.png", "b22.png"], "TLx": [1, 1], "TLy": [1, 1], "BRx": [5, 5],
                       "BRy": [5, 5], "ClassName": ["Asterias_forbesi", "Asterias_forbesi"]})
    gt = gt.rename(columns={c: loaders.GT_COLUMNS[c.lower()] for c in gt.columns})
    gt["_row"] = range(len(gt))
    s = loaders.build_annotation_set("star", "t", split, gt, gt_file="gt.csv")
    assert {a["imagename"]: a["stereo_side"] for a in s.annotations} == {"a24.png": "right", "b22.png": "left"}
    assert {r["imagename"]: r["stereo_side"] for r in s.status} == {"a24.png": "right", "b22.png": "left"}
    forced = loaders.build_annotation_set("star", "t", split, gt, gt_file="gt.csv", stereo_side="left")
    assert {a["stereo_side"] for a in forced.annotations} == {"left"}

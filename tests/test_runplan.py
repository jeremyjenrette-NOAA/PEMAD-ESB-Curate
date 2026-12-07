import pytest

from pemad_esb_curate import runplan


def _model_dir(tmp_path, name="24star_yolo12m_gcp_20261205_001652_cls"):
    w = tmp_path / "models" / name / "weights"
    w.mkdir(parents=True)
    for f in ("best.pt", "star_tax.pt", "star_taxonomy.json"):
        (w / f).write_text("x")
    (tmp_path / "template.yaml").write_text("weights: x\n")
    return w.parent


def _spec_text(**over):
    base = {
        "name": "star-gb-2022-audit",
        "system": "star",
        "purpose": "Audit the new star classifier\n  on 2022 GB sections.",
        "model": "\n  type: star-cascade\n  dir: models/24star_yolo12m_gcp_20261205_001652_cls\n  config: template.yaml",
        "data": "\n  sections: [202207_t003_s07, 202207_t003_s08]\n  one_in: 5",
        "gcs_prefix": "jeremy",
    }
    base.update(over)
    return "\n".join(f"{k}: {v}" for k, v in base.items() if v is not None) + "\n"


def test_spec_from_a_model_folder(tmp_path):
    d = _model_dir(tmp_path)
    s = runplan.parse_spec(_spec_text(), tmp_path)
    assert s.model_name == d.name
    assert s.weights == str(d / "weights" / "best.pt")
    assert s.extra_weights == {"classifier_weights": str(d / "weights" / "star_tax.pt"),
                               "taxonomy_json": str(d / "weights" / "star_taxonomy.json")}
    assert s.purpose == "Audit the new star classifier on 2022 GB sections."
    assert s.stereo_side == "left" and s.combined_image_contract
    assert s.output_folder == "jeremy/output"
    assert s.sections == ["202207_t003_s07", "202207_t003_s08"]
    assert s.data_summary == "2 sections, one recorded frame in 5"


def test_spec_lists_every_problem(tmp_path):
    _model_dir(tmp_path)
    bad = _spec_text(name="Bad Name", system="fish", purpose=None, gcs_prefix=None,
                     data="\n  sections: [a]\n  images: [b]", extra="1")
    with pytest.raises(runplan.SpecError) as e:
        runplan.parse_spec(bad, tmp_path)
    msg = str(e.value)
    for part in ("name:", "system:", "purpose:", "gcs_prefix:", "exactly one of", "unknown keys: extra"):
        assert part in msg


def test_spec_reads_sections_csv_and_image_list(tmp_path):
    _model_dir(tmp_path)
    (tmp_path / "sel.csv").write_text("section_id,why\ns1,a\ns2,b\ns1,c\n")
    s = runplan.parse_spec(_spec_text(data="\n  sections: sel.csv\n  one_in: 10"), tmp_path)
    assert s.sections == ["s1", "s2"] and s.one_in == 10
    (tmp_path / "names.txt").write_text("# picked by hand\n202203.20220515.040027999.2549\n")
    s = runplan.parse_spec(_spec_text(data="\n  images: names.txt"), tmp_path)
    assert s.images == ["202203.20220515.040027999.2549"]
    assert runplan.image_names(s.images) == ["202203.20220515.040027999.2549.png"]


def test_missing_files_are_reported(tmp_path):
    _model_dir(tmp_path)
    text = _spec_text(model="\n  type: star-cascade\n  name: m\n  weights: nope.pt\n  config: template.yaml")
    with pytest.raises(runplan.SpecError, match="model.weights: file not found"):
        runplan.parse_spec(text, tmp_path)


def test_trigger_argv(tmp_path):
    _model_dir(tmp_path)
    s = runplan.parse_spec(_spec_text(), tmp_path)
    argv = runplan.trigger_argv(s, "/x/frames.txt")
    assert argv[:5] == ["trigger", "--model", "star-cascade", "--habcam", "/x/frames.txt"]
    assert argv[argv.index("--run-name") + 1] == "star-gb-2022-audit"
    assert argv[argv.index("--stereo-side") + 1] == "left"
    assert "--combined-image-contract" in argv
    assert sum(a == "--extra-weights" for a in argv) == 2
    # the real parser accepts it, when PEMAD-ESB-Inference is installed
    cli = pytest.importorskip("pemad_esb_inference.cli")
    args = cli.build_parser().parse_args(argv)
    assert args.habcam == ["/x/frames.txt"] and args.combined_image_contract


def test_purpose_is_not_part_of_the_fingerprint(tmp_path):
    _model_dir(tmp_path)
    a = runplan.parse_spec(_spec_text(), tmp_path)
    b = runplan.parse_spec(_spec_text(purpose="Reworded."), tmp_path)
    c = runplan.parse_spec(_spec_text(data="\n  sections: [202207_t003_s07]\n  one_in: 5"), tmp_path)
    assert a.fingerprint == b.fingerprint != c.fingerprint


def test_steps_to_run():
    assert runplan.steps_to_run("planned", None) == list(runplan.STEPS)
    assert runplan.steps_to_run("triggered", None) == ["wait", "export", "ingest"]
    assert runplan.steps_to_run("ingested", None) == []
    assert runplan.steps_to_run("failed", "export") == ["export", "ingest"]
    assert runplan.steps_to_run("ingested", None, redo="export") == ["export", "ingest"]
    assert runplan.steps_to_run("planned", None, until="frames") == ["frames"]
    with pytest.raises(runplan.PlanError):
        runplan.steps_to_run("planned", None, redo="bogus")

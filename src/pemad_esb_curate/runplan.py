"""`curate run`: one spec file, one command, from frame list to labeler queue.

A spec (runs/specs/<name>.yaml, kept local) says what a run is and why:

    name: star-gb-2022-audit
    system: star
    purpose: Audit the new star classifier on 2022 Georges Bank sections.
    model:
      type: star-cascade                      # key in model_runtime_definitions.json
      dir: ~/saltnoaa/PEMAD-ESB-Inference/models/24star_yolo12m_gcp_20261205_001652_cls
      config: ~/saltnoaa/PEMAD-ESB-Inference/configs/two_stage/template.yaml
    stereo_side: left
    data:
      sections: gb_2022_sections.csv          # CSV with a section_id column, or a list of ids
      one_in: 5
    gcs_prefix: jeremy

`curate run <spec>` then carries it through five steps, recording what each one
made in `run_plans`, so running the same command again continues where it
stopped (a closed laptop, a long Cloud Batch job, a failed export):

    frames   one recorded frame in N from the chosen sections -> frames.txt
    trigger  stage weights and config, build the input, write the run card, trigger the DAG
    wait     find this run's Cloud Batch job and wait for it to finish
    export   crops, context thumbnails and manifest.json into CURATE_IMAGE_ROOT
    ingest   load the run into the database for the labeler

Only `trigger` costs money; it asks first unless --yes is given. The spec's
purpose is written into the run card, the exported manifest and `run_plans`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import config

STEPS = ("frames", "trigger", "wait", "export", "ingest")
STATUS_AFTER = {"frames": "frames_ready", "trigger": "triggered", "wait": "finished",
                "export": "exported", "ingest": "ingested"}
STATUS_ORDER = ("planned", "frames_ready", "triggered", "finished", "exported", "ingested")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,79}$")
EXPORT_DEFAULTS = {"context_for": "detections", "max_context_dim": 900, "max_crop_dim": 320,
                   "crop_padding_pct": 15.0}


class SpecError(ValueError):
    """The spec file is incomplete or inconsistent; the message lists every problem."""


class PlanError(RuntimeError):
    """A step could not go ahead; the plan row says which and why."""


@dataclass
class Spec:
    name: str
    system: str
    purpose: str
    model_type: str
    model_name: str
    weights: str
    extra_weights: Dict[str, str]
    config_path: str
    stereo_side: str
    combined_image_contract: bool
    gcs_prefix: str
    output_folder: str
    sections: Optional[List[str]] = None
    one_in: int = 5
    images: Optional[List[str]] = None
    export: Dict = field(default_factory=lambda: dict(EXPORT_DEFAULTS))
    path: Optional[str] = None
    text: str = ""

    @property
    def data_summary(self) -> str:
        if self.sections is not None:
            return f"{len(self.sections)} sections, one recorded frame in {self.one_in}"
        return f"{len(self.images or [])} listed images"

    @property
    def fingerprint(self) -> str:
        """sha1 of what defines the run. The purpose and export settings are left
        out, so rewording the purpose never counts as a different run."""
        keep = {k: v for k, v in asdict(self).items() if k not in ("purpose", "export", "path", "text")}
        return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()

    def plan_info(self) -> Dict:
        """What the run card and the exported manifest record about the plan."""
        return {"name": self.name, "system": self.system, "purpose": self.purpose,
                "model_name": self.model_name, "data": self.data_summary}


# --- the spec file -------------------------------------------------------------

def _path(value, base: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p)


def _read_list(value, base: Path, column: Optional[str], problems: List[str], what: str) -> List[str]:
    """A list in the spec, or a file of them: a CSV (by `column`) or one per line."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    p = _path(value, base)
    if not p.exists():
        problems.append(f"data.{what}: file not found: {p}")
        return []
    if column and p.suffix.lower() == ".csv":
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and column not in rows[0]:
            problems.append(f"data.{what}: {p.name} has no {column} column")
            return []
        out = [r[column].strip() for r in rows if (r.get(column) or "").strip()]
    else:
        out = [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return list(dict.fromkeys(out))   # unique, first-seen order


def _model_dir_files(d: Path, problems: List[str]) -> Dict[str, Optional[Path]]:
    """A training output folder: weights/best.pt, one *_tax.pt classifier and
    one *_taxonomy.json, as PEMAD-ESB-Inference/models/<name>/ holds them."""
    w = d / "weights"
    found = {"weights": w / "best.pt" if (w / "best.pt").exists() else None,
             "classifier_weights": None, "taxonomy_json": None}
    if found["weights"] is None:
        problems.append(f"model.dir: no weights/best.pt in {d}")
    for key, pattern in (("classifier_weights", "*_tax.pt"), ("taxonomy_json", "*_taxonomy.json")):
        hits = sorted(w.glob(pattern)) if w.is_dir() else []
        if len(hits) == 1:
            found[key] = hits[0]
        elif len(hits) > 1:
            problems.append(f"model.dir: more than one {pattern} in {w}; name them under model.extra_weights")
    return found


def parse_spec(text: str, base_dir: Path, path: Optional[str] = None) -> Spec:
    import yaml
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"not valid YAML: {e}")
    if not isinstance(raw, dict):
        raise SpecError("a spec is a YAML mapping (name:, system:, purpose:, model:, data:)")
    problems: List[str] = []
    base_dir = Path(base_dir)

    name = str(raw.get("name") or "").strip()
    if not NAME_RE.match(name):
        problems.append("name: 3-80 characters of lower-case letters, digits, '-', '_' or '.', "
                        "starting with a letter or digit")
    system = raw.get("system")
    if system not in ("crab", "star"):
        problems.append("system: crab or star")
    purpose = " ".join(str(raw.get("purpose") or "").split())
    if not purpose:
        problems.append("purpose: say why this run exists (it is shown in the labeler and the run card)")

    model = raw.get("model") or {}
    if not isinstance(model, dict):
        problems.append("model: a mapping with type, dir (or weights), config")
        model = {}
    model_type = str(model.get("type") or "").strip()
    if not model_type:
        problems.append("model.type: the model key in model_runtime_definitions.json, e.g. star-cascade")
    weights, extra = None, {}
    if model.get("dir"):
        d = _path(model["dir"], base_dir)
        if not d.is_dir():
            problems.append(f"model.dir: not a folder: {d}")
        else:
            found = _model_dir_files(d, problems)
            weights = found.pop("weights")
            extra = {k: v for k, v in found.items() if v is not None}
        model_name = str(model.get("name") or d.name)
    else:
        model_name = str(model.get("name") or "").strip()
        if not model_name:
            problems.append("model.name: the weights' name, e.g. 24star_yolo12m_gcp_20261205_001652_cls "
                            "(or give model.dir and it is taken from the folder)")
    if model.get("weights"):
        weights = _path(model["weights"], base_dir)
    for k, v in (model.get("extra_weights") or {}).items():
        extra[str(k)] = _path(v, base_dir)
    if weights is None:
        problems.append("model: give dir (a training output folder) or weights (a best.pt)")
    for label, p in [("weights", weights)] + [(f"extra_weights.{k}", v) for k, v in extra.items()]:
        if p is not None and not Path(p).exists():
            problems.append(f"model.{label}: file not found: {p}")
    config_path = model.get("config")
    if not config_path:
        problems.append("model.config: the pipeline YAML template, e.g. configs/two_stage/template.yaml")
    else:
        config_path = _path(config_path, base_dir)
        if not config_path.exists():
            problems.append(f"model.config: file not found: {config_path}")
    combined = bool(model.get("combined_image_contract", True))

    stereo_side = str(raw.get("stereo_side") or ("left" if combined else "full"))
    if stereo_side not in ("left", "right", "full"):
        problems.append("stereo_side: left, right or full")
    elif stereo_side != "full" and not combined:
        problems.append("stereo_side: left or right needs model.combined_image_contract: true")

    gcs_prefix = str(raw.get("gcs_prefix") or config.gcs_prefix() or "").strip().strip("/")
    if not gcs_prefix:
        problems.append("gcs_prefix: your folder in the output bucket, e.g. jeremy "
                        "(or set PEMAD_GCS_PREFIX)")
    output_folder = str(raw.get("output_folder") or f"{gcs_prefix}/output").strip("/")

    data = raw.get("data") or {}
    sections = images = None
    one_in = data.get("one_in", 5)
    if not isinstance(one_in, int) or isinstance(one_in, bool) or one_in < 1:
        problems.append("data.one_in: a whole number, 1 or more (a multiple of 5 works for every year)")
        one_in = 5
    if ("sections" in data) == ("images" in data):
        problems.append("data: give exactly one of sections (ids, or a CSV with section_id) "
                        "or images (HabCam image names, or a file of them)")
    elif "sections" in data:
        sections = _read_list(data["sections"], base_dir, "section_id", problems, "sections")
        if not sections and not any(p.startswith("data.sections") for p in problems):
            problems.append("data.sections: no section ids")
    else:
        images = _read_list(data["images"], base_dir, "imagename", problems, "images")
        if not images and not any(p.startswith("data.images") for p in problems):
            problems.append("data.images: no image names")

    export = dict(EXPORT_DEFAULTS)
    export.update(raw.get("export") or {})
    if export["context_for"] not in ("all", "detections"):
        problems.append("export.context_for: all or detections")
    unknown = set(raw) - {"name", "system", "purpose", "model", "stereo_side", "data", "gcs_prefix",
                          "output_folder", "export"}
    if unknown:
        problems.append(f"unknown keys: {', '.join(sorted(unknown))}")

    if problems:
        where = f"{path}: " if path else ""
        raise SpecError(where + "the spec needs fixing:\n  - " + "\n  - ".join(problems))
    return Spec(name=name, system=system, purpose=purpose, model_type=model_type, model_name=model_name,
                weights=str(weights), extra_weights={k: str(v) for k, v in sorted(extra.items())},
                config_path=str(config_path), stereo_side=stereo_side, combined_image_contract=combined,
                gcs_prefix=gcs_prefix, output_folder=output_folder, sections=sections, one_in=one_in,
                images=images, export=export, path=path, text=text)


def load_spec(path) -> Spec:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise SpecError(f"no spec at {p}")
    return parse_spec(p.read_text(), p.parent, str(p))


# --- pure helpers ----------------------------------------------------------------

def trigger_argv(spec: Spec, frames_path) -> List[str]:
    """The `pemad-infer trigger` arguments this spec stands for."""
    argv = ["trigger", "--model", spec.model_type, "--habcam", str(frames_path),
            "--yaml-config", spec.config_path, "--weights-file", spec.weights,
            "--run-name", spec.name, "--gcs-prefix", spec.gcs_prefix,
            "--output-folder", spec.output_folder, "--stereo-side", spec.stereo_side]
    for k, v in spec.extra_weights.items():
        argv += ["--extra-weights", f"{k}={v}"]
    if spec.combined_image_contract:
        argv.append("--combined-image-contract")
    return argv


def image_names(names: List[str], ext: str = ".png") -> List[str]:
    """Image names with an extension, as the bucket stores them."""
    return [n if re.search(r"\.(png|tif|tiff|jpg|jpeg)$", n, re.I) else n + ext for n in names]


def steps_to_run(status: str, failed_step: Optional[str], redo: Optional[str] = None,
                 until: Optional[str] = None) -> List[str]:
    """Which steps come next for a plan in `status`."""
    if redo:
        if redo not in STEPS:
            raise PlanError(f"--redo takes one of {', '.join(STEPS)}")
        start = STEPS.index(redo)
    elif status == "failed":
        start = STEPS.index(failed_step) if failed_step in STEPS else 0
    else:
        start = STATUS_ORDER.index(status)   # status after step i is STATUS_ORDER[i + 1]
    end = STEPS.index(until) + 1 if until else len(STEPS)
    return list(STEPS[start:end])


def assets_dir_for(spec: Spec) -> Path:
    return config.image_root() / f"viewer_assets_{spec.name}"


def work_dir_for(spec: Spec) -> Path:
    return config.runs_dir() / "plans" / spec.name


# --- the plan row ----------------------------------------------------------------

PLAN_COLUMNS = ("plan_id", "name", "system", "purpose", "model_type", "model_name", "data_summary",
                "spec_path", "spec_sha1", "status", "failed_step", "error", "frames_path", "frame_count",
                "input_file_uri", "input_count", "missing_count", "run_card_uri", "output_file_uri",
                "triggered_at", "batch_job", "batch_state", "assets_dir", "run_id", "created_at",
                "updated_at")


def get_plan(conn, name: str) -> Optional[Dict]:
    with conn.cursor() as cur:
        cur.execute(f"SELECT {', '.join(PLAN_COLUMNS)} FROM run_plans WHERE name = %s", (name,))
        row = cur.fetchone()
    return dict(zip(PLAN_COLUMNS, row)) if row else None


def update_plan(conn, plan_id: int, **values) -> None:
    sets = ", ".join(f"{k} = %({k})s" for k in values)
    with conn, conn.cursor() as cur:
        cur.execute(f"UPDATE run_plans SET {sets}, updated_at = now() WHERE plan_id = %(plan_id)s",
                    {**values, "plan_id": plan_id})


def upsert_plan(conn, spec: Spec, redo: Optional[str] = None) -> Dict:
    """The plan row for this spec, created or brought in line with the file."""
    plan = get_plan(conn, spec.name)
    info = dict(system=spec.system, purpose=spec.purpose, model_type=spec.model_type,
                model_name=spec.model_name, data_summary=spec.data_summary, spec_path=spec.path,
                spec_yaml=spec.text)
    if plan is None:
        with conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO run_plans (name, system, purpose, model_type, model_name, data_summary,
                                                  spec_path, spec_yaml, spec_sha1)
                           VALUES (%(name)s, %(system)s, %(purpose)s, %(model_type)s, %(model_name)s,
                                   %(data_summary)s, %(spec_path)s, %(spec_yaml)s, %(sha)s)""",
                        {**info, "name": spec.name, "sha": spec.fingerprint})
        return get_plan(conn, spec.name)
    changed = plan["spec_sha1"] != spec.fingerprint
    triggered = plan["run_card_uri"] is not None or plan["run_id"] is not None
    if changed and triggered and redo not in ("frames", "trigger"):
        why = ("it was loaded before run plans existed" if plan["spec_sha1"] is None
               else "the model, data or settings in the spec changed after it was triggered")
        raise PlanError(f"run '{spec.name}' already exists and {why}. Give the spec a new name for a "
                        f"new run, or pass --redo trigger to run this one again from the trigger step.")
    if changed and not triggered:
        info.update(status="planned", failed_step=None, error=None, frames_path=None, frame_count=None)
    update_plan(conn, plan["plan_id"], spec_sha1=spec.fingerprint, **info)
    return {**get_plan(conn, spec.name), "spec_changed": changed}


# --- steps -----------------------------------------------------------------------

def step_frames(conn, spec: Spec, plan: Dict, ctx) -> Dict:
    if spec.sections is not None:
        from .frames import read_section_frames, sample_sections
        df = read_section_frames(conn, spec.sections)
        missing = sorted(set(spec.sections) - set(df["section_id"]))
        if missing:
            ctx.say(f"  {len(missing)} of {len(spec.sections)} sections are not in the frame index, "
                    f"e.g. {', '.join(missing[:3])}")
        df = sample_sections(df, spec.one_in)
        names = image_names(df["frame_key"].tolist())
        ctx.say(f"  {len(names)} frames from {df['section_id'].nunique() if len(df) else 0} sections, "
                f"one recorded frame in {spec.one_in}")
    else:
        names = image_names(spec.images)
        ctx.say(f"  {len(names)} listed images")
    if not names:
        raise PlanError("no frames to run on: check the section ids against `curate build-frames`")
    path = work_dir_for(spec) / "frames.txt"
    if not ctx.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(names) + "\n")
    ctx.frames_path, ctx.frame_count = path, len(names)
    return {"frames_path": str(path), "frame_count": len(names)}


def step_trigger(conn, spec: Spec, plan: Dict, ctx) -> Dict:
    frames_path = plan.get("frames_path") or ctx.frames_path
    if not ctx.dry_run and not (frames_path and Path(frames_path).exists()):
        raise PlanError(f"the frame list is missing ({frames_path}); pass --redo frames")
    argv = trigger_argv(spec, frames_path)
    count = plan.get("frame_count") or ctx.frame_count
    if ctx.dry_run:
        ctx.say("  would run: pemad-infer " + " ".join(_quote(a) for a in argv))
        return {}
    if not ctx.confirm(f"Trigger {spec.model_type} on {count} images for '{spec.name}' "
                       f"(stages weights, uploads the input, starts Cloud Batch)?"):
        raise PlanError("not triggered: answered no (pass --yes to skip the question)")
    cli = _inference("cli")
    args = cli.build_parser().parse_args(argv)
    args.plan = spec.plan_info()
    result = cli.cmd_trigger(args) or {}
    if not result.get("run_card_uri"):
        raise PlanError("pemad-infer did not return a run card; update PEMAD-ESB-Inference")
    made = {k: result.get(k) for k in ("run_card_uri", "input_file_uri", "input_count", "missing_count",
                                        "output_file_uri", "triggered_at")}
    return {**made, "batch_job": None, "batch_state": None}   # a new trigger means a new job


def step_wait(conn, spec: Spec, plan: Dict, ctx) -> Optional[Dict]:
    if ctx.dry_run:
        ctx.say("  would wait for the Cloud Batch job")
        return {}
    bm = _inference("batch_monitor")
    job = plan.get("batch_job")
    if not job:
        job = bm.find_job_by_prefix(spec.model_type, created_after=plan.get("triggered_at"))
        if not job:
            ctx.say("  no Cloud Batch job for this run yet (Airflow can take a few minutes to submit it); "
                    "run the same command again later")
            return None
        update_plan(conn, plan["plan_id"], batch_job=job)
        ctx.say(f"  Cloud Batch job {job.rsplit('/', 1)[-1]}")
    state = bm.get_job_state(job)
    if state not in bm.TERMINAL_STATES:
        if not ctx.wait:
            update_plan(conn, plan["plan_id"], batch_state=state)
            ctx.say(f"  job is {state}; run the same command again to continue")
            return None
        ctx.say(f"  job is {state}; waiting (Ctrl-C is safe: the same command picks up here)")
        state = bm.poll_until_terminal(job)
    if state != "SUCCEEDED":
        update_plan(conn, plan["plan_id"], batch_state=state)
        raise PlanError(f"Cloud Batch job ended {state}; see Cloud Logging for job {job.rsplit('/', 1)[-1]}")
    return {"batch_job": job, "batch_state": state}


def step_export(conn, spec: Spec, plan: Dict, ctx) -> Dict:
    out = assets_dir_for(spec)
    if ctx.dry_run:
        ctx.say(f"  would export viewer assets to {out}")
        return {}
    viewer_export = _inference("viewer_export")
    e = spec.export
    result = viewer_export.export(run_card_uri=plan["run_card_uri"], output_dir=str(out),
                                  max_context_dim=int(e["max_context_dim"]), max_crop_dim=int(e["max_crop_dim"]),
                                  crop_padding_pct=float(e["crop_padding_pct"]), make_zip=False,
                                  context_for=e["context_for"])
    ctx.say(f"  {result['image_count']} images, {result['annotation_count']} detections -> {out}")
    if result.get("skipped_images"):
        ctx.say(f"  {len(result['skipped_images'])} images skipped (not in the input manifest)")
    return {"assets_dir": str(out)}


def step_ingest(conn, spec: Spec, plan: Dict, ctx) -> Dict:
    if ctx.dry_run:
        ctx.say("  would load the run into the database")
        return {}
    from . import ingest
    assets = plan.get("assets_dir") or str(assets_dir_for(spec))
    m = ingest.read_manifest(assets)
    rows = ingest.build_run_rows(m, assets, image_root=config.image_root())
    if rows["unmapped"]:
        ctx.say(f"  labels not in the taxonomy (stored without a top label): {rows['unmapped']}")
    written = ingest.write_run(conn, rows, spec.model_name, spec.system)
    ctx.say(f"  run #{written['run_id']}: " + ", ".join(f"{k} {v}" for k, v in written.items() if k != "run_id"))
    return {"run_id": written["run_id"]}


STEP_FUNCS: Dict[str, Callable] = {"frames": step_frames, "trigger": step_trigger, "wait": step_wait,
                                   "export": step_export, "ingest": step_ingest}


@dataclass
class Context:
    dry_run: bool = False
    yes: bool = False
    wait: bool = True
    say: Callable[[str], None] = print
    ask: Optional[Callable[[str], str]] = None
    frames_path: Optional[Path] = None
    frame_count: Optional[int] = None

    def confirm(self, question: str) -> bool:
        if self.yes:
            return True
        if self.ask is None:
            if not sys.stdin.isatty():
                raise PlanError("trigger needs a yes: pass --yes when not running in a terminal")
            self.ask = input
        return self.ask(question + " [y/N] ").strip().lower() in ("y", "yes")


def run_plan(conn, spec: Spec, ctx: Context, redo: Optional[str] = None,
             until: Optional[str] = None) -> Optional[Dict]:
    """Carry the spec's run as far as it can go now. Returns the plan row
    (None for a dry run, which writes nothing)."""
    if ctx.dry_run:
        ctx.say(f"{spec.name} ({spec.system}): {spec.purpose}")
        for step in steps_to_run("planned", None, redo, until):
            ctx.say(f"- {step}")
            STEP_FUNCS[step](conn, spec, {}, ctx)
        return None
    plan = upsert_plan(conn, spec, redo)
    if plan.get("spec_changed") and redo == "trigger":
        redo = "frames"   # the data may have changed too: rebuild the frame list first
    todo = steps_to_run(plan["status"], plan["failed_step"], redo, until)
    if not todo:
        ctx.say(f"{spec.name}: already {plan['status']} (run #{plan['run_id']}); "
                f"pass --redo <step> to run a step again")
        return plan
    ctx.say(f"{spec.name} ({spec.system}, {plan['status']}): {spec.purpose}")
    for step in todo:
        ctx.say(f"- {step}")
        try:
            made = STEP_FUNCS[step](conn, spec, plan, ctx)
        except KeyboardInterrupt:
            ctx.say("  stopped; run the same command to continue")
            return get_plan(conn, spec.name)
        except Exception as e:   # recorded on the plan, then shown
            conn.rollback()
            update_plan(conn, plan["plan_id"], status="failed", failed_step=step, error=str(e)[:2000])
            if isinstance(e, PlanError):
                raise
            raise PlanError(f"{step} failed: {e}") from e
        if made is None:   # waiting on something outside: stop here, nothing failed
            return get_plan(conn, spec.name)
        update_plan(conn, plan["plan_id"], status=STATUS_AFTER[step], failed_step=None, error=None, **made)
        plan = get_plan(conn, spec.name)
    return plan


def list_plans(conn) -> List[Dict]:
    with conn.cursor() as cur:
        cur.execute("""SELECT p.name, p.system, p.status, p.model_name, p.run_id, p.data_summary, p.purpose,
                              p.failed_step, p.error, p.updated_at,
                              (SELECT count(*) FROM detections d WHERE d.run_id = p.run_id) AS detections,
                              (SELECT count(*) FROM latest_reviews lr JOIN detections d USING (det_id)
                                WHERE d.run_id = p.run_id) AS reviewed
                       FROM run_plans p ORDER BY p.created_at, p.plan_id""")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def _inference(module: str):
    import importlib
    try:
        return importlib.import_module(f"pemad_esb_inference.{module}")
    except ImportError as e:
        raise PlanError("this step needs PEMAD-ESB-Inference in the same environment: "
                        "pip install -e ~/saltnoaa/PEMAD-ESB-Inference") from e


def _quote(a: str) -> str:
    return a if re.match(r"^[\w@%+=:,./-]+$", a) else "'" + a.replace("'", "'\\''") + "'"

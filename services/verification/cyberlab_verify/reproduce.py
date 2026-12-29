"""Step 1: reproduce one result from the draft.

1.1 `freeze`: copy the study's reproducibility package into a read-only folder and write a run
    manifest (code commit, dataset checksums, package versions, hardware, model settings, split
    indices, seeds) under a new verification run ID.
1.2 `ledger`: list every training job, tuning trial and evaluation, link each evaluation to its
    fitted model and explain how the reported run count was made.
1.3 `rescore`: recompute a reported mean score from the saved test predictions, one seed at a
    time with one fixed class list, and compare it with the displayed value to four decimals.
1.4 `rerun`: retrain one seed with the saved split and settings and compare it with that seed's
    original score against a tolerance that is written down before training starts.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "torch",
    "optuna",
    "scipy",
    "pyarrow",
)
_EXP = re.compile(r"^(?P<config>.+)-s(?P<seed>\d+)(?:@(?P<target>.+))?$")
_REPO = Path(__file__).resolve().parents[3]


def new_run_id(prefix: str = "verify") -> str:
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))
    return path


def parse_experiment(exp: str, main_dataset: str) -> dict[str, Any]:
    """'p2-lightgbm-s42@xfer-nf-unsw-nb15-v2' -> model config, seed, dataset, kind."""
    m = _EXP.match(exp)
    if m is None:
        raise ValueError(f"not an experiment id: {exp}")
    target = m["target"] or ""
    kind = "transfer" if target.startswith("xfer-") else "benchmark"
    dataset = target.removeprefix("xfer-") if target else main_dataset
    return {"config": m["config"], "seed": int(m["seed"]), "dataset": dataset, "kind": kind}


def read_runs_csv(pkg: Path) -> list[dict[str, str]]:
    with (pkg / "runs.csv").open() as fh:
        return list(csv.DictReader(fh))


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def git_commit() -> str:
    git = shutil.which("git")
    if git:
        res = subprocess.run(  # noqa: S603
            [git, "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        if res.returncode == 0:
            return res.stdout.strip()
    return "unknown"


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "cyberlab_n_jobs": os.environ.get("CYBERLAB_N_JOBS", "-1 (all cores)"),
    }
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        info["memory_gb"] = round(pages * size / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        res = subprocess.run(  # noqa: S603
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        info["gpus"] = [g.strip() for g in res.stdout.splitlines() if g.strip()]
    return info


def _read_only(root: Path) -> None:
    for p in sorted(root.rglob("*"), reverse=True):
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def prepared_dir(dataset_id: str, protocol: dict[str, Any], datasets_root: Path) -> Path:
    from cyberlab_data import benchmark_split, get_adapter, prepared_dir_for
    from cyberlab_schemas import SplitSpec

    split = SplitSpec.model_validate(protocol["split"])
    if dataset_id != protocol["dataset_id"]:
        split = benchmark_split(dataset_id, split)
    return prepared_dir_for(get_adapter(dataset_id).root(datasets_root), split)


# --------------------------------------------------------------------------- 1.1 freeze


def freeze(source: Path, out: Path, datasets_root: Path | None = None) -> dict[str, Any]:
    """Copy the package (a .zip or a folder) to `out/original`, make it read-only and write
    `out/run_manifest.json`. Refuses to overwrite an earlier frozen copy."""
    original = out / "original"
    if original.exists():
        raise FileExistsError(f"{original} already exists: the original outputs are kept as is")
    out.mkdir(parents=True, exist_ok=True)
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            z.extractall(original)
        source_sha = sha256_file(source)
    else:
        shutil.copytree(source, original)
        source_sha = None
    manifest = run_manifest(original, datasets_root, out)
    manifest["source"] = {"path": str(source), "sha256": source_sha}
    _read_only(original)
    write_json(out / "run_manifest.json", manifest)
    return manifest


def run_manifest(pkg: Path, datasets_root: Path | None, out: Path) -> dict[str, Any]:
    runs = read_runs_csv(pkg)
    protocol = _json(pkg / "research_protocol.json") or {}
    main = protocol.get("dataset_id", "")
    datasets: dict[str, dict[str, Any]] = {}
    models: dict[str, dict[str, Any]] = {}
    for r in runs:
        e = parse_experiment(r["experiment_id"], main)
        d = datasets.setdefault(
            e["dataset"],
            {"clean_parquet_sha256": set(), "dataset_manifest_sha256": set()},
        )
        d["clean_parquet_sha256"].add(r.get("data_sha256", ""))
        d["dataset_manifest_sha256"].add(r.get("dataset_manifest_sha256", ""))
        info = _json(pkg / "runs" / r["experiment_id"] / "model_info.json") or {}
        key = f"{e['config']} on {e['dataset']}" + (
            " (transfer)" if e["kind"] == "transfer" else ""
        )
        m = models.setdefault(
            key,
            {"template": info.get("template"), "tuned": info.get("tuned"), "seeds": {}},
        )
        m["seeds"][e["seed"]] = {
            "params": info.get("params"),
            "dropped_features": info.get("ablation_dropped_features") or [],
            "n_train": info.get("n_train"),
            "n_test": info.get("n_test"),
        }
    for d in datasets.values():
        d["clean_parquet_sha256"] = sorted(d["clean_parquet_sha256"])
        d["dataset_manifest_sha256"] = sorted(d["dataset_manifest_sha256"])
    if datasets_root is not None and protocol:
        for ds, d in datasets.items():
            d.update(_split_indices(ds, protocol, datasets_root, out))
    return {
        "verification_run_id": new_run_id(),
        "created_at": datetime.now(UTC).isoformat(),
        "study": {
            "project_id": protocol.get("project_id"),
            "protocol_version": protocol.get("version"),
            "protocol_sha256": protocol.get("sha256"),
            "split": protocol.get("split"),
            "tuning": protocol.get("tuning"),
        },
        "code": {
            "original_commits": sorted({r.get("code_version", "") for r in runs}),
            "verification_commit": git_commit(),
        },
        "environment": {
            "original": sorted({r.get("environment", "") for r in runs}),
            "verification": package_versions(),
        },
        "hardware_now": hardware(),
        "seeds": sorted({parse_experiment(r["experiment_id"], main)["seed"] for r in runs}),
        "datasets": datasets,
        "models": models,
        "runs_in_package": len(runs),
    }


def _split_indices(
    dataset_id: str, protocol: dict[str, Any], datasets_root: Path, out: Path
) -> dict[str, Any]:
    """Record which prepared row went to which split, and check the prepared data is the data
    the runs used."""
    pdir = prepared_dir(dataset_id, protocol, datasets_root)
    if not (pdir / "clean.parquet").exists():
        return {"prepared_dir": str(pdir), "split_indices": "prepared data not found"}
    df = pd.read_parquet(pdir / "clean.parquet")
    pos = np.arange(len(df))
    rec = pd.DataFrame(
        {
            "position": pos,
            "row_id": df["row_id"] if "row_id" in df.columns else pos,
            "split": df["split"],
            "Class": df["Class"],
        }
    )
    path = out / "split_indices" / f"{dataset_id}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec.to_csv(path, index=False)
    m = _json(pdir / "manifest.json") or {}
    return {
        "prepared_dir": str(pdir),
        "clean_parquet_sha256_now": sha256_file(pdir / "clean.parquet"),
        "raw_files": m.get("files", {}),
        "split_counts": m.get("split_counts", {}),
        "split_indices": str(path),
        "split_indices_sha256": sha256_file(path),
    }


# --------------------------------------------------------------------------- 1.2 ledger


def ledger(pkg: Path) -> dict[str, Any]:
    protocol = _json(pkg / "research_protocol.json") or {}
    main = protocol.get("dataset_id", "")
    jobs: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    searches: dict[tuple[str, str], dict[str, Any]] = {}
    for d in sorted((pkg / "runs").iterdir()):
        if not d.is_dir():
            continue
        e = parse_experiment(d.name, main)
        info = _json(d / "model_info.json") or {}
        tuning = _json(d / "tuning.json")
        job = {"model_run": d.name, **e, "fits": 1, "tuned": bool(info.get("tuned"))}
        if tuning is not None:
            s = searches.setdefault(
                (e["config"], e["dataset"]),
                {"model": e["config"], "dataset": e["dataset"], "ran_in": None, "reused_by": []},
            )
            if tuning.get("reused"):
                s["reused_by"].append(d.name)
            else:
                s["ran_in"], s["trials_run"] = d.name, int(tuning.get("trials_run", 0))
            s.setdefault("trials_run", int(tuning.get("trials_run", 0)))
            job["tuning_search"] = "reused" if tuning.get("reused") else "ran"
        jobs.append(job)
        n = len(pd.read_csv(d / "predictions.csv")) if (d / "predictions.csv").exists() else None
        evaluations.append(
            {"model_run": d.name, "target": e["dataset"], "file": "predictions.csv", "rows": n}
        )
        for t in info.get("transfer_targets") or []:
            f = d / f"transfer_{t}.csv"
            evaluations.append(
                {
                    "model_run": d.name,
                    "target": t,
                    "file": f.name if f.exists() else None,
                    "rows": len(pd.read_csv(f)) if f.exists() else None,
                    "note": None if f.exists() else "predictions not in this package",
                }
            )
    per_model: dict[str, int] = {}
    for ev in evaluations:
        per_model[ev["model_run"]] = per_model.get(ev["model_run"], 0) + 1
    reused = sorted(k for k, v in per_model.items() if v > 1)
    n_csv = len(read_runs_csv(pkg)) if (pkg / "runs.csv").exists() else None
    trial_fits = sum(int(s.get("trials_run", 0)) for s in searches.values())
    by_kind: dict[str, int] = {}
    for j in jobs:
        k = f"{j['kind']}{' (TTL removed)' if 'no_ttl' in j['config'] else ''}"
        by_kind[k] = by_kind.get(k, 0) + 1
    return {
        "summary": {
            "final_model_fits": len(jobs),
            "final_fits_by_kind": by_kind,
            "runs_csv_rows": n_csv,
            "tuning_searches": len(searches),
            "tuning_trial_fits": trial_fits,
            "evaluations": len(evaluations),
            "evaluations_missing_predictions": sum(1 for e in evaluations if e["file"] is None),
            "models_evaluated_on_several_datasets": len(reused),
        },
        "explanation": (
            f"The reported run count ({n_csv}) counts final model fits, one per model, dataset and "
            f"seed. It leaves out the {trial_fits} tuning-trial fits of the {len(searches)} "
            "settings searches (one search per model and dataset, reused by the other seeds). "
            f"{len(reused)} fitted models were each evaluated on more than one dataset (a "
            "transfer model predicts its own test split and every other dataset's test split), "
            f"so there are {len(evaluations)} evaluations in total."
        ),
        "tuning_searches": list(searches.values()),
        "jobs": jobs,
        "evaluations": evaluations,
    }


# --------------------------------------------------------------------------- 1.3 rescore


def macro_f1(y_true: pd.Series, y_pred: pd.Series, classes: list[str]) -> float:
    return float(
        f1_score(
            y_true.astype(str), y_pred.astype(str), labels=classes, average="macro", zero_division=0
        )
    )


def _run_dir(pkg: Path, config: str, seed: int, dataset: str | None, main: str) -> Path:
    suffix = "" if not dataset or dataset == main else f"@{dataset}"
    return pkg / "runs" / f"{config}-s{seed}{suffix}"


def model_name(config: str) -> str:
    """'p2-lightgbm_no_ttl' -> 'lightgbm_no_ttl' (the protocol version prefix removed)."""
    return re.sub(r"^p\d+-", "", config)


def displayed_mean(pkg: Path, config: str, dataset: str) -> float | None:
    a = _json(pkg / "analysis.json") or {}
    try:
        models = a["benchmark"]["per_dataset"][dataset]["models"]
        return float(models[model_name(config)]["aggregate"]["macro_f1"]["mean"])
    except (KeyError, TypeError):
        return None


def rescore(
    pkg: Path,
    config: str,
    dataset: str | None = None,
    seeds: list[int] | None = None,
    expected: float | None = None,
) -> dict[str, Any]:
    protocol = _json(pkg / "research_protocol.json") or {}
    main = protocol.get("dataset_id", "")
    dataset = dataset or main
    seeds = seeds or list(protocol.get("seeds") or [42, 43, 44, 45, 46])
    frames, class_lists = {}, set()
    for s in seeds:
        d = _run_dir(pkg, config, s, dataset, main)
        frames[s] = pd.read_csv(d / "predictions.csv")
        info = _json(d / "model_info.json") or {}
        class_lists.add(tuple(info.get("classes") or ()))
    # one class list for every seed: the union of the model classes and the test labels
    classes = sorted(
        {c for cl in class_lists for c in cl}
        | {str(c) for f in frames.values() for c in f["y_true"].unique()}
    )
    per_seed = []
    for s, f in frames.items():
        per_seed.append(
            {
                "seed": s,
                "test_rows": len(f),
                "macro_f1": round(macro_f1(f["y_true"], f["y_pred"], classes), 6),
                "classes_absent_from_test": sorted(set(classes) - set(f["y_true"].astype(str))),
            }
        )
    mean = float(np.mean([r["macro_f1"] for r in per_seed]))
    shown = expected if expected is not None else displayed_mean(pkg, config, dataset)
    return {
        "model": config,
        "dataset": dataset,
        "class_list": classes,
        "class_lists_identical_across_seeds": len(class_lists) == 1,
        "per_seed": per_seed,
        "mean": round(mean, 6),
        "displayed": shown,
        "matches_to_4_decimals": shown is not None and round(mean, 4) == round(shown, 4),
    }


# --------------------------------------------------------------------------- 1.4 rerun


def build_manifest(pkg: Path, experiment: str, new_id: str) -> tuple[Any, dict[str, Any]]:
    from cyberlab_schemas import ExperimentManifest, ModelSpec, SplitSpec

    protocol = _json(pkg / "research_protocol.json")
    if protocol is None:
        raise ValueError("the package has no research_protocol.json")
    e = parse_experiment(experiment, protocol["dataset_id"])
    if e["kind"] != "benchmark":
        raise ValueError("rerun supports benchmark runs (transfer runs need the target data too)")
    info = _json(pkg / "runs" / experiment / "model_info.json")
    if info is None:
        raise ValueError(f"no model_info.json for {experiment}")
    spec = next((m for m in protocol["models"] if m["name"] == model_name(e["config"])), None)
    if spec is None:
        raise ValueError(f"model {e['config']} is not in the protocol")
    params = dict(info["params"])  # the settings actually used (tuned ones if tuned)
    if spec["params"].get("drop_features"):
        params["drop_features"] = spec["params"]["drop_features"]
    from cyberlab_data import benchmark_split

    split = SplitSpec.model_validate(protocol["split"])
    if e["dataset"] != protocol["dataset_id"]:
        split = benchmark_split(e["dataset"], split)
    manifest = ExperimentManifest(
        experiment_id=new_id,
        project_id=protocol["project_id"],
        protocol_version=protocol["version"],
        protocol_sha256=protocol["sha256"],
        dataset_id=e["dataset"],
        model=ModelSpec(name=spec["name"], template=spec["template"], params=params),
        seed=e["seed"],
        label_scheme=protocol.get("label_scheme", "multiclass"),
        split=split,
        risk_tier="T1",
        max_minutes=600,
    )
    return manifest, {**e, "original_info": info}


def rerun(
    pkg: Path,
    experiment: str,
    tolerance: float,
    out: Path,
    datasets_root: Path,
    allow_different_data: bool = False,
) -> dict[str, Any]:
    from cyberlab_tabular import run_experiment

    run_id = new_run_id("rerun")
    work = out / run_id
    # the tolerance is fixed and written down before any training starts
    write_json(
        work / "preregistration.json",
        {
            "experiment": experiment,
            "tolerance_macro_f1": tolerance,
            "written_at": datetime.now(UTC).isoformat(),
            "rule": "pass when |reproduced - original| <= tolerance (absolute macro-F1)",
        },
    )
    manifest, e = build_manifest(pkg, experiment, run_id)
    pdir = prepared_dir(manifest.dataset_id, _json(pkg / "research_protocol.json"), datasets_root)
    runs = {r["experiment_id"]: r for r in read_runs_csv(pkg)}
    want = runs.get(experiment, {}).get("data_sha256", "")
    notes = _json(pdir / "preprocessing_notes.json") or {}
    have = notes.get("clean_parquet_sha256", "")
    same_data = bool(want) and want == have
    if not same_data and not allow_different_data:
        raise ValueError(
            f"the prepared data at {pdir} ({have[:12] or 'missing'}) is not the data the run "
            f"used ({want[:12]}); re-prepare it at the original code version first"
        )
    write_json(work / "manifest.json", json.loads(manifest.model_dump_json()))
    run_experiment(manifest, pdir, work / "run", explain=False)
    new = pd.read_csv(work / "run" / "predictions.csv")
    old = pd.read_csv(pkg / "runs" / experiment / "predictions.csv")
    classes = sorted(set(e["original_info"].get("classes") or []) | set(old["y_true"].astype(str)))
    a, b = (
        macro_f1(old["y_true"], old["y_pred"], classes),
        macro_f1(new["y_true"], new["y_pred"], classes),
    )
    agree = (
        float((old["y_pred"].astype(str).to_numpy() == new["y_pred"].astype(str).to_numpy()).mean())
        if len(old) == len(new)
        else None
    )
    report = {
        "rerun_id": run_id,
        "experiment": experiment,
        "command": " ".join(["cyberlab", *sys.argv[1:]]) if sys.argv else "",
        "prepared_dir": str(pdir),
        "same_data_as_original": same_data,
        "original_macro_f1": round(a, 6),
        "reproduced_macro_f1": round(b, 6),
        "difference": round(b - a, 6),
        "tolerance": tolerance,
        "passed": abs(b - a) <= tolerance,
        "same_test_rows": len(old) == len(new),
        "prediction_agreement": None if agree is None else round(agree, 6),
        "settings": json.loads(manifest.model.model_dump_json()),
        "seed": manifest.seed,
        "environment": package_versions(),
        "hardware": hardware(),
    }
    write_json(work / "rerun_report.json", report)
    return report

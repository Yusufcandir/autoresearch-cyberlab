"""Cleaning study, Steps 6, 8 and 10: pilot, frozen protocol and the training runs.

`clean-split` must have run first. Order: `pilot` (training rows of one dataset only, times and
memory), `freeze` (writes the protocol), then `fit`, which refuses to start when the code no
longer matches the frozen protocol. Every fit keeps its own folder. A failed fit is recorded and
stays visible; a fit that was interrupted starts again.

Identical rows always get identical predictions, so each fit predicts every distinct test row
(group) once. test.parquet lists the real test rows with their group and true class.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from cyberlab_verify.cleaning import SPLIT_SEEDS, TRAIN_SEEDS, _assign, policies
from cyberlab_verify.reproduce import write_json

MODELS = ("random_forest", "xgboost", "lightgbm", "resnet_mlp", "ft_transformer")
DEEP = ("resnet_mlp", "ft_transformer")
POLICIES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
DRAWN = ("P5", "P6", "P8")  # sampled again for every training seed
DEEP_STEPS = 10_000
HOLDOUT_ROWS = 200_000
PACKAGES = ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "torch", "pyarrow")


def settings() -> dict[str, Any]:
    """Everything fixed before the test rows are used. `fit` compares it with the protocol."""
    from cyberlab_tabular.templates import DEFAULT_PARAMS

    return {
        "params": {m: DEFAULT_PARAMS[m] for m in MODELS},
        "random_forest_class_weight": None,
        "deep_steps": DEEP_STEPS,
        "deep_stopping": "best macro-F1 on the same validation rows for every policy, patience 5",
        "holdout_rows": HOLDOUT_ROWS,
        "missing_values": "median of the policy's own training rows",
        "number_type": "float32, larger values cut to the largest float32",
        "split_seeds": list(SPLIT_SEEDS),
        "training_seeds": list(TRAIN_SEEDS),
        "tie_margins": [0.005, 0.0, 0.01],
        "formal_test": "split 101, LightGBM against XGBoost, P2 minus P1, 10,000 draws, Holm of 4",
    }


@dataclass
class Data:
    names: list[str]
    x: np.ndarray  # training rows, in the order of `table`
    y: np.ndarray
    table: pd.DataFrame
    weights: dict[int, float]
    x_hold: np.ndarray
    y_hold: np.ndarray
    x_test: np.ndarray  # one row per distinct test group
    test_groups: np.ndarray


def _matrix(path: Path, ids: list[np.ndarray]) -> list[np.ndarray]:
    """The predictors of several sets of rows, one column in memory at a time."""
    names = pq.read_schema(path).names
    out = [np.empty((len(i), len(names)), dtype=np.float32) for i in ids]
    big = np.finfo(np.float32).max
    for j, c in enumerate(names):
        v = np.clip(pq.read_table(path, columns=[c]).column(0).to_numpy(), -big, big)
        for m, i in zip(out, ids, strict=True):
            m[:, j] = v[i]
    return out


def _holdout(code: np.ndarray, at: np.ndarray, seed: int) -> np.ndarray:
    """Up to HOLDOUT_ROWS validation rows; small classes keep at least 50 of their rows."""
    if len(at) <= HOLDOUT_ROWS:
        return at
    rng = np.random.default_rng(seed)
    parts = []
    for c in np.unique(code[at]):
        mine = at[code[at] == c]
        n = min(len(mine), max(50, round(HOLDOUT_ROWS * len(mine) / len(at))))
        parts.append(rng.choice(mine, size=n, replace=False))
    return np.sort(np.concatenate(parts))


def _rows(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    rows = pd.read_parquet(folder / "rows.parquet")
    names = [str(c) for c in rows["class"].cat.categories]
    rows["code"] = rows.pop("class").cat.codes.astype("int64")
    return rows, names


def _data(
    folder: Path, rows: pd.DataFrame, names: list[str], part: np.ndarray, table: pd.DataFrame,
    weights: dict[int, float], seed: int,
) -> Data:  # fmt: skip
    ids, group, code = (rows[c].to_numpy() for c in ("row_id", "group", "code"))
    train = np.flatnonzero(part == 0)
    if not np.array_equal(ids[train], table["row_id"].to_numpy()):
        raise RuntimeError("the policy table does not list the training rows in order")
    hold = _holdout(code, np.flatnonzero(part == 1), seed)
    test = np.flatnonzero(part == 2)
    groups, first = np.unique(group[test], return_index=True)
    x, x_hold, x_test = _matrix(
        folder / "predictors.parquet", [ids[train], ids[hold], ids[test[first]]]
    )
    return Data(names, x, code[train], table, weights, x_hold, code[hold], x_test, groups)


def load(folder: Path, split: int) -> Data:
    rows, names = _rows(folder)
    here = folder / f"split{split}"
    part = pd.read_parquet(here / "partition.parquet")["part"].to_numpy()
    if not (here / "test.parquet").exists():
        rows[part == 2].to_parquet(here / "test.parquet", index=False)
    by_name = json.loads((here / "ledger.json").read_text())["p7_class_weights"]
    weights = {names.index(c): w for c, w in by_name.items()}
    table = pd.read_parquet(here / "training.parquet")
    return _data(folder, rows, names, part, table, weights, split)


def fit_predict(d: Data, policy: str, model: str, seed: int, gpu: bool) -> tuple[np.ndarray, int]:
    """Class probabilities for every distinct test row, in the fixed class order."""
    from cyberlab_tabular.templates import DEFAULT_PARAMS, TEMPLATES

    column = f"{policy}-s{seed}" if policy in DRAWN else policy
    if policy in ("P1", "P7"):
        x, y = d.x.copy(), d.y
    else:
        keep = d.table[column].to_numpy() == 0
        x, y = d.x[keep], d.y[keep]
    x_hold, x_test = d.x_hold.copy(), d.x_test.copy()
    for j in range(x.shape[1]):
        gaps = [np.isnan(m[:, j]) for m in (x, x_hold, x_test)]
        if any(g.any() for g in gaps):
            fill = 0.0 if gaps[0].all() else float(np.nanmedian(x[:, j]))
            for m, g in zip((x, x_hold, x_test), gaps, strict=True):
                m[g, j] = fill
    present = np.unique(y)  # a policy can lose a class; the models need codes without gaps
    compact = np.full(len(d.names), len(present) + 1)
    compact[present] = np.arange(len(present))
    w = np.array([d.weights[int(c)] for c in present]) if policy == "P7" else None
    if model in DEEP:
        from cyberlab_tabular.deep import TorchTabularClassifier

        p = dict(DEFAULT_PARAMS[model])
        opts = {k: p.pop(k) for k in ("lr", "weight_decay", "epochs", "batch_size", "class_weight")}
        net = TorchTabularClassifier(model, p, seed, gpu, **opts, steps=DEEP_STEPS)
        net.fit(x, compact[y], w, (x_hold, compact[d.y_hold]))
        small = net.predict_proba(x_test)
    else:
        m = TEMPLATES[model](DEFAULT_PARAMS[model], seed, gpu)
        if model == "random_forest":
            m.set_params(class_weight=None)  # the platform's default would reweight every policy
        m.fit(x, compact[y], sample_weight=None if w is None else w[compact[y]])
        small = np.asarray(m.predict_proba(x_test))
    proba = np.zeros((len(x_test), len(d.names)), dtype=np.float32)
    proba[:, present] = small
    return proba, len(x)


def _fit_record(d: Data, where: Path, policy: str, model: str, seed: int, gpu: bool) -> dict[str, Any]:  # fmt: skip
    """One fit, its predictions and its record. An error is a result too: it is written down."""
    where.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "policy": policy, "model": model, "seed": seed, "gpu": gpu, "status": "failed",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
    }  # fmt: skip
    t0 = time.monotonic()
    if gpu:
        import torch

        torch.cuda.reset_peak_memory_stats()
    try:
        proba, rec["training_rows"] = fit_predict(d, policy, model, seed, gpu)
        if not np.isfinite(proba).all():
            raise FloatingPointError("the model returned probabilities that are not numbers")
        frame = pd.DataFrame(proba, columns=[f"p:{c}" for c in d.names])
        frame.insert(0, "pred", proba.argmax(axis=1).astype("int8"))
        frame.insert(0, "group", d.test_groups)
        frame.to_parquet(where / "predictions.parquet", index=False)
        rec["status"] = "done"
    except Exception as exc:  # the study goes on and the gap stays visible
        rec["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    rec["seconds"] = round(time.monotonic() - t0, 1)
    rec["process_peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    if gpu:
        rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    write_json(where / "run.json", rec)
    return rec


def _revision() -> str:
    here = Path(__file__).parent
    cmd = ["git", "-C", str(here)]  # noqa: S607 - fixed command
    rev = subprocess.run([*cmd, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)  # noqa: S603
    dirty = subprocess.run([*cmd, "status", "--porcelain", "-uno"], capture_output=True, text=True, check=False)  # noqa: S603, E501  # fmt: skip
    return (rev.stdout.strip() or "unknown") + (" with local changes" if dirty.stdout else "")


def freeze(
    out: Path, datasets: list[str], models: list[str], chosen: list[str], reason: str = ""
) -> dict[str, Any]:
    """Step 6. A second call is an amendment and needs a reason; older versions are kept."""
    path = out / "protocol.json"
    versions = json.loads(path.read_text()) if path.exists() else []
    if versions and not reason:
        raise ValueError("a protocol is already frozen; an amendment needs --reason")
    data = {}
    for ds in datasets:
        src = json.loads((out / ds / "source.json").read_text())
        led = [json.loads((out / ds / f"split{s}" / "ledger.json").read_text())
               for s in SPLIT_SEEDS]  # fmt: skip
        data[ds] = {
            **{k: src[k] for k in ("sha256", "full_release", "predictors", "dropped_by_choice")},
            "class_counts": src["class_counts"],
            "test_ids_sha256": {str(r["partition_seed"]): r["test_ids_sha256"] for r in led},
            "exploratory": any(r["exploratory"] for r in led),
        }
    body = {
        "settings": settings(), "models": models, "policies": chosen, "data": data,
        "fits": len(datasets) * len(SPLIT_SEEDS) * len(chosen) * len(models) * len(TRAIN_SEEDS),
        "code": _revision(), "packages": {p: version(p) for p in PACKAGES},
    }  # fmt: skip
    entry = {
        "version": len(versions) + 1,
        "frozen": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "internal time stamp, not a public preregistration",
        "reason": reason or "first version",
        "fits_already_recorded": len(list(out.glob("*/split*/runs/*/*/*/run.json"))),
        "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
        **body,
    }
    write_json(path, [*versions, entry])
    return entry


def protocol(out: Path) -> dict[str, Any]:
    path = out / "protocol.json"
    if not path.exists():
        raise FileNotFoundError("no frozen protocol: run `clean-study freeze` first")
    last: dict[str, Any] = json.loads(path.read_text())[-1]
    if last["settings"] != json.loads(json.dumps(settings())):
        raise RuntimeError("the code's settings differ from the frozen protocol; amend it first")
    return last


def fit(out: Path, gpu: bool, datasets: list[str] | None = None) -> dict[str, int]:
    plan = protocol(out)
    count = {"done": 0, "failed": 0}
    for ds in [d for d in plan["data"] if datasets is None or d in datasets]:
        for s in SPLIT_SEEDS:
            here = out / ds / f"split{s}"
            todo = [(p, m, t, here / "runs" / p / m / f"s{t}") for t in TRAIN_SEEDS
                    for p in plan["policies"] for m in plan["models"]]  # fmt: skip
            left = [x for x in todo if not (x[3] / "run.json").exists()]
            if left:
                led = json.loads((here / "ledger.json").read_text())
                if led["test_ids_sha256"] != plan["data"][ds]["test_ids_sha256"][str(s)]:
                    raise RuntimeError(f"{ds} split {s}: the test rows changed since the freeze")
                d = load(out / ds, s)
                for p, m, t, where in left:
                    r = _fit_record(d, where, p, m, t, gpu)
                    print(f"{ds} split{s} {p} {m} s{t}: {r['status']} {r['seconds']} s", flush=True)
            for x in todo:
                count[json.loads((x[3] / "run.json").read_text())["status"]] += 1
    return count


def pilot(
    out: Path, dataset: str, gpu: bool, sizes: tuple[int, ...] = (50_000, 200_000)
) -> dict[str, Any]:
    """Step 8: the whole path on training rows of split 101 only, with a mock test set cut from
    them. Times at two sizes give a rough cost per fit for the full design."""
    folder = out / dataset
    rows, names = _rows(folder)
    part = pd.read_parquet(folder / "split101" / "partition.parquet")["part"].to_numpy()
    rows = rows[part == 0].reset_index(drop=True)
    rng = np.random.default_rng(8)
    order = rng.permutation(int(rows["group"].max()) + 1)  # a random rank for every group
    rank = order[rows["group"].to_numpy()]
    by_rank = np.sort(rank)
    runs: list[dict[str, Any]] = []
    checks: dict[str, bool] = {}
    for n in sizes:
        sub = rows[rank <= by_rank[min(n, len(rows)) - 1]].reset_index(drop=True)
        g = pd.factorize(sub["group"])[0]
        code = sub["code"].to_numpy()
        mock = _assign(g, code, len(names), 101)[g]
        table, _, weights = policies(sub[mock == 0], len(names), "pilot")
        d = _data(folder, sub, names, mock, table, weights, 101)
        for model in MODELS:
            r = _fit_record(d, out / "pilot" / dataset / str(n) / model, "P1", model, 42, gpu)
            runs.append({"rows_asked": n, "classes": len(np.unique(d.y)), **r})
            print(f"pilot {n} {model}: {r['status']} {r['seconds']} s", flush=True)
        if n == sizes[0]:
            for model in MODELS:
                a, _ = fit_predict(d, "P2", model, 42, gpu)
                b, _ = fit_predict(d, "P2", model, 42, gpu)
                checks[f"{model}: same seed gives the same classes"] = bool(
                    (a.argmax(1) == b.argmax(1)).all()
                )
    report = {
        "note": "pilot on training rows only; never part of the results",
        "dataset": dataset, "runs": runs, "checks": checks,
        "cpu_threads": os.environ.get("CYBERLAB_N_JOBS", "all"),
        "estimate": _estimate(out, runs),
    }  # fmt: skip
    write_json(out / "pilot" / f"{dataset}.json", report)
    return report


def _estimate(out: Path, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Hours for the full design on the datasets split so far. Time grows as rows**b, with b from
    the two pilot sizes (at least 1 for trees), and with the number of classes for boosting."""
    hours: dict[str, dict[str, float]] = {}
    for model in MODELS:
        done = [r for r in runs if r["model"] == model and r["status"] == "done"]
        if len(done) < 2:
            continue
        a, b = done[0], done[-1]
        slope = np.log(max(b["seconds"], 0.1) / max(a["seconds"], 0.1)) / np.log(
            b["training_rows"] / a["training_rows"]
        )
        slope = 0.0 if model in DEEP else max(1.0, float(slope))
        for led in sorted(out.glob("*/split*/ledger.json")):
            r = json.loads(led.read_text())
            for p, v in r["policies"].items():
                fits = len(TRAIN_SEEDS) if "-" not in p else 1
                kinds = sum(x > 0 for x in v["class_counts"].values())
                more = kinds / b["classes"] if model in ("xgboost", "lightgbm") else 1.0
                t = b["seconds"] * (v["rows"] / b["training_rows"]) ** slope * more * fits
                per = hours.setdefault(r["dataset"], {})
                per[model] = per.get(model, 0.0) + t / 3600
    return {
        "hours": {d: {m: round(h, 1) for m, h in v.items()} for d, v in hours.items()},
        "total_hours": round(sum(sum(v.values()) for v in hours.values()), 1),
        "warning": "a rough guess: it stretches small runs to millions of rows, one fit at a time",
    }

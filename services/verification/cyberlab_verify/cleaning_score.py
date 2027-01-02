"""Cleaning study, Steps 11 to 13: scores, changed rankings and their uncertainty.

Everything is computed from the saved predictions. A test group is one distinct row of
predictors, so all its copies share one prediction; `counts[g, c]` says how many test rows of
class c the group holds.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cyberlab_verify.cleaning import SPLIT_SEEDS, TRAIN_SEEDS
from cyberlab_verify.cleaning_run import protocol
from cyberlab_verify.reproduce import write_json

MARGINS = (0.005, 0.0, 0.01)
DRAWS = 10_000
FORMAL = ("lightgbm", "xgboost")
RARE = 0.01
MIN_GROUPS = 10  # a class with fewer test groups makes the resampling unreliable


def confusion(counts: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Rows are true classes, columns predicted classes."""
    k = counts.shape[1]
    return np.stack([np.bincount(pred, weights=counts[:, c], minlength=k) for c in range(k)])


def metrics(cm: np.ndarray) -> dict[str, Any]:
    tp, true, said, n = np.diag(cm), cm.sum(1), cm.sum(0), cm.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(true > 0, tp / true, np.nan)
        precision = np.where(said > 0, tp / said, np.nan)
        f1 = np.where(true + said > 0, 2 * tp / (true + said), 0.0)
    bottom = np.sqrt(n**2 - (said**2).sum()) * np.sqrt(n**2 - (true**2).sum())
    return {
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(np.nanmean(recall)),
        "mcc": float((tp.sum() * n - (said * true).sum()) / bottom) if bottom > 0 else None,
        "recall": recall, "precision": precision, "f1": f1, "support": true,
    }  # fmt: skip


def side(gap: float, margin: float) -> int:
    return 1 if gap > margin else -1 if gap < -margin else 0


def change(before: float, after: float, margin: float) -> str:
    a, b = side(before, margin), side(after, margin)
    if a == b:
        return "same"
    if a * b == -1:
        return "reversal"
    return "into a tie" if b == 0 else "out of a tie"


def _macro(stats: np.ndarray, k: int) -> np.ndarray:
    """Macro-F1 of each draw from its true positives, predicted rows and true rows per class."""
    tp, said, true = stats[:, :k], stats[:, k : 2 * k], stats[:, 2 * k :]
    size = said + true
    f1 = np.divide(2 * tp, size, out=np.zeros_like(tp), where=size > 0)
    out: np.ndarray = f1.mean(axis=1)
    return out


def bootstrap(
    counts: np.ndarray, preds: dict[tuple[str, str, int], np.ndarray], seed: int = 12,
    draws: int = DRAWS,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Macro-F1 per model and policy (mean over seeds) for the same draws of whole test groups.

    Groups with equal class counts and equal predictions in every fit are interchangeable, so
    drawing how often each such kind appears is the same as drawing the groups one by one."""
    k, keys = counts.shape[1], list(preds)
    table = np.column_stack([counts, *(preds[key] for key in keys)]).astype(np.int64)
    kinds, size = np.unique(table, axis=0, return_counts=True)
    c = kinds[:, :k].astype(float)
    total = c.sum(1)
    rng = np.random.default_rng(seed)
    parts = []
    for i, _ in enumerate(keys):
        said = np.eye(k)[kinds[:, k + i]]
        parts.append(np.column_stack([c * said, total[:, None] * said, c]))
    out: dict[str, list[np.ndarray]] = {}
    step = max(1, 20_000_000 // len(kinds))
    for start in range(0, draws, step):
        n = min(step, draws - start)
        drawn = rng.multinomial(size.sum(), size / size.sum(), size=n).astype(float)
        sums: dict[str, np.ndarray] = {}
        for (model, policy, _), m in zip(keys, parts, strict=True):
            name = f"{model}|{policy}"
            sums[name] = sums.get(name, 0.0) + _macro(drawn @ m, k)
        for name, v in sums.items():
            out.setdefault(name, []).append(v)
    seeds = {n: sum(f"{m}|{p}" == n for m, p, _ in keys) for n in out}
    return {n: np.concatenate(v) / seeds[n] for n, v in out.items()}


def test_change(point: float, drawn: np.ndarray) -> dict[str, Any]:
    low, high = np.percentile(drawn, [2.5, 97.5])
    extreme = int((np.abs(drawn - point) >= abs(point)).sum())
    return {"change": point, "low": float(low), "high": float(high),
            "p": (1 + extreme) / (len(drawn) + 1)}  # fmt: skip


test_change.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def holm(p: dict[str, float], planned: int = 4) -> dict[str, float]:
    """Holm's correction over the planned tests; a missing test still counts."""
    out, worst = {}, 0.0
    for i, (name, v) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        worst = max(worst, min(1.0, v * (planned - i)))
        out[name] = worst
    return out


def _predictions(here: Path, plan: dict[str, Any], groups: np.ndarray, missing: list[str],
                 ) -> dict[tuple[str, str, int], np.ndarray]:  # fmt: skip
    out = {}
    for p in plan["policies"]:
        for m in plan["models"]:
            for s in TRAIN_SEEDS:
                where = here / "runs" / p / m / f"s{s}"
                run = where / "run.json"
                status = json.loads(run.read_text())["status"] if run.exists() else "not run"
                if status != "done":
                    missing.append(f"{here.parent.name} {here.name} {p} {m} s{s}: {status}")
                    continue
                f = pd.read_parquet(where / "predictions.parquet", columns=["group", "pred"])
                if not np.array_equal(f["group"].to_numpy(), groups):
                    raise RuntimeError(f"{where}: predictions are not for this test set")
                out[m, p, s] = f["pred"].to_numpy().astype(np.int64)
    return out


def score(out: Path, draws: int = DRAWS) -> dict[str, Any]:
    plan = protocol(out)
    models, chosen = plan["models"], plan["policies"]
    runs, classes, pairs, missing = [], [], [], []
    formal: dict[str, dict[str, Any]] = {}
    for ds in plan["data"]:
        for s in SPLIT_SEEDS:
            here = out / ds / f"split{s}"
            if not (here / "test.parquet").exists():
                missing.append(f"{ds} split{s}: nothing was trained")
                continue
            led = json.loads((here / "ledger.json").read_text())
            names = list(led["policies"]["P1"]["class_counts"])
            base = led["policies"]["P1"]
            rare = [n for n, v in base["class_counts"].items() if v / base["rows"] < RARE]
            test = pd.read_parquet(here / "test.parquet")
            groups, at = np.unique(test["group"].to_numpy(), return_inverse=True)
            k = len(names)
            cell = at * k + test["code"].to_numpy()
            counts = np.bincount(cell, minlength=len(groups) * k).reshape(-1, k)
            equal = counts / counts.sum(1, keepdims=True)  # each group weighs the same
            preds = _predictions(here, plan, groups, missing)
            means: dict[tuple[str, str, str], float] = {}
            for weighting, table in (("rows", counts), ("groups", equal)):
                got: dict[tuple[str, str], list[float]] = {}
                for (m, p, t), pred in preds.items():
                    r = metrics(confusion(table, pred))
                    got.setdefault((m, p), []).append(r["macro_f1"])
                    tag = {"dataset": ds, "split": s, "policy": p, "model": m, "seed": t,
                           "weighting": weighting}  # fmt: skip
                    runs.append(
                        {**tag, **{x: r[x] for x in ("macro_f1", "balanced_accuracy", "mcc")}}
                    )
                    for c, name in enumerate(names):
                        classes.append({
                            **tag, "class": name, "rare": name in rare,
                            **{x: float(r[x][c]) for x in ("recall", "precision", "f1", "support")},
                        })  # fmt: skip
                for (m, p), v in got.items():
                    if len(v) == len(TRAIN_SEEDS):  # a mean over fewer seeds is not comparable
                        means[weighting, m, p] = float(np.mean(v))
            for w in ("rows", "groups"):
                for a, b in combinations(models, 2):
                    gap = {p: means[w, a, p] - means[w, b, p] for p in chosen
                           if (w, a, p) in means and (w, b, p) in means}  # fmt: skip
                    row = {"dataset": ds, "split": s, "weighting": w, "a": a, "b": b,
                           **{f"gap_{p}": gap.get(p) for p in chosen}}  # fmt: skip
                    for margin in MARGINS:
                        for p in chosen[1:]:
                            ok = "P1" in gap and p in gap
                            row[f"{p}_at_{margin}"] = (
                                change(gap["P1"], gap[p], margin) if ok else "missing"
                            )
                    pairs.append(row)
            if s == SPLIT_SEEDS[0]:
                formal[ds] = _formal(counts, names, preds, draws)
    adjusted = holm({d: r["p"] for d, r in formal.items() if r.get("p") is not None})
    for d, p_holm in adjusted.items():
        formal[d]["p_holm"] = p_holm
    folder = out / "scores"
    folder.mkdir(exist_ok=True)
    frame = pd.DataFrame(pairs)
    pd.DataFrame(runs).to_csv(folder / "runs.csv", index=False)
    pd.DataFrame(classes).to_csv(folder / "classes.csv", index=False)
    frame.to_csv(folder / "pairs.csv", index=False)
    report = {
        "protocol_version": plan["version"], "protocol_sha256": plan["sha256"],
        "fits_planned": plan["fits"], "fits_missing": len(missing), "missing": missing,
        "reversal_rates": rates(frame, chosen), "formal_test": formal,
        "note": "only formal_test is confirmatory; everything else is exploratory",
    }  # fmt: skip
    write_json(folder / "summary.json", report)
    return report


def rates(pairs: pd.DataFrame, chosen: list[str]) -> list[dict[str, Any]]:
    """Reversals over all complete pairs, averaged over splits, then equally over datasets."""
    out = []
    for w in ("rows", "groups"):
        part = pairs[pairs["weighting"] == w] if len(pairs) else pairs
        for margin in MARGINS:
            for p in chosen[1:]:
                if not len(part):
                    continue
                col = part[f"{p}_at_{margin}"]
                ok = part[col != "missing"]
                hit = (ok[f"{p}_at_{margin}"] == "reversal").astype(float)
                by_split = hit.groupby([ok["dataset"], ok["split"]]).mean()
                by_data = by_split.groupby(level=0).mean()
                out.append({
                    "weighting": w, "margin": margin, "policy": p, "against": "P1",
                    "reversals": int(hit.sum()), "complete_pairs": len(ok),
                    "missing_pairs": int((col == "missing").sum()),
                    "into_a_tie": int((col == "into a tie").sum()),
                    "out_of_a_tie": int((col == "out of a tie").sum()),
                    "rate_by_dataset": {str(d): float(v) for d, v in by_data.items()},
                    "rate": float(by_data.mean()) if len(by_data) else None,
                })  # fmt: skip
    return out


def _formal(counts: np.ndarray, names: list[str], preds: dict[tuple[str, str, int], np.ndarray],
            draws: int) -> dict[str, Any]:  # fmt: skip
    """LightGBM minus XGBoost, P2 minus P1. P2 minus P8 is added as exploratory."""
    a, b = FORMAL
    need = [(m, p, s) for m in FORMAL for p in ("P1", "P2", "P8") for s in TRAIN_SEEDS]
    if any(x not in preds for x in need):
        return {"status": "missing fits", "p": None}
    picked = {x: preds[x] for x in need}
    point = {}
    for m in FORMAL:
        for p in ("P1", "P2", "P8"):
            point[f"{m}|{p}"] = float(np.mean(
                [metrics(confusion(counts, picked[m, p, s]))["macro_f1"] for s in TRAIN_SEEDS]
            ))  # fmt: skip
    drawn = bootstrap(counts, picked, draws=draws)

    def change_of(v: dict[str, Any], p: str) -> Any:
        return (v[f"{a}|P2"] - v[f"{b}|P2"]) - (v[f"{a}|{p}"] - v[f"{b}|{p}"])

    main = test_change(change_of(point, "P1"), change_of(drawn, "P1"))
    control = test_change(change_of(point, "P8"), change_of(drawn, "P8"))
    groups = {n: int((counts[:, c] > 0).sum()) for c, n in enumerate(names)}
    thin = [n for n, g in groups.items() if g < MIN_GROUPS]
    flat = float(np.std(change_of(drawn, "P1"))) == 0.0
    result = {
        "pair": f"{a} minus {b}", "gap_P1": point[f"{a}|P1"] - point[f"{b}|P1"],
        "gap_P2": point[f"{a}|P2"] - point[f"{b}|P2"], **main,
        "against_matched_control": {**control, "label": "exploratory"},
        "test_groups_per_class": groups, "status": "ok",
    }  # fmt: skip
    if thin or flat:
        result["status"] = f"unreliable: too few test groups for {thin}" if thin else "no variation"
        result["p_withheld"] = result["p"]
        result["p"] = None
    return result

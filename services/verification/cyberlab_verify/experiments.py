"""Steps 3-5: repeated splits, a fair binary transfer matrix and one difficult transfer.

These drivers call the platform's own reviewed code (dataset preparation, model templates,
the Optuna search on the validation split) directly, without the language-model agents, so
they cost nothing in API credit. Original prepared data is only read; new splits are written
under the output folder.

Step 3 `repeated_splits`: three stratified 70/10/20 splits (split seeds 101-103) of the same
    rows, each tuned on its own validation set with the settings frozen for three training
    seeds (42-44); scores per run, per split and between splits, and the rare classes.
Step 4 `transfer_matrix`: LightGBM trained on one dataset's training split (shared features,
    identifiers excluded), decision threshold fixed on that dataset's validation split, then
    the same fitted model scored on its own test split and on every other dataset's test split.
Step 5 `difficult_transfer`: error breakdown, feature-distribution shift (Wasserstein distance,
    Jensen-Shannon divergence) with a plot, and the TTL ablation with matched rows and seeds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef

from cyberlab_verify.data_audit import IDENTIFIER_FEATURES, TTL
from cyberlab_verify.reproduce import macro_f1, write_json

ATTACK, BENIGN = "ATTACK", "BENIGN"
SHIFT_FEATURES = ("MIN_TTL", "MAX_TTL", "L7_PROTO", "LONGEST_FLOW_PKT")
CATEGORICAL = ("L7_PROTO",)


def _original_notes(pdir: Path) -> dict[str, Any]:
    p = pdir / "preprocessing_notes.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _manifest(template: str, params: dict[str, Any], seed: int, dataset: str, **kw: Any) -> Any:
    from cyberlab_schemas import ExperimentManifest, ModelSpec, SplitSpec

    return ExperimentManifest(
        experiment_id=kw.pop("experiment_id", f"verify@{dataset}-s{seed}"),
        project_id="phase3-verification",
        protocol_version=1,
        protocol_sha256="0" * 64,
        dataset_id=dataset,
        model=ModelSpec(name=template, template=template, params=params),
        seed=seed,
        label_scheme=kw.pop("label_scheme", "multiclass"),
        split=kw.pop("split", SplitSpec()),
        risk_tier="T1",
        max_minutes=600,
        **kw,
    )


def tune_on_validation(
    template: str,
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    trials: int,
    max_rows: int,
    dataset: str,
) -> dict[str, Any]:
    """The platform's Optuna search on the validation split, without the shared cache."""
    import os

    from cyberlab_schemas import TuningSpec
    from cyberlab_tabular.templates import tune

    os.environ.pop("CYBERLAB_TUNING_CACHE", None)
    m = _manifest(
        template, {}, 0, dataset, tuning=TuningSpec(trials=trials, max_train_rows=max_rows)
    )
    return tune(m, x_tr, y_tr, x_val, y_val)


# --------------------------------------------------------------------------- Step 3


def repeated_splits(
    dataset: str,
    datasets_root: Path,
    out: Path,
    template: str = "lightgbm",
    split_seeds: tuple[int, ...] = (101, 102, 103),
    train_seeds: tuple[int, ...] = (42, 43, 44),
    trials: int = 20,
    max_tuning_rows: int = 50_000,
    rare: tuple[str, ...] = ("Worms", "Shellcode", "Backdoor"),
) -> dict[str, Any]:
    from sklearn.preprocessing import LabelEncoder

    from cyberlab_data import get_adapter, load_split, prepared_dir_for
    from cyberlab_schemas import SplitSpec
    from cyberlab_tabular import run_experiment

    adapter = get_adapter(dataset)
    root = adapter.root(datasets_root)
    onotes = _original_notes(prepared_dir_for(root, SplitSpec()))
    caps = {"benign_cap": onotes.get("benign_cap"), "class_cap": onotes.get("class_cap")}
    sample_seed = int(onotes.get("sample_seed", (onotes.get("split") or {}).get("seed", 42)))
    runs: list[dict[str, Any]] = []
    rare_rows: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []
    for s in split_seeds:
        split = SplitSpec(seed=s, test_fraction=0.2, val_fraction=0.1)
        pdir = out / "prepared" / f"{adapter.key}-split{s}"
        adapter.prepare(root, split, sample_seed=sample_seed, out=pdir, **caps)
        clean = pd.read_parquet(pdir / "clean.parquet", columns=["row_id", "Class", "split"])
        rec = out / "split_records" / f"{adapter.key}-split{s}.csv.gz"
        rec.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(rec, index=False)
        x_tr, y_tr = load_split(pdir, "train")
        x_val, y_val = load_split(pdir, "val")
        enc = LabelEncoder().fit(pd.concat([y_tr, y_val]))
        tuning = tune_on_validation(
            template,
            x_tr,
            enc.transform(y_tr),
            x_val,
            enc.transform(y_val),
            trials,
            max_tuning_rows,
            adapter.dataset_id,
        )
        params = tuning["best_params"]
        splits.append(
            {
                "split_seed": s,
                "rows": {k: int(v) for k, v in clean["split"].value_counts().items()},
                "row_record": str(rec),
                "test_class_counts": {
                    str(k): int(v)
                    for k, v in clean.loc[clean["split"] == "test", "Class"].value_counts().items()
                },
                "tuned_params": params,
                "validation_score": tuning["best_value"],
            }
        )
        for t in train_seeds:
            rdir = out / "runs" / f"split{s}-seed{t}"
            # '@' in the id: verification models are not kept on disk
            m = _manifest(
                template,
                params,
                t,
                adapter.dataset_id,
                split=split,
                experiment_id=f"verify@split{s}-seed{t}",
            )
            run_experiment(m, pdir, rdir, explain=False)
            pred = pd.read_csv(rdir / "predictions.csv")
            classes = sorted(set(clean["Class"].astype(str)))
            runs.append(
                {
                    "split_seed": s,
                    "train_seed": t,
                    "macro_f1": round(macro_f1(pred["y_true"], pred["y_pred"], classes), 6),
                    "predictions": str(rdir / "predictions.csv"),
                }
            )
            for c in rare:
                rows = pred["y_true"].astype(str) == c
                n, ok = int(rows.sum()), int((pred.loc[rows, "y_pred"].astype(str) == c).sum())
                rare_rows.append(
                    {
                        "split_seed": s,
                        "train_seed": t,
                        "class": c,
                        "test_rows": n,
                        "correct": ok,
                        "recall": round(ok / n, 4) if n else None,
                        "note": None if n else "no test rows for this class in this split",
                    }
                )
    by_split = {s: [r["macro_f1"] for r in runs if r["split_seed"] == s] for s in split_seeds}
    means = {s: float(np.mean(v)) for s, v in by_split.items()}
    report = {
        "dataset": adapter.display,
        "model": template,
        "design": {
            "split": "stratified 70/10/20 on the same rows (sample seed fixed)",
            "sample_seed": sample_seed,
            "caps": caps,
            "split_seeds": list(split_seeds),
            "train_seeds": list(train_seeds),
            "tuning": f"{trials} Optuna trials on each split's validation set, frozen for its seeds",
            "final_fits": len(runs),
        },
        "splits": splits,
        "runs": runs,
        "per_split": {
            str(s): {
                "scores": v,
                "mean": round(means[s], 6),
                "sd_between_training_seeds": round(float(np.std(v, ddof=1)), 6)
                if len(v) > 1
                else None,
            }
            for s, v in by_split.items()
        },
        "between_split_means": {
            "means": [round(means[s], 6) for s in split_seeds],
            "range": round(max(means.values()) - min(means.values()), 6),
            "sd": round(float(np.std(list(means.values()), ddof=1)), 6) if len(means) > 1 else None,
        },
        "rare_classes": rare_rows,
    }
    write_json(out / f"repeated_splits_{adapter.key}.json", report)
    (out / f"repeated_splits_{adapter.key}.md").write_text(_splits_md(report))
    return report


def _splits_md(r: dict[str, Any]) -> str:
    lines = [
        f"# Repeated splits: {r['model']} on {r['dataset']}",
        "",
        "| Split seed | "
        + " | ".join(f"seed {t}" for t in r["design"]["train_seeds"])
        + " | Mean | SD |",
        "|---|" + "---:|" * (len(r["design"]["train_seeds"]) + 2),
    ]
    for s, v in r["per_split"].items():
        lines.append(
            f"| {s} | "
            + " | ".join(f"{x:.4f}" for x in v["scores"])
            + f" | {v['mean']:.4f} | {v['sd_between_training_seeds'] or 0:.4f} |"
        )
    b = r["between_split_means"]
    lines += [
        "",
        f"Between split means: range {b['range']:.4f}, SD {b['sd'] or 0:.4f}.",
        "",
        "| Split | Seed | Class | Test rows | Correct | Recall |",
        "|---|---|---|---:|---:|---:|",
    ]
    for x in r["rare_classes"]:
        rec = "n/a" if x["recall"] is None else f"{x['recall']:.4f}"
        lines.append(
            f"| {x['split_seed']} | {x['train_seed']} | {x['class']} | {x['test_rows']} | "
            f"{x['correct']} | {rec} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Step 4


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold on P(attack) with the best macro-F1 on the source validation rows; ties go
    to the threshold closest to 0.5."""
    cands = np.unique(np.concatenate([np.quantile(p, np.linspace(0.005, 0.995, 199)), [0.5]]))
    best, best_t = -1.0, 0.5
    for t in cands:
        f = f1_score(y, (p >= t).astype(int), average="macro", zero_division=0)
        if f > best + 1e-12 or (abs(f - best) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best, best_t = f, float(t)
    return best_t


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 6),
        "mcc": round(float(matthews_corrcoef(y, pred)), 6),
        "attack_recall": round(tp / (tp + fn), 6) if tp + fn else None,
        "false_positive_rate": round(fp / (fp + tn), 6) if fp + tn else None,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "rows": int(len(y)),
        "attack_share": round(float(np.mean(y)), 6),
    }


def _load(pdir: Path, which: str, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(pdir / "clean.parquet")
    part = df[df["split"] == which].reset_index(drop=True)
    meta = pd.DataFrame(
        {
            "row_id": part["row_id"] if "row_id" in part.columns else np.arange(len(part)),
            "y_class": part["Class"].astype(str),
            "y_true": (part["Class"].astype(str) != BENIGN).astype(int),
        }
    )
    return part[features], meta


def _agg(vals: list[float | None]) -> dict[str, Any]:
    v = [x for x in vals if x is not None]
    return {
        "mean": round(float(np.mean(v)), 6) if v else None,
        "sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None,
        "n_seeds": len(v),
    }


def check_inputs(datasets: list[str], datasets_root: Path) -> dict[str, Any]:
    """Feature names, order and label mapping of each dataset, and a units screen."""
    from cyberlab_data import get_adapter, prepared_dir_for
    from cyberlab_schemas import SplitSpec

    info: dict[str, Any] = {}
    feats: dict[str, list[str]] = {}
    summary: dict[str, dict[str, Any]] = {}
    for d in datasets:
        a = get_adapter(d)
        pdir = prepared_dir_for(a.root(datasets_root), SplitSpec())
        m = json.loads((pdir / "manifest.json").read_text())
        feats[a.dataset_id] = list(m["features"])
        classes = sorted(m["class_counts"])
        info[a.dataset_id] = {
            "prepared_dir": str(pdir),
            "label_mapping": {c: (BENIGN if c == BENIGN else ATTACK) for c in classes},
            "class_counts": m["class_counts"],
            "split_counts": m["split_counts"],
        }
        df = pd.read_parquet(pdir / "clean.parquet", columns=m["features"])
        summary[a.dataset_id] = {
            c: {"median": float(df[c].median()), "p99": float(df[c].quantile(0.99))}
            for c in m["features"]
        }
    first = next(iter(feats.values()))
    shared = [c for c in first if all(c in f for f in feats.values())]
    order_same = all([c for c in f if c in shared] == shared for f in feats.values())
    unit_flags = []
    for c in shared:
        meds = {d: s[c]["median"] for d, s in summary.items() if s[c]["median"] > 0}
        if len(meds) > 1 and max(meds.values()) / min(meds.values()) > 1000:
            unit_flags.append(
                f"{c}: medians differ more than 1000-fold across datasets "
                f"({ {k: round(v, 3) for k, v in meds.items()} }); check units"
            )
    return {
        "datasets": info,
        "shared_features": shared,
        "feature_order_identical": order_same,
        "features_only_in_some": {d: sorted(set(f) - set(shared)) for d, f in feats.items()},
        "positive_class": ATTACK,
        "feature_summary": summary,
        "unit_flags": unit_flags,
    }


def transfer_matrix(
    datasets: list[str],
    datasets_root: Path,
    out: Path,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    tuned: bool = False,
    trials: int = 20,
    max_tuning_rows: int = 50_000,
    drop: tuple[str, ...] = (),
    sources: list[str] | None = None,
    targets: list[str] | None = None,
    label: str = "transfer_matrix",
) -> dict[str, Any]:
    from cyberlab_data import get_adapter
    from cyberlab_tabular.templates import DEFAULT_PARAMS, TEMPLATES

    ids = [get_adapter(d).dataset_id for d in datasets]
    checks = check_inputs(datasets, datasets_root)
    excluded = sorted(set(IDENTIFIER_FEATURES) | set(drop))
    features = [c for c in checks["shared_features"] if c not in excluded]
    pdirs = {i: Path(checks["datasets"][i]["prepared_dir"]) for i in ids}
    sources = [get_adapter(d).dataset_id for d in sources] if sources else ids
    targets = [get_adapter(d).dataset_id for d in targets] if targets else ids
    tests = {t: _load(pdirs[t], "test", features) for t in targets}
    cells: dict[str, dict[str, Any]] = {}
    settings: dict[str, Any] = {}
    for src in sources:
        x_tr, m_tr = _load(pdirs[src], "train", features)
        x_val, m_val = _load(pdirs[src], "val", features)
        params = dict(DEFAULT_PARAMS["lightgbm"])
        if tuned:
            t = tune_on_validation(
                "lightgbm",
                x_tr,
                m_tr["y_true"].to_numpy(),
                x_val,
                m_val["y_true"].to_numpy(),
                trials,
                max_tuning_rows,
                src,
            )
            params = t["best_params"]
        majority = int(m_tr["y_true"].mean() >= 0.5)
        settings[src] = {
            "params": params,
            "source_majority": ATTACK if majority else BENIGN,
            "thresholds": {},
        }
        for seed in seeds:
            model = TEMPLATES["lightgbm"](params, seed, False)
            model.fit(x_tr.to_numpy(), m_tr["y_true"].to_numpy())
            thr = choose_threshold(
                m_val["y_true"].to_numpy(), model.predict_proba(x_val.to_numpy())[:, 1]
            )
            settings[src]["thresholds"][seed] = round(thr, 6)
            for tgt in targets:
                x_t, m_t = tests[tgt]
                p = model.predict_proba(x_t.to_numpy())[:, 1]
                pred = (p >= thr).astype(int)
                f = out / "predictions" / label / f"{src}__{tgt}__s{seed}.csv"
                f.parent.mkdir(parents=True, exist_ok=True)
                m_t.assign(p_attack=p.round(6), y_pred=pred).to_csv(f, index=False)
                cell = cells.setdefault(f"{src}|{tgt}", {"source": src, "target": tgt, "seeds": {}})
                cell["seeds"][seed] = {
                    **binary_metrics(m_t["y_true"].to_numpy(), pred),
                    "threshold": round(thr, 6),
                    "predictions": str(f),
                }
        for tgt in targets:
            y = tests[tgt][1]["y_true"].to_numpy()
            cells[f"{src}|{tgt}"]["constant_predictor"] = binary_metrics(
                y, np.full(len(y), majority)
            )
    for c in cells.values():
        ss = c["seeds"].values()
        c["mean"] = {
            k: _agg([s[k] for s in ss])
            for k in ("macro_f1", "mcc", "attack_recall", "false_positive_rate")
        }
        c["target_attack_share"] = next(iter(ss))["attack_share"]
        c["in_domain"] = c["source"] == c["target"]
    gaps = {}
    for c in cells.values():
        diag = cells.get(f"{c['source']}|{c['source']}")
        if not c["in_domain"] and diag:
            gaps[f"{c['source']}|{c['target']}"] = round(
                diag["mean"]["macro_f1"]["mean"] - c["mean"]["macro_f1"]["mean"], 6
            )
    check = _recheck(next(iter(next(iter(cells.values()))["seeds"].values())))
    report = {
        "label": label,
        "label_scheme": "binary (BENIGN = 0, any attack = 1); positive class ATTACK",
        "model": "lightgbm",
        "settings": "source-tuned" if tuned else "platform defaults",
        "threshold_rule": "best macro-F1 on the source validation split; target data never used",
        "seeds": list(seeds),
        "features_used": features,
        "features_excluded": excluded,
        "input_checks": {k: v for k, v in checks.items() if k != "feature_summary"},
        "source_settings": settings,
        "cells": cells,
        "transfer_gaps_macro_f1": gaps,
        "manual_cell_check": check,
        "exploratory": False,
    }
    write_json(out / f"{label}.json", report)
    write_json(out / f"{label}_feature_summary.json", checks["feature_summary"])
    (out / f"{label}.md").write_text(_matrix_md(report, sources, targets))
    return report


def _recheck(seed_cell: dict[str, Any]) -> dict[str, Any]:
    """Recompute one cell from its saved predictions file, independently of the run above."""
    f = pd.read_csv(seed_cell["predictions"])
    tp = int(((f.y_true == 1) & (f.y_pred == 1)).sum())
    fp = int(((f.y_true == 0) & (f.y_pred == 1)).sum())
    fn = int(((f.y_true == 1) & (f.y_pred == 0)).sum())
    tn = int(((f.y_true == 0) & (f.y_pred == 0)).sum())
    f1a = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1b = 2 * tn / (2 * tn + fn + fp) if tn else 0.0
    mf1 = (f1a + f1b) / 2
    return {
        "file": seed_cell["predictions"],
        "confusion_from_file": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "macro_f1_by_hand": round(mf1, 6),
        "reported_macro_f1": seed_cell["macro_f1"],
        "agrees": abs(mf1 - seed_cell["macro_f1"]) < 1e-6,
    }


def _matrix_md(r: dict[str, Any], sources: list[str], targets: list[str]) -> str:
    def table(metric: str, title: str) -> list[str]:
        rows = [
            f"### {title}",
            "",
            "| Train \\ Test | " + " | ".join(targets) + " |",
            "|---|" + "---:|" * len(targets),
        ]
        for s in sources:
            vals = []
            for t in targets:
                m = r["cells"][f"{s}|{t}"]["mean"][metric]
                vals.append("n/a" if m["mean"] is None else f"{m['mean']:.4f} ± {m['sd'] or 0:.4f}")
            rows.append(f"| {s} | " + " | ".join(vals) + " |")
        return [*rows, ""]

    lines = [
        f"# Binary transfer matrix ({r['settings']})",
        "",
        f"Threshold: {r['threshold_rule']}. Seeds: {r['seeds']}. Excluded features: "
        f"{', '.join(r['features_excluded'])}. Feature order identical: "
        f"{r['input_checks']['feature_order_identical']}.",
        "",
    ]
    for metric, title in (
        ("macro_f1", "Macro-F1"),
        ("mcc", "MCC"),
        ("attack_recall", "Attack recall"),
        ("false_positive_rate", "False-positive rate"),
    ):
        lines += table(metric, title)
    lines += ["### Transfer gap (source diagonal minus target macro-F1)", ""]
    lines += [
        f"- {k.replace('|', ' to ')}: {v:.4f}" for k, v in r["transfer_gaps_macro_f1"].items()
    ]
    lines += [
        "",
        "### Constant predictor (source majority class) and target attack share",
        "",
        "| Train | Test | Constant macro-F1 | Target attack share |",
        "|---|---|---:|---:|",
    ]
    for c in r["cells"].values():
        lines.append(
            f"| {c['source']} | {c['target']} | "
            f"{c['constant_predictor']['macro_f1']:.4f} | {c['target_attack_share']:.4f} |"
        )
    chk = r["manual_cell_check"]
    lines += [
        "",
        f"Cell recomputed by hand from `{chk['file']}`: macro-F1 "
        f"{chk['macro_f1_by_hand']:.6f} (reported {chk['reported_macro_f1']:.6f}), "
        f"agrees: {chk['agrees']}.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Step 5


def _jsd(a: pd.Series, b: pd.Series) -> float:
    from scipy.spatial.distance import jensenshannon

    cats = sorted(set(a.unique()) | set(b.unique()))
    pa = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    pb = b.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return float(jensenshannon(pa, pb, base=2) ** 2)


def distribution_shift(
    src: pd.DataFrame, tgt: pd.DataFrame, features: tuple[str, ...] = SHIFT_FEATURES
) -> dict[str, Any]:
    """Source versus target, overall and within each class (BENIGN, ATTACK)."""
    from scipy.stats import wasserstein_distance

    out: dict[str, Any] = {}
    for f in features:
        if f not in src.columns or f not in tgt.columns:
            out[f] = "feature missing"
            continue
        res: dict[str, Any] = {
            "measure": "Jensen-Shannon divergence (base 2)"
            if f in CATEGORICAL
            else "Wasserstein distance"
        }
        for name, ms, mt in (
            ("all rows", slice(None), slice(None)),
            (BENIGN, src["_y"] == 0, tgt["_y"] == 0),
            (ATTACK, src["_y"] == 1, tgt["_y"] == 1),
        ):
            a, b = src.loc[ms, f], tgt.loc[mt, f]
            if len(a) == 0 or len(b) == 0:
                res[name] = None
                continue
            res[name] = round(
                _jsd(a, b) if f in CATEGORICAL else float(wasserstein_distance(a, b)), 6
            )
            if f not in CATEGORICAL:
                res[f"{name} medians"] = [float(a.median()), float(b.median())]
        out[f] = res
    return out


def plot_shift(src: pd.DataFrame, tgt: pd.DataFrame, names: tuple[str, str], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, f in zip(axes.ravel(), SHIFT_FEATURES, strict=True):
        if f in CATEGORICAL:
            top = pd.concat([src[f], tgt[f]]).value_counts().index[:12]
            idx = np.arange(len(top))
            w = 0.2
            for k, (df, nm) in enumerate(((src, names[0]), (tgt, names[1]))):
                for j, (cls, yv) in enumerate(((BENIGN, 0), (ATTACK, 1))):
                    share = (
                        df.loc[df["_y"] == yv, f]
                        .value_counts(normalize=True)
                        .reindex(top, fill_value=0)
                    )
                    ax.bar(idx + (2 * k + j - 1.5) * w, share.to_numpy(), w, label=f"{nm} {cls}")
            ax.set_xticks(idx, [f"{v:g}" for v in top], rotation=45, fontsize=7)
            ax.set_ylabel("share of class")
        else:
            hi = float(pd.concat([src[f], tgt[f]]).quantile(0.995)) or 1.0
            bins = np.linspace(0, hi, 50)
            for df, nm, ls in ((src, names[0], "-"), (tgt, names[1], "--")):
                for cls, yv in ((BENIGN, 0), (ATTACK, 1)):
                    ax.hist(
                        df.loc[df["_y"] == yv, f].clip(upper=hi),
                        bins=bins,
                        density=True,
                        histtype="step",
                        linestyle=ls,
                        label=f"{nm} {cls}",
                    )
            ax.set_ylabel("density")
        ax.set_title(f)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{names[0]} (solid) versus {names[1]} (dashed), by class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def difficult_transfer(
    source: str,
    target: str,
    datasets: list[str],
    datasets_root: Path,
    out: Path,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    matrix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from cyberlab_data import get_adapter

    src, tgt = get_adapter(source).dataset_id, get_adapter(target).dataset_id
    full = matrix or transfer_matrix(
        datasets,
        datasets_root,
        out,
        seeds,
        sources=[src],
        targets=[src, tgt],
        label="step5_full",
    )
    reduced = transfer_matrix(
        datasets,
        datasets_root,
        out,
        seeds,
        drop=TTL,
        sources=[src],
        targets=[src, tgt],
        label="step5_without_ttl",
    )
    cell = full["cells"][f"{src}|{tgt}"]
    errors: dict[str, Any] = {"per_seed": {}, "missed_by_attack_class": {}}
    for seed, s in cell["seeds"].items():
        c = s["confusion"]
        errors["per_seed"][seed] = {
            "missed_attacks": c["fn"],
            "false_alarms": c["fp"],
            "attacks": c["fn"] + c["tp"],
            "benign": c["tn"] + c["fp"],
        }
        f = pd.read_csv(s["predictions"])
        att = f[f.y_true == 1]
        for cls, g in att.groupby("y_class"):
            e = errors["missed_by_attack_class"].setdefault(cls, {"rows": len(g), "missed": []})
            e["missed"].append(int((g.y_pred == 0).sum()))
    fn = np.mean([v["missed_attacks"] for v in errors["per_seed"].values()])
    fp = np.mean([v["false_alarms"] for v in errors["per_seed"].values()])
    errors["mean_missed_attacks"], errors["mean_false_alarms"] = (
        round(float(fn), 1),
        round(float(fp), 1),
    )
    errors["dominant_error"] = (
        "missed attacks" if fn > fp else ("false alarms" if fp > fn else "neither (equal)")
    )
    for e in errors["missed_by_attack_class"].values():
        e["mean_recall"] = round(1 - float(np.mean(e["missed"])) / e["rows"], 4)

    feats = list(full["features_used"])
    pdirs = {d: Path(full["input_checks"]["datasets"][d]["prepared_dir"]) for d in (src, tgt)}
    frames = {}
    for d in (src, tgt):
        df = pd.read_parquet(pdirs[d] / "clean.parquet")
        frames[d] = df[feats].assign(_y=(df["Class"].astype(str) != BENIGN).astype(int))
    shift = distribution_shift(frames[src], frames[tgt])
    plot = plot_shift(frames[src], frames[tgt], (src, tgt), out / f"shift_{src}_to_{tgt}.png")

    ablation = []
    for seed in seeds:
        for t in (src, tgt):
            a = full["cells"][f"{src}|{t}"]["seeds"][seed]
            b = reduced["cells"][f"{src}|{t}"]["seeds"][seed]
            ablation.append(
                {
                    "seed": seed,
                    "test": t,
                    "domain": "source" if t == src else "target",
                    **{
                        f"{k}_full": a[k]
                        for k in ("macro_f1", "attack_recall", "false_positive_rate")
                    },
                    **{
                        f"{k}_without_ttl": b[k]
                        for k in ("macro_f1", "attack_recall", "false_positive_rate")
                    },
                    "macro_f1_change": round(b["macro_f1"] - a["macro_f1"], 6),
                }
            )
    paired = {
        dom: {
            "mean_change": round(
                float(np.mean([x["macro_f1_change"] for x in ablation if x["domain"] == dom])), 6
            ),
            "changes": [x["macro_f1_change"] for x in ablation if x["domain"] == dom],
        }
        for dom in ("source", "target")
    }
    report = {
        "label": "EXPLORATORY: chosen after seeing target results; confirmation needs fresh data",
        "source": src,
        "target": tgt,
        "label_mapping_checked": {
            d: full["input_checks"]["datasets"][d]["label_mapping"] for d in (src, tgt)
        },
        "transfer_macro_f1": cell["mean"]["macro_f1"],
        "errors": errors,
        "distribution_shift": shift,
        "plot": str(plot),
        "ablation_without_ttl": {
            "rows": ablation,
            "paired_macro_f1_change": paired,
            "matched": "same rows, seeds, settings and threshold rule; only "
            "MIN_TTL and MAX_TTL removed",
        },
        "what_the_evidence_supports": (
            "A large distribution shift in a feature the model relies on is a possible "
            "explanation, not a cause. Establishing cause needs further controlled comparisons "
            "and confirmation on data that did not shape the question."
        ),
    }
    write_json(out / f"difficult_transfer_{src}_to_{tgt}.json", report)
    (out / f"difficult_transfer_{src}_to_{tgt}.md").write_text(_difficult_md(report))
    return report


def _difficult_md(r: dict[str, Any]) -> str:
    e = r["errors"]
    lines = [
        f"# {r['source']} to {r['target']} ({r['label']})",
        "",
        f"Transfer macro-F1: {r['transfer_macro_f1']['mean']:.4f}. Mean missed attacks "
        f"{e['mean_missed_attacks']:,}, mean false alarms {e['mean_false_alarms']:,}: the "
        f"dominant error is {e['dominant_error']}.",
        "",
        "| Target attack class | Rows | Mean recall |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {c} | {v['rows']} | {v['mean_recall']:.4f} |"
        for c, v in e["missed_by_attack_class"].items()
    ]
    lines += ["", "| Feature | Measure | All rows | BENIGN | ATTACK |", "|---|---|---:|---:|---:|"]
    for f, v in r["distribution_shift"].items():
        if isinstance(v, dict):
            lines.append(f"| {f} | {v['measure']} | {v['all rows']} | {v[BENIGN]} | {v[ATTACK]} |")
    p = r["ablation_without_ttl"]["paired_macro_f1_change"]
    lines += [
        "",
        f"![shift]({Path(r['plot']).name})",
        "",
        f"Without TTL, macro-F1 changes by {p['source']['mean_change']:+.4f} on the source "
        f"test split and {p['target']['mean_change']:+.4f} on the target (mean of paired seeds).",
        "",
        r["what_the_evidence_supports"],
    ]
    return "\n".join(lines) + "\n"

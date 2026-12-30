"""Phase 5, Step 18 for an experiment the language model designed (see discovery_agent.py).

The model describes its change with the parts below; code only checks that the description can be
run, trains it after approval and computes every number. It never picks or edits the idea.

Main test: train on the three networks the model could study, score the network that was hidden
from it. The other three rotations are reported too, but the model had already seen those networks.
Arms: baseline (all features, no change), proposed, each part of the change alone when it has more
than one, and three random feature subsets of the same size when features are selected.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyberlab_verify.discovery import NETWORKS, _now, log
from cyberlab_verify.discovery_run import (
    CAP_PER_CLASS,
    MAX_FITS,
    MAX_SECONDS,
    ResourceLimit,
    _gate,
    _job,
    _m,
    _prepared,
    _split,
    duplicate_share,
    pool,
)
from cyberlab_verify.experiments import binary_metrics, choose_threshold
from cyberlab_verify.reproduce import write_json

SEEDS = (42, 43, 44, 45, 46)
N_RANDOM = 3
OPS = ("ratio", "difference", "product")
CHOICES: dict[str, tuple[str, ...]] = {
    "transform": ("log1p", "rank_per_network", "zscore_per_network"),
    "balance": ("equal_attack_benign",),
    "sources": ("average_of_source_models",),
    "labels": ("attack_families",),
    "threshold": ("half",),
    "model": ("random_forest", "xgboost", "logistic_regression"),
}
CHANGE_HELP = """change: an object with one or more of these parts (leave the others out):
  "keep_features": [names]  or  "drop_features": [names]
  "new_features": [{"name", "op": "ratio"|"difference"|"product", "a": feature, "b": feature}]
  "transform": "log1p" | "rank_per_network" | "zscore_per_network"  (the last two use each
      network's own unlabelled rows, the test network's included)
  "balance": "equal_attack_benign"  (training rows; the baseline keeps each network's own share)
  "sources": "average_of_source_models"  (one model per source; the baseline pools the sources)
  "labels": "attack_families"  (the detector learns each attack family as its own class, and calls a
      row an attack by 1 - chance of benign; the baseline only learns attack or benign)
  "threshold": "half"  (the baseline picks the threshold on source validation rows)
  "model": "random_forest" | "xgboost" | "logistic_regression"  (the baseline is LightGBM)"""


# ----------------------------------------------------------------------------- the description


def check_change(change: Any, feats: list[str]) -> list[str]:
    """Reasons the described change cannot be run; empty when it can."""
    if not isinstance(change, dict) or not change:
        return ["change must be an object with at least one part"]
    known = {"keep_features", "drop_features", "new_features", *CHOICES}
    bad = [f"no part called {k}; the parts are {sorted(known)}" for k in change if k not in known]
    if "keep_features" in change and "drop_features" in change:
        bad.append("use keep_features or drop_features, not both")
    for k in ("keep_features", "drop_features"):
        if k in change:
            v = change[k]
            if not isinstance(v, list) or not v or not all(isinstance(f, str) for f in v):
                bad.append(f"{k} must be a list of feature names")
            elif unknown := [f for f in v if f not in feats]:
                bad.append(f"{k}: not shared features: {unknown}")
            elif len(set(v)) >= len(feats):
                bad.append(f"{k} must leave some features in and some out")
    new = change.get("new_features", [])
    if not isinstance(new, list) or ("new_features" in change and not new):
        bad.append("new_features must be a list")
        new = []
    names = [d.get("name") for d in new if isinstance(d, dict)]
    if len(set(map(str, names))) != len(new):
        bad.append("new_features need different names")
    for d in new:
        if not isinstance(d, dict) or d.get("op") not in OPS:
            bad.append(f"new feature {d}: op must be one of {OPS}")
        elif d.get("a") not in feats or d.get("b") not in feats:
            bad.append(f"new feature {d.get('name')}: a and b must be shared features")
        elif not isinstance(d.get("name"), str) or d["name"] in feats or d["name"][:1] == "_":
            bad.append(f"new feature {d.get('name')}: needs a new name")
    for k, allowed in CHOICES.items():
        if k in change and change[k] not in allowed:
            bad.append(f"{k} must be one of {allowed}")
    if not bad and (n := planned_fits(change)) > MAX_FITS:
        bad.append(f"{n} fits needed, the limit is {MAX_FITS}: use fewer parts")
    return bad


def arms(change: dict[str, Any], feats: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {"baseline": {}, "proposed": change}
    if len(change) > 1:
        out |= {f"only_{k}": {k: v} for k, v in change.items()}
    if {"keep_features", "drop_features"} & set(change):
        k = len(_kept(change, feats))
        rest = {a: b for a, b in change.items() if a not in ("keep_features", "drop_features")}
        for i in range(N_RANDOM):
            pick = np.random.default_rng(i).choice(feats, size=k, replace=False).tolist()
            out[f"random_{i}"] = {**rest, "keep_features": sorted(pick)}
    return out


def planned_fits(change: dict[str, Any]) -> int:
    dummy = [
        *change.get("keep_features", change.get("drop_features", [])),
        "one_more_feature",
    ]
    per = [3 if "sources" in a else 1 for a in arms(change, dummy).values()]
    return sum(per) * len(SEEDS) * len(NETWORKS)


def _kept(change: dict[str, Any], feats: list[str]) -> list[str]:
    if "keep_features" in change:
        return [f for f in feats if f in change["keep_features"]]
    return [f for f in feats if f not in change.get("drop_features", [])]


def apply_change(
    df: pd.DataFrame, change: dict[str, Any], feats: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """One network's rows with the change applied. Labels are never used here."""
    cols = {f: df[f] for f in _kept(change, feats)}
    for d in change.get("new_features", []):
        a, b = df[d["a"]], df[d["b"]]
        cols[d["name"]] = (
            a / (b.abs() + 1.0)
            if d["op"] == "ratio"
            else a - b
            if d["op"] == "difference"
            else a * b
        )
    x = pd.DataFrame(cols)
    t = change.get("transform")
    if t == "log1p":
        x = x.apply(lambda c: np.sign(c) * np.log1p(c.abs()))
    elif t == "rank_per_network":
        x = x.rank(pct=True)
    elif t == "zscore_per_network":
        x = (x - x.mean()) / x.std(ddof=0).replace(0, 1.0)
    names = list(x.columns)
    return x.assign(_class=df["_class"], _y=df["_y"]), names


def _target(df: pd.DataFrame, change: dict[str, Any]) -> np.ndarray:
    """0 is benign. The networks spell families differently (DoS, dos), so case is ignored."""
    if "labels" not in change:
        return df["_y"].to_numpy()
    families = df["_class"].str.casefold().where(df["_y"] == 1)
    return pd.factorize(families, sort=True)[0] + 1


def _balanced(df: pd.DataFrame) -> pd.DataFrame:
    n = int(df["_y"].value_counts().min())
    return pd.concat([g.sample(n, random_state=0) for _, g in df.groupby("_y")])


# ----------------------------------------------------------------------------- Step 18


def _set_aside(out: Path, version: int, reason: str) -> str:
    """Make room for one more start of an approved run that was stopped before it had a result.

    The broker runs a job once, so the new start is a new job behind the same approval gate."""
    done = out / f"ai_v{version}"
    if (done / "results.json").exists():
        raise ValueError(f"protocol v{version} already has a result; it cannot be run again")
    if not done.exists():
        raise ValueError(f"protocol v{version} was never started; run it without --restart")
    n = len(list(out.glob(f"ai_v{version}_stopped*"))) + 1
    done.rename(out / f"ai_v{version}_stopped{n}")
    log(out, "18", "researcher", "command line", f"v{version} started again: {reason}")
    return f"ai-designed-start{n + 1}"


def run(out: Path, version: int, datasets_root: Path, restart: str | None = None) -> dict[str, Any]:
    from cyberlab_tabular.templates import DEFAULT_PARAMS, TEMPLATES

    proto = json.loads((out / f"protocol_v{version}.json").read_text())
    body = proto["body"]
    if "ai_change" not in body:
        raise ValueError(f"protocol v{version} was not written by `investigate`")
    name = _set_aside(out, version, restart) if restart else "ai-designed"
    gate = _gate(out, version, name)
    _job(out, gate["job_id"], "running")
    link = {"protocol_version": version, "protocol_sha256": proto["sha256"], "job": gate["job_id"]}
    res_dir = out / f"ai_v{version}"
    (res_dir / "predictions").mkdir(parents=True, exist_ok=True)
    log(out, "18", "code", "ai_experiment.run", f"protocol v{version} accepted by broker", **link)

    report: dict[str, Any] = {
        **link,
        "started": _now(),
        "hidden": body["hidden_network"],
        "min_gain": body["min_gain"],
        "fits": 0,
        "stopped": None,
    }
    cells: dict[str, Any] = {}
    t0 = time.monotonic()
    state, why = "failed", "error during the run"
    try:
        pdirs, feats = _prepared(datasets_root)
        data = {
            w: {d: _split(p, w, feats) for d, p in pdirs.items()} for w in ("train", "val", "test")
        }
        todo = arms(body["ai_change"], feats)
        write_json(res_dir / "arms.json", todo)
        hidden_first = [
            body["hidden_network"],
            *(n for n in NETWORKS if n != body["hidden_network"]),
        ]
        for h in hidden_first:
            src = [n for n in NETWORKS if n != h]
            share = data["test"][h]["_y"].mean()
            cells[h] = {
                "constant_macro_f1": round(max(share / (1 + share), (1 - share) / (2 - share)), 4),
                "arms": {},
            }
            for arm, change in todo.items():
                tr = {d: apply_change(data["train"][d], change, feats)[0] for d in src}
                va = {d: apply_change(data["val"][d], change, feats)[0] for d in src}
                te, cols = apply_change(data["test"][h], change, feats)
                groups = [[d] for d in src] if "sources" in change else [src]
                fit_on = [pool([tr[d] for d in g]) for g in groups]
                if "balance" in change:
                    fit_on = [_balanced(f) for f in fit_on]
                val = pool([va[d] for d in src])
                name = change.get("model", "lightgbm")
                cell: dict[str, Any] = {
                    "features": cols,
                    "duplicate_share": duplicate_share(pd.concat(fit_on), te, cols),
                    "seeds": {},
                }
                cells[h]["arms"][arm] = cell
                for seed in SEEDS:
                    pv, pt = np.zeros(len(val)), np.zeros(len(te))
                    for f in fit_on:
                        if report["fits"] >= MAX_FITS or time.monotonic() - t0 > MAX_SECONDS:
                            hours = (time.monotonic() - t0) / 3600
                            raise ResourceLimit(f"{report['fits']} fits, {hours:.2f} h")
                        m = TEMPLATES[name](dict(DEFAULT_PARAMS[name]), seed, False)
                        m.fit(f[cols].to_numpy(), _target(f, change))
                        report["fits"] += 1
                        pv += (1 - m.predict_proba(val[cols].to_numpy())[:, 0]) / len(fit_on)
                        pt += (1 - m.predict_proba(te[cols].to_numpy())[:, 0]) / len(fit_on)
                    thr = (
                        0.5 if "threshold" in change else choose_threshold(val["_y"].to_numpy(), pv)
                    )
                    y, pred = te["_y"].to_numpy(), (pt >= thr).astype(int)
                    fam = pd.Series(pred[y == 1]).groupby(te["_class"].to_numpy()[y == 1]).mean()
                    f_out = res_dir / "predictions" / f"{h}__{arm}__s{seed}.csv.gz"
                    pd.DataFrame(
                        {
                            "y_class": te["_class"],
                            "y_true": y,
                            "p_attack": pt.round(6),
                            "y_pred": pred,
                        }
                    ).to_csv(f_out, index=False)
                    cell["seeds"][seed] = {
                        **binary_metrics(y, pred),
                        "auc": round(float(roc_auc_score(y, pt)), 6),
                        "threshold": round(float(thr), 6),
                        "family_recall": fam.round(4).to_dict(),
                        "predictions": str(f_out),
                    }
        state, why = "succeeded", ""
    except ResourceLimit as exc:
        report["stopped"] = why = f"resource limit reached: {exc}"
        log(out, "20.2", "code", "ai_experiment.run", f"stopped automatically: {exc}")
    finally:
        _job(out, gate["job_id"], state, why or None)
    report.update(cells=cells, seeds=SEEDS, cap_per_class=CAP_PER_CLASS, finished=_now())
    report["outcome"] = outcome(report)
    write_json(res_dir / "results.json", report)
    (res_dir / "results.md").write_text(results_md(report))
    log(
        out, "19", "code", "ai_experiment.run", f"outcome: {report['outcome']['label']}",
        reason=report["outcome"]["reason"],
    )  # fmt: skip
    return report


# ----------------------------------------------------------------------------- Step 19


def _paired(arms_: dict[str, Any], a: str, b: str) -> list[float]:
    sa, sb = arms_[a]["seeds"], arms_[b]["seeds"]
    return [sa[s]["macro_f1"] - sb[s]["macro_f1"] for s in sa if s in sb]


def table(report: dict[str, Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for h, c in report["cells"].items():
        a = c["arms"]
        if any(len(x["seeds"]) < len(SEEDS) for x in a.values()) or "proposed" not in a:
            continue
        ch = _paired(a, "proposed", "baseline")
        rows[h] = {
            "hidden_from_model": h == report["hidden"],
            "constant_macro_f1": c["constant_macro_f1"],
            "change_mean": round(float(np.mean(ch)), 4),
            "change_per_seed": [round(x, 4) for x in ch],
            "arms": {
                k: {
                    m: round(_m(x, m)[0], 4)
                    for m in ("macro_f1", "auc", "attack_recall", "false_positive_rate")
                }
                | {"seed_sd": round(_m(x, "macro_f1")[1], 4), "duplicates": x["duplicate_share"]}
                for k, x in a.items()
            },
        }
    return rows


def outcome(report: dict[str, Any]) -> dict[str, Any]:
    """The rule written in the protocol, applied to the hidden network."""
    rows = table(report)
    h = rows.get(report["hidden"])
    # the main test is complete only when every planned arm finished on the hidden network
    if h is None or report["stopped"]:
        reason = report["stopped"] or "the hidden network has no complete result"
        return {"label": "inconclusive", "reason": reason, "per_network": rows}
    ups = sum(x > 0 for x in h["change_per_seed"])
    rnd = [v["macro_f1"] for k, v in h["arms"].items() if k.startswith("random_")]
    mine = h["arms"]["proposed"]["macro_f1"]
    beats = all(mine > r for r in rnd)
    if h["change_mean"] <= 0:
        label = "negative"
    elif h["change_mean"] >= report["min_gain"] and ups >= len(SEEDS) - 1 and beats:
        label = "positive"
    else:
        label = "inconclusive"
    return {
        "label": label,
        "reason": f"hidden network: macro-F1 change {h['change_mean']} (needed "
        f"{report['min_gain']}), up in {ups} of {len(h['change_per_seed'])} seeds"
        + (f", above {sum(mine > r for r in rnd)} of {len(rnd)} random subsets" if rnd else ""),
        "better_than_always_one_answer": mine > h["constant_macro_f1"],
        "other_networks_worse": [
            n for n, r in rows.items() if n != report["hidden"] and r["change_mean"] < 0
        ],
        "per_network": rows,
    }


def results_md(r: dict[str, Any]) -> str:
    o = r["outcome"]
    lines = [
        f"# Result of the model's experiment (protocol v{r['protocol_version']})",
        "",
        f"**Outcome: {o['label']}.** {o['reason']}. Fits: {r['fits']}.",
        "",
        "Exploratory. The main test is the network hidden from the model; it had seen the others. "
        "Seeds measure training variability, not independent networks.",
    ]
    for h, x in o["per_network"].items():
        tag = "hidden, main test" if x["hidden_from_model"] else "seen by the model"
        lines += [
            "",
            f"## {h} ({tag})",
            "",
            f"Always giving one answer scores {x['constant_macro_f1']}. Change per seed: "
            f"{x['change_per_seed']}.",
            "",
            "| Arm | Macro-F1 (seed SD) | AUC | Attack recall | False-positive rate | "
            "Test rows also in training |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {k} | {v['macro_f1']} ({v['seed_sd']}) | {v['auc']} | {v['attack_recall']} | "
            f"{v['false_positive_rate']} | {v['duplicates']} |"
            for k, v in x["arms"].items()
        ]
    return "\n".join(lines) + "\n"

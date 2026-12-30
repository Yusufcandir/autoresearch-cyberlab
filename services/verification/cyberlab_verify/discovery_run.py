"""Phase 5, Steps 18-20: the approved H1 experiment, the decision and the research record.

`run` refuses to start unless the platform broker accepts the protocol (gate A approval of
exactly that version and hash). It then follows protocol v1 as written:

Stage 1 (no training): per held-out network, each feature's direction is the single-feature AUC
    for attack vs benign inside one network's training split (never pooled). "Agreed" features
    point the same way in all three sources. Their share whose direction holds on the held-out
    test split is compared with the base rate: the share of all features whose held-out
    direction matches the sources' majority direction. Stop, train nothing, if the agreed share
    is not at least 10 points above the base rate in at least 3 of 4 networks.
Stage 2: LightGBM (platform defaults, no tuning) on the three sources pooled with equal rows
    per source; 14 arms (all features, agreed, top-k mean importance, top-k importance
    stability, 10 random k-subsets) x seeds 42-46; threshold on the pooled source validation
    split; the held-out network only scores. Stops at 280 fits or 6 hours.

`decide_outcome` (Step 19) applies the protocol's interpretation rules in code; `record`
(Step 20) writes the research record and one recommendation tied to the evidence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyberlab_verify.discovery import NETWORKS, _lab, _now, log
from cyberlab_verify.experiments import BENIGN, binary_metrics, choose_threshold
from cyberlab_verify.reproduce import write_json

SEEDS = (42, 43, 44, 45, 46)
N_RANDOM = 10
MAX_FITS, MAX_SECONDS = 280, 6 * 3600
CAP_PER_CLASS = 50_000
DROP = ("DNS_QUERY_ID",)


class ResourceLimit(RuntimeError):
    pass


# ----------------------------------------------------------------------------- data


def _prepared(datasets_root: Path) -> tuple[dict[str, Path], list[str]]:
    from cyberlab_verify.experiments import check_inputs

    checks = check_inputs([n.replace("-", "_") for n in NETWORKS], datasets_root)
    pdirs = {d: Path(i["prepared_dir"]) for d, i in checks["datasets"].items()}
    return pdirs, [c for c in checks["shared_features"] if c not in DROP]


def _split(pdir: Path, which: str, feats: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(pdir / "clean.parquet")
    df = df[df["split"] == which]
    out = df[feats].astype(float).reset_index(drop=True)
    out["_class"] = df["Class"].astype(str).to_numpy()
    out["_y"] = (out["_class"] != BENIGN).astype(int)
    return out


def _sample_by(df: pd.DataFrame, col: str, n_of: Any, seed: int) -> pd.DataFrame:
    idx: list[int] = []
    for key, g in df.groupby(col):
        idx += list(g.sample(n_of(key, len(g)), random_state=seed).index)
    return df.loc[sorted(idx)].reset_index(drop=True)


def pool(frames: list[pd.DataFrame], seed: int = 0) -> pd.DataFrame:
    """Equal rows per source: cap each class, then sample every source down to the smallest,
    stratified by attack/benign so each source keeps its own attack share."""
    capped = [_sample_by(f, "_class", lambda _k, n: min(n, CAP_PER_CLASS), seed) for f in frames]
    n = min(len(f) for f in capped)
    out = [_sample_by(f, "_y", lambda _k, m, s=n / len(f): int(round(m * s)), seed) for f in capped]
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- Stage 1


def directions(frame: pd.DataFrame, feats: list[str]) -> pd.Series:
    """Single-feature AUC for attack vs benign; 0.5 exactly (constant feature) has no direction."""
    y = frame["_y"].to_numpy()
    return pd.Series({c: float(roc_auc_score(y, frame[c])) for c in feats})


def _sign(a: Any) -> Any:
    return np.sign(a - 0.5)


def stage1(train_auc: pd.DataFrame, test_auc: pd.DataFrame) -> dict[str, Any]:
    """train_auc / test_auc: features x networks. Returns per held-out network the agreed
    features, their hold rate and the base rate, and whether the stopping rule fires."""
    per: dict[str, Any] = {}
    for h in train_auc.columns:
        src = [n for n in train_auc.columns if n != h]
        s = _sign(train_auc[src])
        agreed_mask = (s.abs().sum(axis=1) == len(src)) & (s.nunique(axis=1) == 1)
        agreed = list(s.index[agreed_mask])
        majority = np.sign(s.sum(axis=1))
        tgt = _sign(test_auc[h])
        has_dir = (majority != 0) & (tgt != 0)
        base = float((majority[has_dir] == tgt[has_dir]).mean())
        held = [f for f in agreed if tgt[f] == s.loc[f, src[0]]]
        rate = len(held) / len(agreed) if agreed else 0.0
        per[h] = {
            "sources": src,
            "agreed_features": agreed,
            "k": len(agreed),
            "agreed_hold_rate": round(rate, 4),
            "base_rate": round(base, 4),
            "difference_points": round(100 * (rate - base), 1),
            "passes": bool(agreed and rate - base >= 0.10),
            "reversed_agreed": sorted(set(agreed) - set(held)),
        }
    passing = sum(v["passes"] for v in per.values())
    return {
        "per_network": per,
        "networks_passing": passing,
        "stop": passing < 3,
        "rule": "stop unless the agreed share beats the base rate by >= 10 points in >= 3 of 4",
    }


# ----------------------------------------------------------------------------- arms


def source_importance(package: Path, src: list[str], feats: list[str]) -> pd.DataFrame:
    """Gain importance from the study's own source-only LightGBM fits (seeds 42-46, saved in
    the frozen package), so no extra fits are needed. Normalised per run; features outside the
    saved top list count as 0 (shortcut: the package keeps only the top 20, enough to rank the
    leaders; a full list would need refitting, outside the approved fit budget)."""
    cols = {}
    for d in src:
        runs = []
        for seed in SEEDS:
            f = package / "runs" / f"p2-lightgbm-s{seed}@xfer-{d}" / "model_info.json"
            imp = json.loads(f.read_text())["feature_importance"]
            v = pd.Series({c: float(imp.get(c, 0.0)) for c in feats})
            runs.append(v / v.sum() if v.sum() else v)
        cols[d] = pd.concat(runs, axis=1).mean(axis=1)
    return pd.DataFrame(cols)


def arms(agreed: list[str], imp: pd.DataFrame, feats: list[str]) -> dict[str, list[str]]:
    k = len(agreed)
    ranks = imp.rank(ascending=False)
    # features no source model used would tie as "perfectly stable"; they go last
    unused = (imp == 0).all(axis=1)
    stability = (ranks.std(axis=1) + unused * 1e6).sort_values(kind="stable")
    out = {
        "all": list(feats),
        "agreed": list(agreed),
        "importance": list(imp.mean(axis=1).sort_values(ascending=False, kind="stable").index[:k]),
        "stability": list(stability.index[:k]),
    }
    for i in range(N_RANDOM):
        rng = np.random.default_rng(i)
        out[f"random_{i}"] = sorted(rng.choice(feats, size=k, replace=False).tolist())
    return out


def duplicate_share(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> float:
    """Share of held-out test rows whose selected-feature vector also occurs in training."""
    seen = set(pd.util.hash_pandas_object(train[feats], index=False))
    h = pd.util.hash_pandas_object(test[feats], index=False)
    return round(float(h.isin(seen).mean()), 4)


# ----------------------------------------------------------------------------- Step 18


def _gate(out: Path, version: int, experiment_id: str = "h1-direction-agreement") -> dict[str, Any]:
    from cyberlab_verify.discovery import launch

    res = launch(out, version, experiment_id)
    if res["state"] != "queued":
        raise PermissionError(f"protocol v{version} cannot run: {res['gate']}")
    return res


def _job(out: Path, job_id: str, state: str, reason: str | None = None) -> None:
    from cyberlab_common.db import JobRecord

    db, _, _, _ = _lab(out)
    with db.session() as s:
        job = s.get(JobRecord, job_id)
        job.state, job.failure_reason = state, reason


def run(out: Path, version: int, datasets_root: Path, package: Path) -> dict[str, Any]:
    proto = json.loads((out / f"protocol_v{version}.json").read_text())
    gate = _gate(out, version)
    _job(out, gate["job_id"], "running")
    link = {"protocol_version": version, "protocol_sha256": proto["sha256"], "job": gate["job_id"]}
    res_dir = out / f"h1_v{version}"
    res_dir.mkdir(parents=True, exist_ok=True)
    log(out, "18", "code", "discovery.run", f"protocol v{version} accepted by broker", **link)

    pdirs, feats = _prepared(datasets_root)
    train = {d: _split(p, "train", feats) for d, p in pdirs.items()}
    val = {d: _split(p, "val", feats) for d, p in pdirs.items()}
    test = {d: _split(p, "test", feats) for d, p in pdirs.items()}
    train_auc = pd.DataFrame({d: directions(f, feats) for d, f in train.items()})
    test_auc = pd.DataFrame({d: directions(f, feats) for d, f in test.items()})
    s1 = stage1(train_auc, test_auc)
    write_json(res_dir / "stage1.json", {**link, **s1})
    train_auc.add_suffix("_train").join(test_auc.add_suffix("_test")).to_csv(
        res_dir / "directions.csv"
    )
    log(
        out,
        "18",
        "code",
        "discovery.run",
        f"Stage 1: {s1['networks_passing']} of 4 networks pass; stop={s1['stop']}",
    )
    report: dict[str, Any] = {**link, "started": _now(), "stage1": s1, "fits": 0}
    if s1["stop"]:
        report.update(stopped="stage 1 stopping rule", cells={})
        _job(out, gate["job_id"], "succeeded", "stopped by the approved Stage 1 rule")
        return _finish(out, res_dir, report)

    from cyberlab_tabular.templates import DEFAULT_PARAMS, TEMPLATES

    params = dict(DEFAULT_PARAMS["lightgbm"])
    t0 = time.monotonic()
    cells: dict[str, Any] = {}
    try:
        for h in NETWORKS:
            src = s1["per_network"][h]["sources"]
            if not s1["per_network"][h]["agreed_features"]:
                cells[h] = {"skipped": "no feature agrees in all three sources"}
                continue
            tr, va = pool([train[d] for d in src]), pool([val[d] for d in src])
            sel = arms(
                s1["per_network"][h]["agreed_features"],
                source_importance(package, src, feats),
                feats,
            )
            write_json(res_dir / f"arms_{h}.json", sel)
            for arm, fs in sel.items():
                dup = duplicate_share(tr, test[h], fs)
                for seed in SEEDS:
                    if report["fits"] >= MAX_FITS or time.monotonic() - t0 > MAX_SECONDS:
                        raise ResourceLimit(
                            f"{report['fits']} fits, {(time.monotonic() - t0) / 3600:.2f} h"
                        )
                    model = TEMPLATES["lightgbm"](params, seed, False)
                    model.fit(tr[fs].to_numpy(), tr["_y"].to_numpy())
                    report["fits"] += 1
                    thr = choose_threshold(
                        va["_y"].to_numpy(), model.predict_proba(va[fs].to_numpy())[:, 1]
                    )
                    p = model.predict_proba(test[h][fs].to_numpy())[:, 1]
                    pred = (p >= thr).astype(int)
                    y = test[h]["_y"].to_numpy()
                    fam = (
                        pd.DataFrame({"c": test[h]["_class"], "y": y, "p": pred})
                        .query("y == 1")
                        .groupby("c")["p"]
                        .mean()
                        .round(4)
                        .to_dict()
                    )
                    f = res_dir / "predictions" / f"{h}__{arm}__s{seed}.csv.gz"
                    f.parent.mkdir(exist_ok=True)
                    pd.DataFrame(
                        {
                            "y_class": test[h]["_class"],
                            "y_true": y,
                            "p_attack": p.round(6),
                            "y_pred": pred,
                        }
                    ).to_csv(f, index=False)
                    cells.setdefault(h, {}).setdefault(
                        arm, {"features": fs, "duplicate_share": dup, "seeds": {}}
                    )
                    cells[h][arm]["seeds"][seed] = {
                        **binary_metrics(y, pred),
                        "auc": round(float(roc_auc_score(y, p)), 6),
                        "threshold": round(thr, 6),
                        "family_recall": fam,
                        "predictions": str(f),
                    }
        report["stopped"] = None
        _job(out, gate["job_id"], "succeeded")
    except ResourceLimit as exc:
        report["stopped"] = f"resource limit reached: {exc}"
        _job(out, gate["job_id"], "failed", report["stopped"])
        log(out, "20.2", "code", "discovery.run", f"stopped automatically: {exc}")
    report.update(
        cells=cells,
        config={
            "params": params,
            "seeds": SEEDS,
            "cap": CAP_PER_CLASS,
            "dropped": DROP,
            "pooling": "equal rows per source",
        },
    )
    return _finish(out, res_dir, report)


def _finish(out: Path, res_dir: Path, report: dict[str, Any]) -> dict[str, Any]:
    report["finished"] = _now()
    report["outcome"] = decide_outcome(report)
    write_json(res_dir / "h1_results.json", report)
    (res_dir / "h1_results.md").write_text(results_md(report))
    log(
        out,
        "19",
        "code",
        "discovery.run",
        f"outcome: {report['outcome']['label']}",
        reason=report["outcome"]["reason"],
    )
    return report


# ----------------------------------------------------------------------------- Step 19


def _m(cell: dict[str, Any], key: str) -> tuple[float, float]:
    v = [s[key] for s in cell["seeds"].values() if s[key] is not None]
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def summary(report: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for h, c in report["cells"].items():
        if "agreed" not in c or "all" not in c:
            continue  # skipped network: counts as not meeting any rule below
        paired = [
            c["agreed"]["seeds"][s]["macro_f1"] - c["all"]["seeds"][s]["macro_f1"]
            for s in c["agreed"]["seeds"]
            if s in c["all"]["seeds"]
        ]
        ag = _m(c["agreed"], "macro_f1")[0]
        rnd = [_m(v, "macro_f1")[0] for k, v in c.items() if k.startswith("random_")]
        rows[h] = {
            "paired_change_mean": round(float(np.mean(paired)), 4),
            "paired_change_seed_sd": round(float(np.std(paired, ddof=1)), 4)
            if len(paired) > 1
            else None,
            **{
                f"{a}_{k}": round(_m(c[a], k)[0], 4)
                for a in ("all", "agreed")
                for k in ("macro_f1", "auc", "false_positive_rate", "attack_recall")
                if a in c
            },
            "importance_macro_f1": round(_m(c["importance"], "macro_f1")[0], 4)
            if "importance" in c
            else None,
            "stability_macro_f1": round(_m(c["stability"], "macro_f1")[0], 4)
            if "stability" in c
            else None,
            "random_beaten": sum(ag > r for r in rnd),
            "random_count": len(rnd),
            "duplicate_share_all": c["all"]["duplicate_share"],
            "duplicate_share_agreed": c["agreed"]["duplicate_share"],
            "worse": bool(np.mean(paired) < 0),
        }
    return rows


def decide_outcome(report: dict[str, Any]) -> dict[str, Any]:
    """The protocol's interpretation rules, applied in code."""
    if report["stage1"]["stop"]:
        return {
            "label": "negative",
            "reason": f"Stage 1 stopping rule: only {report['stage1']['networks_passing']} "
            "of 4 networks pass",
        }
    rows = summary(report)
    if report.get("stopped"):
        return {
            "label": "inconclusive",
            "reason": f"{report.get('stopped') or 'missing networks'}; "
            f"{len(rows)} networks complete",
            "per_network": rows,
        }
    wins = [
        h
        for h, r in rows.items()
        if r["paired_change_mean"] >= 0.02
        and r["agreed_macro_f1"] > max(r["importance_macro_f1"], r["stability_macro_f1"])
        and r["random_beaten"] >= 9
    ]
    above = [h for h, r in rows.items() if r["paired_change_mean"] > 0]
    much_worse = [h for h, r in rows.items() if r["paired_change_mean"] < -0.02]
    if len(wins) >= 3 and not much_worse:
        label = "positive"
    elif len(above) < 3:
        label = "negative"
    else:
        label = "inconclusive"
    return {
        "label": label,
        "networks_meeting_positive_rule": wins,
        "networks_above_all_features": above,
        "networks_worse_by_over_0.02": much_worse,
        "reason": f"{len(wins)} of 4 networks meet the positive rule; {len(above)} above all "
        f"features; {len(much_worse)} worse by more than 0.02",
        "per_network": rows,
    }


def results_md(r: dict[str, Any]) -> str:
    s1 = r["stage1"]
    lines = [
        f"# H1 results (protocol v{r['protocol_version']}, {r['protocol_sha256'][:12]})",
        "",
        "EXPLORATORY: all four networks shaped this project; confirmation on an untouched "
        "dataset is pending.",
        "",
        "## Stage 1 (no training)",
        "",
        "| Held-out | k agreed | Agreed hold rate | Base rate | Difference (points) | Passes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for h, v in s1["per_network"].items():
        lines.append(
            f"| {h} | {v['k']} | {v['agreed_hold_rate']} | {v['base_rate']} | "
            f"{v['difference_points']} | {v['passes']} |"
        )
    lines += ["", f"{s1['networks_passing']} of 4 pass. Stop: {s1['stop']}.", ""]
    o = r["outcome"]
    if o.get("per_network"):
        lines += [
            "## Stage 2 (mean over seeds; seed SD of the paired change shown separately)",
            "",
            "| Held-out | All | Agreed | Paired change (SD) | Importance | Stability | "
            "Random beaten | FPR all/agreed | Recall all/agreed | AUC all/agreed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for h, x in o["per_network"].items():
            flag = " **worse**" if x["worse"] else ""
            lines.append(
                f"| {h} | {x['all_macro_f1']} | {x['agreed_macro_f1']} | "
                f"{x['paired_change_mean']} ({x['paired_change_seed_sd']}){flag} | "
                f"{x['importance_macro_f1']} | {x['stability_macro_f1']} | "
                f"{x['random_beaten']}/{x['random_count']} | {x['all_false_positive_rate']}/"
                f"{x['agreed_false_positive_rate']} | {x['all_attack_recall']}/"
                f"{x['agreed_attack_recall']} | {x['all_auc']}/{x['agreed_auc']} |"
            )
        lines.append("")
    lines += [
        f"**Outcome: {o['label']}.** {o['reason']}. Fits: {r['fits']}. "
        f"Stopped: {r.get('stopped') or 'no'}.",
        "",
        "The unit for statements about networks is the network (n = 4). Seeds measure "
        "training variability only, not independent networks.",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- Step 20


def recommend(report: dict[str, Any]) -> dict[str, str]:
    o = report["outcome"]["label"]
    if report.get("stopped", "") and "resource" in str(report.get("stopped")):
        return {"action": "stop", "reason": "the approved resource limit was reached"}
    if o == "negative":
        return {
            "action": "stop",
            "reason": "the approved test came out negative; keep the "
            "result and do not change the protocol to chase a better one",
        }
    if o == "positive":
        return {
            "action": "suggest independent confirmation",
            "reason": "exploratory positive "
            "on 4 networks that shaped the question; freeze the method and test on an "
            "untouched dataset",
        }
    return {
        "action": "request a new test",
        "reason": "inconclusive under the approved rules; "
        "the missing evidence is named in the outcome and a new test needs a fresh decision",
    }


def record(out: Path, version: int) -> dict[str, Any]:
    r = json.loads((out / f"h1_v{version}" / "h1_results.json").read_text())
    tr = json.loads((out / "trigger.json").read_text())
    ex = json.loads((out / "explanations.json").read_text())
    rows = [json.loads(x) for x in (out / "research_log.jsonl").read_text().splitlines()]
    rec = recommend(r)
    doc = {
        "original_observation": {
            k: tr["trigger"][k]
            for k in (
                "source",
                "target",
                "original_observed_macro_f1",
                "rerun_observed_macro_f1",
                "expected_range_macro_f1",
            )
        },
        "explanations_considered": ex["code_verdicts"],
        "llm_disagreements": (ex.get("llm") or {}).get("disagrees"),
        "approved_action": f"protocol v{version} ({r['protocol_sha256'][:12]})",
        "observed_outcome": r["outcome"],
        "revised_conclusion": rec["reason"],
        "remaining_uncertainty": "four networks only, all of which shaped the question; "
        "confirmation on an untouched dataset is pending",
        "failed_or_stopped_runs": r.get("stopped"),
        "recommendation": rec,
        "decisions_by_actor": {
            a: [f"{x['step']}: {x['summary']}" for x in rows if x["actor"] == a]
            for a in ("code", "llm", "researcher")
        },
    }
    write_json(out / "research_record.json", doc)
    log(
        out,
        "20.2",
        "code",
        "discovery.record",
        f"recommendation: {rec['action']}",
        reason=rec["reason"],
    )
    return doc

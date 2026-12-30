"""Phase 5, Steps 15-17: a supervised discovery loop on one surprising transfer result.

Step 15 `trigger`   freezes an alert rule, records the trigger (run IDs, expected range, observed
                    value, affected classes, prediction files) and runs five integrity checks.
Step 16 `explain`   computes the evidence for and against each explanation in code, then asks the
                    local model (never a paid one) for competing explanations; every number the
                    model cites is checked against the evidence and code verdicts are kept apart.
Step 17 `protocol`  writes a one-page protocol, registers it at approval gate A in a separate
        `decide`    database under --out, records the researcher's decision, and `launch` submits
        `launch`    through the platform's broker, which refuses any protocol without approval.

Every step appends to `research_log.jsonl` with who decided: code, the language model or the
researcher. Nothing here trains a model or changes the study's results.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyberlab_verify.experiments import BENIGN
from cyberlab_verify.reproduce import write_json

SOURCE, TARGET = "nf-unsw-nb15-v2", "nf-ton-iot-v2"
TTL = ("MIN_TTL", "MAX_TTL")

# Written before any new case is evaluated; `trigger` refuses to change a frozen rule.
ALERT_RULE: dict[str, Any] = {
    "name": "transfer-pause-v1",
    "applies_to": "binary transfer cells (source != target), mean over training seeds",
    "pause_if_any": {
        "auc_at_most": 0.5,
        "macro_f1_below_constant_predictor": True,
        "mcc_at_most": 0.0,
        "seed_sd_macro_f1_above": 0.05,
    },
    "why": "AUC <= 0.5 ranks attacks no better than chance whatever the threshold; below the "
    "constant predictor or MCC <= 0 means the model adds nothing; a large seed SD means one "
    "number does not describe the result.",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def log(out: Path, step: str, actor: str, who: str, summary: str, **extra: Any) -> None:
    """Append-only research log; actor is code, llm or researcher."""
    assert actor in {"code", "llm", "researcher"}, actor
    out.mkdir(parents=True, exist_ok=True)
    row = {"ts": _now(), "step": step, "actor": actor, "who": who, "summary": summary, **extra}
    with (out / "research_log.jsonl").open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


# ----------------------------------------------------------------------------- helpers


def _pred_file(phase3: Path, recorded: str) -> Path:
    p = Path(recorded)
    if p.exists():
        return p
    # reports name server paths; the returned package keeps the same layout under phase3
    return phase3 / "predictions" / p.parent.name / p.name


def _cell(phase3: Path, label: str, src: str, tgt: str) -> dict[str, Any]:
    cell: dict[str, Any] = json.loads((phase3 / f"{label}.json").read_text())["cells"][
        f"{src}|{tgt}"
    ]
    return cell


def _rates(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    tpr = float(((y == 1) & (pred == 1)).sum() / max(1, (y == 1).sum()))
    fpr = float(((y == 0) & (pred == 1)).sum() / max(1, (y == 0).sum()))
    return tpr, fpr


def macro_f1_at(tpr: float, fpr: float, prevalence: float) -> float:
    """Macro-F1 the same TPR and FPR would give at another attack share (expected counts)."""
    tp, fn = prevalence * tpr, prevalence * (1 - tpr)
    fp, tn = (1 - prevalence) * fpr, (1 - prevalence) * (1 - fpr)
    f_att = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f_ben = 2 * tn / (2 * tn + fn + fp) if tn else 0.0
    return (f_att + f_ben) / 2


def by_hand_macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return macro_f1_at(*_rates(y, pred), float(np.mean(y)))


def _seed_rows(phase3: Path, cell: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for seed, s in sorted(cell["seeds"].items()):
        f = pd.read_csv(_pred_file(phase3, s["predictions"]))
        y, pred = f.y_true.to_numpy(), f.y_pred.to_numpy()
        tpr, fpr = _rates(y, pred)
        rows.append(
            {
                "seed": int(seed),
                "threshold": s.get("threshold"),
                "auc": round(float(roc_auc_score(y, f.p_attack)), 4) if 0 < y.mean() < 1 else None,
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "macro_f1": s["macro_f1"],
                "macro_f1_by_hand": round(by_hand_macro_f1(y, pred), 6),
                "mcc": s["mcc"],
                "attack_share": round(float(y.mean()), 4),
                "file": str(_pred_file(phase3, s["predictions"])),
                "file_sha256": hashlib.sha256(
                    _pred_file(phase3, s["predictions"]).read_bytes()
                ).hexdigest(),
                "_frame": f,
            }
        )
    return rows


def _public(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    v = [r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(v)), 4) if v else None


def evaluate_alert(rows: list[dict[str, Any]], constant_macro_f1: float) -> list[str]:
    r = ALERT_RULE["pause_if_any"]
    mf1 = [x["macro_f1"] for x in rows]
    auc, mcc = _mean(rows, "auc"), _mean(rows, "mcc")
    reasons = []
    if auc is not None and auc <= r["auc_at_most"]:
        reasons.append(f"mean AUC {auc} <= {r['auc_at_most']}")
    if np.mean(mf1) < constant_macro_f1:
        reasons.append(f"mean macro-F1 {np.mean(mf1):.4f} below constant {constant_macro_f1:.4f}")
    if mcc is not None and mcc <= r["mcc_at_most"]:
        reasons.append(f"mean MCC {mcc} <= {r['mcc_at_most']}")
    if len(mf1) > 1 and float(np.std(mf1, ddof=1)) > r["seed_sd_macro_f1_above"]:
        reasons.append(f"seed SD of macro-F1 {np.std(mf1, ddof=1):.4f} > 0.05")
    return reasons


def freeze_alert_rule(out: Path) -> dict[str, Any]:
    f = out / "alert_rule.json"
    if f.exists():
        frozen: dict[str, Any] = json.loads(f.read_text())
        if frozen["sha256"] != _sha(ALERT_RULE):
            raise RuntimeError(
                "the alert rule in the code differs from the frozen one; a new rule needs a new "
                "--out folder and a fresh decision"
            )
        return frozen
    frozen = {"rule": ALERT_RULE, "sha256": _sha(ALERT_RULE), "frozen_at": _now()}
    write_json(f, frozen)
    log(out, "15.1", "code", "discovery.trigger", "alert rule frozen", sha256=frozen["sha256"])
    return frozen


def unit_flags(summary: dict[str, dict[str, Any]], fold: float = 1000.0) -> list[str]:
    """Features whose median differs more than `fold` times between the datasets given (the
    trigger's pair only: a flag between two other networks says nothing about this result)."""
    flags = []
    for c in next(iter(summary.values())):
        meds = {d: s[c]["median"] for d, s in summary.items() if c in s and s[c]["median"] > 0}
        if len(meds) > 1 and max(meds.values()) / min(meds.values()) > fold:
            flags.append(f"{c}: medians {meds}")
    return flags


def _data_checks(datasets_root: Path, src: str, tgt: str) -> dict[str, Any]:
    from cyberlab_verify.experiments import check_inputs

    ids = [s.replace("-", "_") for s in (src, tgt)]
    checks = check_inputs(ids, datasets_root)
    missing = {}
    for d, info in checks["datasets"].items():
        df = pd.read_parquet(Path(info["prepared_dir"]) / "clean.parquet")
        num = df[checks["shared_features"]].apply(pd.to_numeric, errors="coerce")
        missing[d] = {
            "nan": int(num.isna().sum().sum()),
            "inf": int(np.isinf(num.to_numpy(dtype=float)).sum()),
        }
    return {**checks, "missing_values": missing}


# ----------------------------------------------------------------------------- Step 15


def trigger(
    phase3: Path,
    package: Path,
    out: Path,
    datasets_root: Path | None = None,
    src: str = SOURCE,
    tgt: str = TARGET,
    label: str = "transfer_matrix",
) -> dict[str, Any]:
    rule = freeze_alert_rule(out)
    analysis = json.loads((package / "analysis.json").read_text())
    orig = analysis["transfer"]["models"]["lightgbm"]["matrix"][src][tgt]
    cell = _cell(phase3, label, src, tgt)
    diag = _cell(phase3, label, src, src)
    rows, drows = _seed_rows(phase3, cell), _seed_rows(phase3, diag)
    frames = [r["_frame"] for r in rows]
    recall = (
        pd.concat(frames)
        .query("y_true == 1")
        .groupby("y_class")
        .apply(lambda g: pd.Series({"rows": len(g) // len(frames), "recall": g.y_pred.mean()}))
    )
    expected = [cell["constant_predictor"]["macro_f1"], _mean(drows, "macro_f1")]

    checks: dict[str, Any] = {}
    y_ok = all(((f.y_class != BENIGN).astype(int) == f.y_true).all() for f in frames)
    checks["label_direction"] = {
        "passed": bool(y_ok and (_mean(drows, "auc") or 0) > 0.5),
        "detail": "y_true is 1 exactly for non-BENIGN rows in every file; in-domain AUC of "
        f"P(attack) is {_mean(drows, 'auc')} (above 0.5, so the score points at attacks)",
    }
    hand = [abs(r["macro_f1"] - r["macro_f1_by_hand"]) < 1e-5 for r in rows + drows]
    checks["metric_calculation"] = {
        "passed": all(hand),
        "detail": f"macro-F1 recomputed by hand from {len(hand)} prediction files; "
        f"{sum(hand)} agree to 1e-5",
    }
    if datasets_root is not None:
        dc = _data_checks(datasets_root, src, tgt)
        checks["feature_order"] = {
            "passed": dc["feature_order_identical"],
            "detail": f"{len(dc['shared_features'])} shared features",
        }
        flags = unit_flags(dc["feature_summary"])
        checks["units"] = {"passed": not flags, "detail": flags or "none"}
        checks["missing_values"] = {
            "passed": all(v["nan"] == 0 and v["inf"] == 0 for v in dc["missing_values"].values()),
            "detail": dc["missing_values"],
        }
    else:
        ic = json.loads((phase3 / f"{label}.json").read_text())["input_checks"]
        checks["feature_order"] = {
            "passed": ic["feature_order_identical"],
            "detail": "from the Phase 3 run's input checks",
        }
        summ = json.loads((phase3 / f"{label}_feature_summary.json").read_text())
        flags = unit_flags({d: summ[d] for d in (src, tgt)})
        checks["units"] = {"passed": not flags, "detail": flags or "none"}
        checks["missing_values"] = {"passed": None, "detail": "needs the prepared data (server)"}
    failed = [k for k, v in checks.items() if v["passed"] is False]
    report = {
        "alert_rule_sha256": rule["sha256"],
        "trigger": {
            "source": src,
            "target": tgt,
            "original_run_ids": [f"p2-lightgbm-s{s}@xfer-{src}" for s in range(42, 47)],
            "original_observed_macro_f1": round(orig["macro_f1"]["mean"], 4),
            "original_sd": round(orig["macro_f1"]["sd"], 4),
            "original_rule": "argmax (threshold 0.5), DNS_QUERY_ID included",
            "rerun": f"Phase 3 {label}: threshold from source validation, DNS_QUERY_ID excluded",
            "rerun_observed_macro_f1": _mean(rows, "macro_f1"),
            "expected_range_macro_f1": expected,
            "expected_range_rule": "constant predictor on the target up to the source's own "
            "in-domain macro-F1",
            "outside_expected_range": bool(_mean(rows, "macro_f1") < expected[0]),
            "affected_classes": {
                c: {"rows": int(v.rows), "mean_recall": round(float(v.recall), 4)}
                for c, v in recall.iterrows()
            },
            "per_seed": _public(rows),
            "in_domain_per_seed": _public(drows),
        },
        "checks": checks,
        "checks_failed": failed,
        "action": "correct and rerun the original comparison first" if failed else "proceed",
        "alert_now": evaluate_alert(rows, cell["constant_predictor"]["macro_f1"]),
    }
    report["alert_on_other_cells"] = alert_scan(phase3, out, rule)
    write_json(out / "trigger.json", report)
    (out / "trigger.md").write_text(_trigger_md(report))
    log(
        out,
        "15.2",
        "code",
        "discovery.trigger",
        f"checks failed: {failed or 'none'}; alert reasons: {report['alert_now']}",
        file="trigger.json",
    )
    return report


def alert_scan(phase3: Path, out: Path, rule: dict[str, Any]) -> dict[str, Any]:
    """The frozen rule applied to every other transfer cell Phase 3 produced."""
    res: dict[str, Any] = {}
    for label in ("transfer_matrix", "transfer_matrix_tuned"):
        f = phase3 / f"{label}.json"
        if not f.exists():
            continue
        for key, cell in json.loads(f.read_text())["cells"].items():
            if cell["in_domain"]:
                continue
            rows = _seed_rows(phase3, cell)
            res[f"{label}:{key}"] = {
                "pause": evaluate_alert(rows, cell["constant_predictor"]["macro_f1"]),
                "mean_auc": _mean(rows, "auc"),
                "mean_macro_f1": _mean(rows, "macro_f1"),
            }
    write_json(out / "alert_scan.json", {"rule_sha256": rule["sha256"], "cells": res})
    return {k: bool(v["pause"]) for k, v in res.items()}


def _trigger_md(r: dict[str, Any]) -> str:
    t = r["trigger"]
    lines = [
        f"# Step 15 trigger: {t['source']} to {t['target']}",
        "",
        f"Original (paper): macro-F1 {t['original_observed_macro_f1']} (SD {t['original_sd']}, "
        f"{t['original_rule']}). Phase 3 rerun: {t['rerun_observed_macro_f1']} ({t['rerun']}).",
        f"Expected range {t['expected_range_macro_f1']} ({t['expected_range_rule']}). Outside: "
        f"{t['outside_expected_range']}.",
        "",
        "| Seed | Threshold | AUC | TPR | FPR | Macro-F1 | By hand |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in t["per_seed"]:
        lines.append(
            f"| {s['seed']} | {s['threshold']} | {s['auc']} | {s['tpr']} | {s['fpr']} | "
            f"{s['macro_f1']} | {s['macro_f1_by_hand']} |"
        )
    lines += ["", "| Check | Passed | Detail |", "|---|---|---|"]
    lines += [f"| {k} | {v['passed']} | {v['detail']} |" for k, v in r["checks"].items()]
    lines += ["", f"Action: {r['action']}. Alert reasons: {'; '.join(r['alert_now']) or 'none'}."]
    paused = [k for k, v in r["alert_on_other_cells"].items() if v]
    lines.append(f"Frozen rule pauses {len(paused)} of {len(r['alert_on_other_cells'])} cells.")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- Step 16

EXPLAIN_SYSTEM = """You are the explanation agent of a research platform. A transfer result was
far worse than expected. Using ONLY the evidence given, propose at least two competing
explanations. You must include A (class proportions differ) and B (reliance on TTL values that
differ across networks); you may add others. For each give: the mechanism, one observation it
predicts, one finding that would weaken it, evidence for and against taken from the evidence
(quote the numbers exactly), and a status: supported, weakened or uncertain. Then name the
observation that best distinguishes the explanations, the remaining uncertainty, and one
recommended next action. A correlation alone cannot establish a cause. Do not invent numbers or
papers. JSON keys: explanations (list of {id, name, mechanism, predicts, weakened_by,
evidence_for, evidence_against, status}), distinguishing_observation, uncertainty,
recommendation."""

LIT_KEYS = {
    "A": r"prevalence|class balance|base rate|imbalanc|class proportion|label shift",
    "B": r"\bTTL\b",
    "C": r"direction|revers|sign flip|spurious|shortcut",
}


def _ablation(phase3: Path, src: str, tgt: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label in ("step5_full", "step5_without_ttl"):
        if (phase3 / f"{label}.json").exists():
            rows = _seed_rows(phase3, _cell(phase3, label, src, tgt))
            out[label] = {
                "mean_auc": _mean(rows, "auc"),
                "mean_macro_f1": _mean(rows, "macro_f1"),
                "per_seed": [{k: r[k] for k in ("seed", "auc", "macro_f1")} for r in rows],
            }
    if len(out) == 2:
        pairs = zip(
            out["step5_full"]["per_seed"], out["step5_without_ttl"]["per_seed"], strict=True
        )
        out["paired_macro_f1_change"] = [round(b["macro_f1"] - a["macro_f1"], 4) for a, b in pairs]
    return out


def feature_directions(
    datasets_root: Path, nets: list[str], drop: tuple[str, ...] = ("DNS_QUERY_ID",)
) -> pd.DataFrame:
    """Single-feature AUC for attack vs benign inside each network's training split.
    Above 0.5: higher values mean attack in that network. Never computed on pooled rows."""
    from cyberlab_verify.experiments import check_inputs

    checks = check_inputs([n.replace("-", "_") for n in nets], datasets_root)
    feats = [c for c in checks["shared_features"] if c not in drop]
    res = {}
    for d, info in checks["datasets"].items():
        df = pd.read_parquet(Path(info["prepared_dir"]) / "clean.parquet")
        df = df[df["split"] == "train"]
        y = (df["Class"].astype(str) != BENIGN).astype(int)
        res[d] = {c: float(roc_auc_score(y, df[c].astype(float))) for c in feats}
    return pd.DataFrame(res)


def _ttl_by_class(datasets_root: Path, nets: list[str]) -> dict[str, Any]:
    from cyberlab_verify.experiments import check_inputs

    checks = check_inputs([n.replace("-", "_") for n in nets], datasets_root)
    res: dict[str, Any] = {}
    for d, info in checks["datasets"].items():
        df = pd.read_parquet(Path(info["prepared_dir"]) / "clean.parquet")
        df = df[df["split"] == "train"]
        cls = np.where(df["Class"].astype(str) == BENIGN, "BENIGN", "ATTACK")
        res[d] = {
            c: {
                k: {q: float(v) for q, v in g.quantile([0.1, 0.5, 0.9]).items()}
                for k, g in df[c].groupby(cls)
            }
            for c in TTL
        }
    return res


def _literature(evidence_map: Path | None) -> dict[str, list[dict[str, str]]]:
    if evidence_map is None:
        return {}
    if not evidence_map.exists():
        raise FileNotFoundError(f"evidence map not found: {evidence_map} (Step 16.1 needs it)")
    em = pd.read_csv(evidence_map).fillna("")
    text = em.apply(lambda r: " ".join(map(str, r.values)), axis=1)
    out = {}
    for k, pat in LIT_KEYS.items():
        hit = em[text.str.contains(pat, case=False, regex=True)]
        out[k] = [
            {
                "study": r["Study"],
                "finding": str(r["Main finding (authors, with page)"])[:400],
                "link": r["Full text link"],
            }
            for _, r in hit.head(6).iterrows()
        ]
    return out


def code_verdicts(ev: dict[str, Any]) -> dict[str, str]:
    """Rules fixed in code, independent of the language model."""
    a, v = ev["A_class_proportions"], {}
    tgt_auc = a["target_mean_auc"]
    gap = a["source_in_domain_macro_f1"] - a["target_macro_f1_at_source_share"]
    if tgt_auc is not None and tgt_auc <= 0.5:
        v["A"] = (
            f"weakened: AUC does not depend on class proportions and is {tgt_auc} on the target; "
            f"at the source's attack share the same error rates still give macro-F1 "
            f"{a['target_macro_f1_at_source_share']} ({gap:.3f} below in-domain)"
        )
    else:
        v["A"] = "uncertain: the target still ranks attacks above benign rows"
    b = ev["B_ttl"]["ablation"]
    if "step5_without_ttl" in b:
        auc0 = b["step5_without_ttl"]["mean_auc"]
        ch = b.get("paired_macro_f1_change", [])
        v["B"] = (
            f"partly supported, not sufficient: removing TTL changes macro-F1 by {ch} but AUC "
            f"stays {auc0}"
            if auc0 is not None and auc0 <= 0.5
            else f"supported: without TTL the target AUC is {auc0}"
        )
    else:
        v["B"] = "not tested: ablation results missing"
    c = ev.get("C_feature_direction")
    if c:
        v["C"] = (
            f"{c['reversed']} of {c['features']} features point the opposite way on the target "
            f"(single-feature AUC on opposite sides of 0.5 by more than 0.05)"
        )
    return v


def _numbers(text: str) -> set[str]:
    """Decimals and whole numbers of two or more digits (TTL values, row counts)."""
    return set(re.findall(r"(?<!\d)-?\d+\.\d+|(?<![\d.])\d{2,}(?![\d.])", text))


def disagreements(answer: dict[str, Any], verdicts: dict[str, str]) -> dict[str, str]:
    """Explanations whose status differs from the code's verdict label (text before ':')."""
    out = {}
    for e in answer.get("explanations", []):
        key = str(e.get("id", "")).upper()[:1]
        if key in verdicts and ":" in verdicts[key]:
            code = verdicts[key].split(":")[0].strip()
            if str(e.get("status", "")).strip().lower() != code.lower():
                out[key] = f"model: {e.get('status')}; code: {code}"
    return out


def unverified_numbers(answer: Any, evidence: Any) -> list[str]:
    """Numbers the model cites that are not in the evidence (rounded to 2-4 places, or a share
    written as a percentage)."""
    ev_nums = set()
    for n in _numbers(json.dumps(evidence, ensure_ascii=False)):
        x = float(n)
        ev_nums |= {f"{x:.{d}f}" for d in (2, 3, 4)} | {n}
        if x.is_integer():
            ev_nums.add(str(int(x)))
        elif abs(x) < 1:
            ev_nums |= {f"{100 * x:.{d}f}" for d in (0, 1, 2)}
    return sorted(_numbers(json.dumps(answer, ensure_ascii=False)) - ev_nums)


def check_llm(answer: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    """Structural checks and a number check: anything not in the evidence is flagged, not
    trusted."""
    exps = answer.get("explanations") or []
    missing = [
        e.get("id", "?")
        for e in exps
        if not all(e.get(k) for k in ("predicts", "weakened_by", "status"))
    ]
    cited = _numbers(json.dumps(answer, ensure_ascii=False))
    unverified = unverified_numbers(answer, evidence)
    ids = {str(e.get("id", "")).upper()[:1] for e in exps}
    return {
        "at_least_two": len(exps) >= 2,
        "has_A_and_B": {"A", "B"} <= ids,
        "explanations_missing_fields": missing,
        "numbers_cited": len(cited),
        "numbers_not_in_evidence": unverified,
        "passed": len(exps) >= 2 and {"A", "B"} <= ids and not missing and not unverified,
    }


def explain(
    phase3: Path,
    out: Path,
    datasets_root: Path | None = None,
    use_llm: bool = False,
    evidence_map: Path | None = None,
    src: str = SOURCE,
    tgt: str = TARGET,
) -> dict[str, Any]:
    if use_llm and evidence_map is None:
        raise ValueError("--with-llm needs --evidence-map: Step 16.1 asks for literature")
    tr = json.loads((out / "trigger.json").read_text())
    if tr["checks_failed"]:
        raise RuntimeError(f"Step 15 checks failed {tr['checks_failed']}: fix and rerun first")
    rows, drows = tr["trigger"]["per_seed"], tr["trigger"]["in_domain_per_seed"]
    src_share = drows[0]["attack_share"]
    at_src = [macro_f1_at(r["tpr"], r["fpr"], src_share) for r in rows]
    at_half = [macro_f1_at(r["tpr"], r["fpr"], 0.5) for r in rows]
    ev: dict[str, Any] = {
        "trigger": {k: tr["trigger"][k] for k in ("source", "target", "rerun_observed_macro_f1")},
        "A_class_proportions": {
            "source_attack_share": src_share,
            "target_attack_share": rows[0]["attack_share"],
            "source_in_domain_macro_f1": round(float(np.mean([r["macro_f1"] for r in drows])), 4),
            "source_tpr_fpr": [(r["tpr"], r["fpr"]) for r in drows],
            "target_tpr_fpr": [(r["tpr"], r["fpr"]) for r in rows],
            "source_mean_auc": round(float(np.mean([r["auc"] for r in drows])), 4),
            "target_mean_auc": round(float(np.mean([r["auc"] for r in rows])), 4),
            "target_macro_f1_at_source_share": round(float(np.mean(at_src)), 4),
            "target_macro_f1_at_share_0.5": round(float(np.mean(at_half)), 4),
            "attack_family_recall": tr["trigger"]["affected_classes"],
            "note": "macro-F1 recomputed from each seed's TPR and FPR at a common attack share",
        },
        "B_ttl": {"ablation": _ablation(phase3, src, tgt)},
    }
    dt = phase3 / f"difficult_transfer_{src}_to_{tgt}.json"
    if dt.exists():
        shift = json.loads(dt.read_text())["distribution_shift"]
        ev["B_ttl"]["shift_by_class"] = shift
    if datasets_root is not None:
        ev["B_ttl"]["ttl_quantiles_by_class"] = _ttl_by_class(datasets_root, [src, tgt])
        d = feature_directions(datasets_root, [src, tgt])
        s, t = d[src], d[tgt]
        rev = d[((s - 0.5) * (t - 0.5) < 0) & ((s - 0.5).abs() > 0.05) & ((t - 0.5).abs() > 0.05)]
        ev["C_feature_direction"] = {
            "features": len(d),
            "reversed": len(rev),
            "reversed_features": {f: [round(s[f], 3), round(t[f], 3)] for f in rev.index},
            "rule": "single-feature AUC on each network's training split, per network",
        }
    ev["literature"] = _literature(evidence_map)
    verdicts = code_verdicts(ev)
    log(out, "16", "code", "discovery.explain", "evidence computed; code verdicts", **verdicts)
    report: dict[str, Any] = {"evidence": ev, "code_verdicts": verdicts}
    if use_llm:
        report["llm"] = _ask_llm(ev, verdicts, out)
    write_json(out / "explanations.json", report)
    (out / "explanations.md").write_text(_explain_md(report))
    return report


def _ask_llm(ev: dict[str, Any], verdicts: dict[str, str], out: Path) -> dict[str, Any]:
    from cyberlab_common.config import Settings
    from cyberlab_llm import build_gateway

    settings = Settings()
    gw = build_gateway(settings)
    prompt = json.dumps({"evidence": ev}, default=str)
    try:
        # sensitive=True routes to the local model even when the platform is set to a paid one
        ans = gw.complete_json("discovery.explain", EXPLAIN_SYSTEM, prompt, sensitive=True)
    except Exception as exc:  # noqa: BLE001 - recorded, the loop continues on code evidence
        log(out, "16.1", "llm", "local model", f"no answer: {exc}")
        return {"error": str(exc)}
    check = check_llm(ans, ev)
    model = f"{settings.ollama_model} (local)"
    disagree = disagreements(ans, verdicts)
    log(
        out,
        "16.1",
        "llm",
        model,
        f"{len(ans.get('explanations', []))} explanations; check passed: {check['passed']}",
        recommendation=ans.get("recommendation"),
    )
    return {"model": model, "cost_usd": 0.0, "answer": ans, "check": check, "disagrees": disagree}


def _explain_md(r: dict[str, Any]) -> str:
    a = r["evidence"]["A_class_proportions"]
    lines = [
        "# Step 16 competing explanations",
        "",
        "## Evidence computed in code",
        "",
        f"- Attack share: source {a['source_attack_share']}, target {a['target_attack_share']}.",
        f"- Mean AUC: source {a['source_mean_auc']}, target {a['target_mean_auc']}.",
        f"- Target macro-F1 at the source's attack share: {a['target_macro_f1_at_source_share']}"
        f"; at 0.5: {a['target_macro_f1_at_share_0.5']}.",
    ]
    b = r["evidence"]["B_ttl"]["ablation"]
    if b:
        lines.append(
            f"- TTL ablation: mean AUC {b.get('step5_full', {}).get('mean_auc')} with TTL, "
            f"{b.get('step5_without_ttl', {}).get('mean_auc')} without; paired macro-F1 change "
            f"{b.get('paired_macro_f1_change')}."
        )
    lines += ["", "## Code verdicts", ""]
    lines += [f"- {k}: {v}" for k, v in r["code_verdicts"].items()]
    llm = r.get("llm")
    if llm and "answer" in llm:
        lines += ["", f"## Language model ({llm['model']}, US$0)", ""]
        for e in llm["answer"].get("explanations", []):
            lines.append(
                f"- **{e.get('id')} {e.get('name')}** ({e.get('status')}): predicts "
                f"{e.get('predicts')}; weakened by {e.get('weakened_by')}."
            )
        lines += [
            "",
            f"Distinguishing observation: {llm['answer'].get('distinguishing_observation')}",
            f"Recommendation: {llm['answer'].get('recommendation')}",
            f"Check: {llm['check']}. Disagrees with code: {llm['disagrees'] or 'no'}.",
        ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- Step 17


def _lab(out: Path) -> tuple[Any, Any, str, str]:
    """A separate database for the loop (the study's database is never touched)."""
    from sqlalchemy import select

    from cyberlab_common.config import Settings
    from cyberlab_common.db import Database, Project, User
    from cyberlab_exec import Broker

    out.mkdir(parents=True, exist_ok=True)
    db = Database(f"sqlite:///{(out / 'discovery.db').resolve().as_posix()}")
    db.create_all()
    settings = Settings().model_copy(update={"data_dir": out / "lab"})
    with db.session() as s:
        u = s.scalar(select(User).where(User.username == "researcher"))
        if u is None:
            u = User(username="researcher", password_hash="!", role="pi")  # noqa: S106 - no login, record owner only
            s.add(u)
            s.flush()
        p = s.scalar(select(Project).where(Project.title == "Phase 5 discovery loop"))
        if p is None:
            p = Project(title="Phase 5 discovery loop", owner_id=u.id, spec={})
            s.add(p)
            s.flush()
        uid, pid = u.id, p.id
    return db, Broker(db, settings), pid, uid


def register_protocol(out: Path, body: dict[str, Any], rationale: str = "") -> dict[str, Any]:
    from sqlalchemy import func, select

    from cyberlab_common.db import ProtocolVersion, audit

    db, _, pid, _ = _lab(out)
    sha = _sha(body)
    with db.session() as s:
        same = s.scalar(
            select(ProtocolVersion).where(
                ProtocolVersion.project_id == pid, ProtocolVersion.sha256 == sha
            )
        )
        if same is not None:
            return {"version": same.version, "sha256": sha, "new": False}
        v = (
            s.scalar(
                select(func.max(ProtocolVersion.version)).where(ProtocolVersion.project_id == pid)
            )
            or 0
        ) + 1
        s.add(
            ProtocolVersion(
                project_id=pid,
                version=v,
                sha256=sha,
                body=body,
                rationale=rationale,
                created_by="discovery.protocol",
            )
        )
        audit(s, "discovery.protocol", "protocol.awaiting_approval", pid, {"version": v})
    write_json(out / f"protocol_v{v}.json", {"version": v, "sha256": sha, "body": body})
    (out / f"protocol_v{v}.md").write_text(protocol_md(body, v, sha))
    log(out, "17.1", "code", "discovery.protocol", f"protocol v{v} registered", sha256=sha)
    return {"version": v, "sha256": sha, "new": True}


def decide(out: Path, version: int, decision: str, by: str, reason: str) -> dict[str, Any]:
    from sqlalchemy import select

    from cyberlab_common.db import ApprovalRecord, ProtocolVersion, audit
    from cyberlab_schemas import ApprovalGate

    if decision not in {"approved", "rejected", "revise"}:
        raise ValueError("decision must be approved, rejected or revise")
    if not reason.strip():
        raise ValueError("a decision needs a reason")
    db, _, pid, uid = _lab(out)
    with db.session() as s:
        pv = s.scalar(
            select(ProtocolVersion).where(
                ProtocolVersion.project_id == pid, ProtocolVersion.version == version
            )
        )
        if pv is None:
            raise KeyError(f"protocol v{version} is not registered")
        s.add(
            ApprovalRecord(
                project_id=pid,
                gate=ApprovalGate.A_PROTOCOL.value,
                subject_version=version,
                subject_sha256=pv.sha256,
                approver_id=uid,
                decision=decision,
                comment=f"{by}: {reason}",
            )
        )
        audit(s, by, f"protocol.{decision}", pid, {"version": version, "reason": reason})
        sha = pv.sha256
    log(out, "17.2", "researcher", by, f"protocol v{version} {decision}: {reason}", sha256=sha)
    return {"version": version, "sha256": sha, "decision": decision, "by": by}


def launch(
    out: Path, version: int, experiment_id: str = "h1-direction-agreement"
) -> dict[str, Any]:
    """Submit through the platform broker; it blocks any protocol without a current approval."""
    from sqlalchemy import select

    from cyberlab_common.db import ProtocolVersion
    from cyberlab_exec.broker import _protocol_approval
    from cyberlab_verify.experiments import _manifest

    db, broker, pid, _ = _lab(out)
    with db.session() as s:
        pv = s.scalar(
            select(ProtocolVersion).where(
                ProtocolVersion.project_id == pid, ProtocolVersion.version == version
            )
        )
        if pv is None:
            raise KeyError(f"protocol v{version} is not registered")
        m = _manifest(
            "lightgbm",
            {},
            42,
            "nf_unsw_nb15_v2",
            experiment_id=f"{experiment_id}-v{version}",
            label_scheme="binary",
        ).model_copy(
            update={"project_id": pid, "protocol_version": version, "protocol_sha256": pv.sha256}
        )
        job = broker.submit(s, m, actor="discovery.launch")
        gate = _protocol_approval(s, m)  # the current decision, also for a job submitted before
        res = {"version": version, "job_id": job.id, "state": job.state, "gate": gate or "approved"}
    log(out, "17.2", "code", "broker", f"launch v{version}: {res['state']}", **res)
    return res


def protocol_md(b: dict[str, Any], version: int, sha: str) -> str:
    lines = [
        f"# Protocol v{version}: {b['title']}",
        "",
        f"sha256 `{sha[:16]}`. Status: awaiting decision.",
        "",
    ]
    for k, v in b.items():
        if k == "title":
            continue
        head = k.replace("_", " ").capitalize()
        if isinstance(v, list):
            lines += [f"**{head}.**", *[f"- {x}" for x in v], ""]
        elif isinstance(v, dict):
            lines += [f"**{head}.**", *[f"- {kk}: {vv}" for kk, vv in v.items()], ""]
        else:
            lines += [f"**{head}.** {v}", ""]
    return "\n".join(lines)


NETWORKS = ["nf-unsw-nb15-v2", "nf-ton-iot-v2", "nf-cse-cic-ids2018-v2", "nf-bot-iot-v2"]


def h1_protocol(variant: str = "proposed") -> dict[str, Any]:
    """The one-page protocol for H1 (direction agreement), from the Phase 4 report.

    variant "select-on-all" is the same design with feature selection on all four networks; it
    breaks Step 18.2 (target kept out of every selection decision) and exists so the researcher
    can show that a rejected proposal cannot launch."""
    body: dict[str, Any] = {
        "title": "Do features whose direction agrees across source networks transfer better?",
        "question": "When LightGBM is trained on three NetFlow networks and tested on the "
        "fourth, does keeping only the features whose direction toward attack agrees in all "
        "three sources raise macro-F1 on the held-out network, compared with all features, "
        "the same number chosen by average importance or importance stability, and random "
        "subsets of that size?",
        "trigger_and_explanations": "Step 15 trigger UNSW-NB15 to ToN-IoT; Step 16 found AUC "
        "below 0.5 (rankings reversed), which class proportions cannot cause and removing TTL "
        "does not fix. This tests the remaining explanation: features that reverse direction.",
        "data": [
            "The four prepared NetFlow-v2 datasets exactly as frozen in Phase 3 (same manifests, "
            "same train/val/test rows, seed 42 split); no new data.",
            "DNS_QUERY_ID dropped before anything else; duplicates between training and test "
            "rows rechecked after features are dropped, reported per arm.",
            "Held-out network: each of the four in turn (leave one network out).",
        ],
        "stage_1_no_training": "For each held-out network, compute each feature's direction "
        "(single-feature AUC above or below 0.5, inside each network's training split, never "
        "pooled). Among features whose direction agrees in all three sources, record the share "
        "whose direction holds on the held-out network's test split, and the same share for all "
        "features (base rate).",
        "stage_1_stopping_rule": "Stop after Stage 1, train nothing, and report a negative "
        "result if the agreed features' share does not exceed the base rate by at least 10 "
        "percentage points in at least 3 of the 4 held-out networks.",
        "baseline": "LightGBM, platform default settings, trained on the three source networks "
        "pooled with equal rows per source (cap 50,000 per class per source), all shared "
        "features except DNS_QUERY_ID.",
        "proposed_change": "Same model and rows, features restricted to those whose direction "
        "agrees in all three sources (chosen on source training splits only).",
        "comparators": [
            "Top-k features by mean source importance (k = number of agreed features).",
            "Top-k features by importance stability (smallest spread of importance rank across "
            "the three sources).",
            "10 random subsets of k features (fixed draw seeds 0-9).",
        ],
        "alignment": "Same rows, seeds (42-46), preprocessing and settings in every arm; no "
        "tuning in any arm; decision threshold chosen on the pooled source validation split. "
        "The held-out network is used only for the final score.",
        "primary_metric": "Paired macro-F1 change (proposed minus all features) on each held-out "
        "network, mean over seeds.",
        "secondary_metrics": "AUC, false-positive rate, attack recall, attack-family recall and "
        "the held-out attack share; selected features, predictions and configuration saved for "
        "every run.",
        "uncertainty": "Seed SD within each network reported separately from the spread across "
        "networks. The unit for any statement about networks is the network (n = 4); every "
        "network is shown and no p-value is computed across correlated flows.",
        "resource_limit": "CPU only; at most 4 held-out networks x 14 arms x 5 seeds = 280 "
        "LightGBM fits and 6 hours wall-clock; local language model only, US$0. The run stops "
        "automatically at either limit.",
        "interpretation": {
            "positive": "proposed beats all features by at least 0.02 macro-F1 and beats "
            "both importance arms and 9 of 10 random subsets in at least 3 of 4 networks, with no "
            "network worse by more than 0.02",
            "negative": "Stage 1 stops, or proposed is not above all features in at least 3 of 4 "
            "networks",
            "inconclusive": "anything else; the missing evidence is named, and the protocol is "
            "not changed to chase a better result",
        },
        "status_of_evidence": "Exploratory: all four networks shaped this project (Step 18.3). "
        "Confirmation needs a frozen method and an untouched dataset; none is available now, so "
        "confirmation is pending.",
        "prediction_recorded_before_running": "H1 predicts a positive outcome. With 4 networks, "
        "a 3-of-4 result happens by chance about 31% of the time.",
    }
    if variant == "select-on-all":
        body["title"] += " (selection on all four networks)"
        body["proposed_change"] = (
            "Features whose direction agrees in all four networks, including the held-out one."
        )
    return body

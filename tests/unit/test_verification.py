"""Phase 3 verification tools on small fixture data (no network, no LLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cyberlab_manuscript.evidence_text import ablation_text
from cyberlab_verify import claims, data_audit, experiments, reproduce

ABLATION = {
    "model": "xgboost_no_ttl",
    "base": "xgboost",
    "metric": "macro_f1",
    "dropped": ["MIN_TTL", "MAX_TTL"],
    "base_mean": 0.7674,
    "ablated_mean": 0.7490,
    "test": {"method": "paired permutation test (one-sided, rows swapped)", "p_value": 0.043},
    "effect": {"point": 0.0184, "low": -0.0019, "high": 0.0373, "n_boot": 300},
    "p_holm": 0.046,
    "significant": True,
}
HYPOTHESIS = {
    "id": "H1",
    "a": "xgboost",
    "b": "ft_transformer",
    "result": "supported",
    "test": {"method": "paired permutation test (one-sided)"},
    "effect": {"point": 0.0499, "low": 0.0292, "high": 0.0707, "n_boot": 300},
    "p_holm": 0.004,
}
MANUSCRIPT = """# Title

## Abstract

LightGBM reached a macro-F1 of 0.7728 and XGBoost 0.7674. On that dataset H1 (supported).
Boosted trees fail on new networks.

## Results

| Model | Difference (95% CI) |
|---|---|
| XGBoost | +0.0184 [-0.0019, +0.0373] |
| XGBoost | +0.0184 [-0.0004, +0.0371] |

LightGBM reached 0.8123 on the second dataset.

## Conclusion

LightGBM reached a macro-F1 of 0.7728 and XGBoost 0.7674. On that dataset H1 (supported).

## References
"""


def _package(tmp: Path) -> Path:
    tmp.mkdir(parents=True)
    analysis = {
        "models": {
            "lightgbm": {"aggregate": {"macro_f1": {"mean": 0.77284}}},
            "xgboost": {"aggregate": {"macro_f1": {"mean": 0.76743}}},
        },
        "hypotheses": [HYPOTHESIS],
        "ablations": [ABLATION],
    }
    (tmp / "analysis.json").write_text(json.dumps(analysis))
    (tmp / "manuscript-v1.md").write_text(MANUSCRIPT)
    return tmp


def test_evidence_table_flags_what_step7_asks_for(tmp_path: Path) -> None:
    pkg = _package(tmp_path / "pkg")
    report = claims.evidence_table(pkg, tmp_path / "out")
    rows = pd.read_csv(tmp_path / "out" / "evidence_table.csv")
    # abstract and conclusion come first
    assert rows["location"].iloc[0].startswith("Abstract")
    wrong = rows[rows["claim_text"].str.contains("0.8123")]
    assert wrong["verification"].tolist() == ["NOT FOUND"]
    ok = rows[rows["claim_text"].str.startswith("LightGBM reached a macro-F1 of 0.7728")]
    assert set(ok["verification"]) == {"VERIFIED"}
    assert rows["correction"].str.contains("Broad statement").any()
    assert report["hypothesis_tags"] == ["H1 (supported)"]
    assert report["repeated_sentences"]
    ttl = next(c for c in report["interval_checks"] if c["comparison"].startswith("ablation"))
    assert len(ttl["intervals_in_manuscript"]) == 2
    assert any("includes zero" in p and "one-sided p = 0.046" in p for p in ttl["problems"])


def test_number_matching_uses_written_precision() -> None:
    known = [("a", 0.028572927), ("b", 0.7728472)]
    assert claims.match("2.86e-02", "", known) == ["a"]
    assert claims.match("0.7728", "", known) == ["b"]
    assert claims.match("0.7729", "", known) == []
    assert [
        t for _, t in claims.numbers("Table 4 and Figure 2 show 0.7728 on 96,196 rows in 2024")
    ] == [
        "0.7728",
        "96,196",
    ]


def test_ablation_text_reports_uncertainty_when_interval_spans_zero() -> None:
    text = ablation_text({"ablations": [ABLATION], "hypotheses": []})
    assert "Holm-adjusted one-sided p" in text
    assert "interval includes zero" in text and "uncertain" in text
    assert "a significant loss." not in text


def test_rescore_recomputes_mean_from_predictions(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    (pkg / "runs").mkdir(parents=True)
    (pkg / "research_protocol.json").write_text(json.dumps({"dataset_id": "d1", "seeds": [1, 2]}))
    for seed, pred in ((1, ["a", "b", "b"]), (2, ["a", "a", "b"])):
        d = pkg / "runs" / f"p2-lightgbm-s{seed}"
        d.mkdir()
        pd.DataFrame({"y_true": ["a", "a", "b"], "y_pred": pred}).to_csv(
            d / "predictions.csv", index=False
        )
        (d / "model_info.json").write_text(json.dumps({"classes": ["a", "b"]}))
    r = reproduce.rescore(pkg, "p2-lightgbm", expected=0.7333)
    assert [s["macro_f1"] for s in r["per_seed"]] == [pytest.approx(0.666667), 1.0]
    assert r["mean"] == pytest.approx(0.833333) and r["matches_to_4_decimals"] is False
    assert reproduce.rescore(pkg, "p2-lightgbm", expected=0.8333)["matches_to_4_decimals"]


@pytest.fixture(scope="module")
def datasets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from cyberlab_data import get_adapter

    root = tmp_path_factory.mktemp("datasets")
    for d in ("nf_unsw_nb15_v2", "nf_ton_iot_v2"):
        a = get_adapter(d)
        a.write_fixture(a.root(root) / "raw", rows_per_class=60)
        a.prepare(a.root(root), None, benign_cap=None, class_cap=None)
    return root


def test_data_accounting_reproduces_the_prepared_data(datasets: Path, tmp_path: Path) -> None:
    r = data_audit.account("nf_unsw_nb15_v2", datasets, tmp_path)
    assert r["rebuilt_matches_original"]["identical"] is True
    assert r["stages"][0]["stage"] == "rows in the source file"
    assert (tmp_path / "data_accounting_nf_unsw_nb15_v2.md").exists()


def test_transfer_matrix_saves_predictions_for_every_cell(datasets: Path, tmp_path: Path) -> None:
    ds = ["nf_unsw_nb15_v2", "nf_ton_iot_v2"]
    r = experiments.transfer_matrix(ds, datasets, tmp_path, seeds=(42,))
    cells = r["cells"].values()
    assert len(cells) == 4
    for c in cells:
        assert all(Path(s["predictions"]).exists() for s in c["seeds"].values())
        assert "constant_predictor" in c

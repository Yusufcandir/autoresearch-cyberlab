"""The cleaning study's training, scores and uncertainty, on small made-up data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from cyberlab_verify import cleaning, cleaning_run, cleaning_score

KEY = "nf_unsw_nb15_v2"
TRIO = ["xgboost", "lightgbm", "resnet_mlp"]


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """One small dataset, one split, two training seeds, small models."""
    from cyberlab_tabular import templates

    for mod in (cleaning, cleaning_run, cleaning_score):
        monkeypatch.setattr(mod, "SPLIT_SEEDS", (101,))
        monkeypatch.setattr(mod, "TRAIN_SEEDS", (42, 43))
    monkeypatch.setattr(cleaning_run, "DEEP_STEPS", 4)
    small = {m: dict(v) for m, v in templates.DEFAULT_PARAMS.items()}
    for m in ("random_forest", "xgboost", "lightgbm"):
        small[m]["n_estimators"] = 4
    small["resnet_mlp"].update(d=8, n_blocks=1, batch_size=64)
    small["ft_transformer"].update(d_token=8, n_blocks=1, n_heads=2, batch_size=64)
    monkeypatch.setattr(templates, "DEFAULT_PARAMS", small)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 60, 2500), rng.integers(0, 20, 2500)
    cls = np.where(a < 40, "Benign", np.where(a < 55, "DoS", "Worms")).astype(object)
    flip = rng.random(2500) < 0.05
    cls[flip] = rng.choice(["Benign", "DoS"], flip.sum())
    df = pd.DataFrame({"IPV4_SRC_ADDR": "x", "L4_SRC_PORT": 1, "IPV4_DST_ADDR": "y",
                       "L4_DST_PORT": 2, "A": a, "B": b * 1e39, "C": (a + b).astype(float),
                       "Label": 0, "Attack": cls})  # fmt: skip
    df.loc[:30, "C"] = np.nan
    raw = tmp_path / "data" / KEY / "raw"
    raw.mkdir(parents=True)
    df.to_csv(raw / "NF-UNSW-NB15-v2.csv", index=False)
    out = tmp_path / "out"
    cleaning.canonicalize(KEY, tmp_path / "data", out)
    cleaning.split(KEY, out, 101, train_seeds=(42, 43))
    return out


def test_the_whole_study_runs_and_stops_when_the_rules_change(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError, match="freeze"):
        cleaning_run.fit(study, gpu=False)
    plan = cleaning_run.freeze(study, [KEY], TRIO, ["P1", "P2", "P8"])
    assert plan["fits"] == 3 * 3 * 2
    assert cleaning_run.fit(study, gpu=False) == {"done": 18, "failed": 0}
    one = study / KEY / "split101" / "runs" / "P2" / "lightgbm" / "s42"
    before = (one / "run.json").stat().st_mtime_ns
    cleaning_run.fit(study, gpu=False)  # nothing is trained twice
    assert (one / "run.json").stat().st_mtime_ns == before

    r = cleaning_score.score(study, draws=200)
    assert r["fits_missing"] == 0
    assert r["formal_test"][KEY]["low"] <= r["formal_test"][KEY]["high"]
    # an independent score of one fit, row by row
    test = pd.read_parquet(study / KEY / "split101" / "test.parquet")
    pred = pd.read_parquet(one / "predictions.parquet")
    row = test.merge(pred, on="group")
    assert len(row) == len(test)
    assert np.allclose(pred.filter(like="p:").sum(axis=1), 1, atol=1e-4)
    runs = pd.read_csv(study / "scores" / "runs.csv")
    mine = runs.query("policy=='P2' and model=='lightgbm' and seed==42 and weighting=='rows'")
    want = f1_score(row["code"], row["pred"], average="macro", labels=[0, 1, 2], zero_division=0)
    assert mine["macro_f1"].item() == pytest.approx(want)

    (one / "run.json").unlink()
    gone = cleaning_score.score(study, draws=20)
    assert gone["fits_missing"] == 1 and gone["formal_test"][KEY]["status"] == "missing fits"
    monkeypatch.setattr(cleaning_run, "DEEP_STEPS", 5)
    with pytest.raises(RuntimeError, match="differ from the frozen protocol"):
        cleaning_run.fit(study, gpu=False)
    with pytest.raises(ValueError, match="reason"):
        cleaning_run.freeze(study, [KEY], ["lightgbm"], ["P1"])
    assert cleaning_run.freeze(study, [KEY], ["lightgbm"], ["P1"], "x")["version"] == 2


def test_p1_has_unit_weights_and_p7_does_not(study: Path) -> None:
    d = cleaning_run.load(study / KEY, 101)
    for m in ("random_forest", "lightgbm"):
        p1, _ = cleaning_run.fit_predict(d, "P1", m, 42, False)
        p7, _ = cleaning_run.fit_predict(d, "P7", m, 42, False)
        worms = d.names.index("Worms")
        assert p7[:, worms].mean() > p1[:, worms].mean()
    # equal weights must give back P1 (LightGBM only: a forest draws its rows by weight)
    same = cleaning_run.Data(**{**d.__dict__, "weights": dict.fromkeys(d.weights, 1.0)})
    assert np.allclose(cleaning_run.fit_predict(same, "P7", "lightgbm", 42, False)[0], p1)


def test_a_class_lost_by_a_policy_gets_zero_and_a_crash_is_recorded(
    study: Path, tmp_path: Path
) -> None:
    d = cleaning_run.load(study / KEY, 101)
    lost = d.names.index("DoS")
    d.table["P2"] = np.where(d.y == lost, 1, d.table["P2"]).astype("int8")
    for m in ("xgboost", "resnet_mlp"):
        proba, _ = cleaning_run.fit_predict(d, "P2", m, 42, False)
        assert (proba[:, lost] == 0).all() and np.allclose(proba.sum(1), 1, atol=1e-4)
    r = cleaning_run._fit_record(d, tmp_path / "bad", "P9", "xgboost", 42, False)
    assert r["status"] == "failed" and "P9" in r["error"]


def test_the_pilot_uses_training_rows_only(study: Path) -> None:
    r = cleaning_run.pilot(study, KEY, False, sizes=(400, 900))
    assert all(x["status"] == "done" for x in r["runs"]) and all(r["checks"].values())
    assert r["estimate"]["total_hours"] >= 0
    assert not (study / KEY / "split101" / "runs").exists()


def test_metrics_agree_with_scikit_learn() -> None:
    rng = np.random.default_rng(1)
    true, pred = rng.integers(0, 4, 500), rng.integers(0, 3, 500)
    r = cleaning_score.metrics(cleaning_score.confusion(np.eye(4)[true], pred))
    assert r["macro_f1"] == pytest.approx(f1_score(true, pred, average="macro"))
    assert r["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(true, pred))
    assert r["mcc"] == pytest.approx(matthews_corrcoef(true, pred))
    assert np.isnan(r["precision"][3])  # never predicted: undefined, not zero


def test_changes_of_ranking_and_holm() -> None:
    c = cleaning_score.change
    assert c(0.02, -0.02, 0.005) == "reversal"
    assert c(0.02, -0.004, 0.005) == "into a tie" and c(0.02, -0.004, 0.0) == "reversal"
    assert c(0.0, 0.02, 0.005) == "out of a tie" and c(0.02, 0.5, 0.005) == "same"
    got = cleaning_score.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert got == pytest.approx({"a": 0.04, "b": 0.06, "c": 1.0})


def test_the_rate_weighs_datasets_equally() -> None:
    def row(ds: str, split: int, v: str) -> dict[str, object]:
        cols = {f"P2_at_{m}": v for m in cleaning_score.MARGINS}
        return {"dataset": ds, "split": split, "weighting": "rows", **cols}

    f = pd.DataFrame([row("x", 1, "reversal"), row("x", 1, "same"), row("x", 2, "same"),
                      row("y", 1, "reversal"), row("y", 1, "missing")])  # fmt: skip
    r = cleaning_score.rates(f, ["P1", "P2"])[0]
    assert (r["reversals"], r["complete_pairs"], r["missing_pairs"]) == (2, 4, 1)
    assert r["rate_by_dataset"] == {"x": 0.25, "y": 1.0} and r["rate"] == 0.625


def test_the_bootstrap_matches_drawing_groups_one_by_one() -> None:
    rng = np.random.default_rng(2)
    counts = np.zeros((300, 3))
    counts[np.arange(300), rng.integers(0, 3, 300)] = rng.integers(1, 5, 300)
    preds = {(m, "P1", s): rng.integers(0, 3, 300) for m in ("u", "v") for s in (1, 2)}
    fast = cleaning_score.bootstrap(counts, preds, draws=4000)
    slow = []
    for _ in range(4000):
        at = rng.integers(0, 300, 300)
        f = {k: cleaning_score.metrics(cleaning_score.confusion(counts[at], p[at]))["macro_f1"]
             for k, p in preds.items()}  # fmt: skip
        slow.append((f["u", "P1", 1] + f["u", "P1", 2] - f["v", "P1", 1] - f["v", "P1", 2]) / 2)
    gap = fast["u|P1"] - fast["v|P1"]
    assert gap.mean() == pytest.approx(np.mean(slow), abs=0.002)
    assert gap.std() == pytest.approx(np.std(slow), rel=0.06)

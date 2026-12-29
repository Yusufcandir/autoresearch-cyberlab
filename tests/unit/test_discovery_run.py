"""Phase 5 Steps 18-20 on synthetic networks: gate, Stage 1 rule, arms, limits, outcome."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cyberlab_verify import discovery, discovery_run

FEATS = [f"f{i}" for i in range(6)]
# direction of each feature per network (+1: higher means attack); f4 and f5 are noise
DIRS = {
    "nf-unsw-nb15-v2": [1, 1, -1, 1, 0, 0],
    "nf-ton-iot-v2": [1, 1, 1, -1, 0, 0],
    "nf-cse-cic-ids2018-v2": [1, 1, 1, 1, 0, 0],
    "nf-bot-iot-v2": [1, 1, 1, 1, 0, 0],
}


def _frame(net: str, which: str) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(f"{net}{which}".encode()))
    n = 600
    y = (rng.random(n) < 0.6).astype(int)
    df = pd.DataFrame(
        {f: rng.normal(size=n) + 1.5 * d * y for f, d in zip(FEATS, DIRS[net], strict=True)}
    )
    df["_class"] = np.where(y == 1, "dos", "BENIGN")
    df["_y"] = y
    return df


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        discovery_run, "_prepared", lambda root: ({n: Path(n) for n in DIRS}, FEATS)
    )
    monkeypatch.setattr(discovery_run, "_split", lambda p, which, feats: _frame(str(p), which))
    imp = pd.DataFrame({n: pd.Series(np.linspace(1, 0.1, 6), index=FEATS) for n in DIRS})
    monkeypatch.setattr(discovery_run, "source_importance", lambda pkg, src, feats: imp[src])
    monkeypatch.setattr(discovery_run, "SEEDS", (42,))
    monkeypatch.setattr(discovery_run, "N_RANDOM", 2)
    discovery.register_protocol(tmp_path, discovery.h1_protocol())
    return tmp_path


def test_stage1_rule() -> None:
    nets = list(DIRS)
    tr = pd.DataFrame({n: [0.5 + 0.3 * d for d in DIRS[n]] for n in nets}, index=FEATS)
    s1 = discovery_run.stage1(tr, tr)
    ton = s1["per_network"]["nf-ton-iot-v2"]
    # sources UNSW, CSE, BoT agree on f0, f1 (f2 flips in UNSW); f3 agrees but reverses on ToN
    assert ton["agreed_features"] == ["f0", "f1", "f3"]
    assert ton["reversed_agreed"] == ["f3"]
    assert s1["stop"] in (True, False) and s1["networks_passing"] == sum(
        v["passes"] for v in s1["per_network"].values()
    )


def test_run_is_refused_without_approval(lab: Path) -> None:
    with pytest.raises(PermissionError, match="APPROVAL_MISSING"):
        discovery_run.run(lab, 1, Path("."), Path("."))
    assert not (lab / "h1_v1" / "h1_results.json").exists()


def test_approved_run_end_to_end(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    discovery.decide(lab, 1, "approved", "PI", "as written")
    monkeypatch.setattr(discovery_run, "stage1", _force(discovery_run.stage1, stop=False))
    r = discovery_run.run(lab, 1, Path("."), Path("."))
    assert r["fits"] == 4 * (4 + 2)  # 4 networks x (all, agreed, 2 importance, 2 random) x 1 seed
    assert r["outcome"]["label"] in {"positive", "negative", "inconclusive"}
    cell = r["cells"]["nf-ton-iot-v2"]["agreed"]
    assert Path(cell["seeds"][42]["predictions"]).exists() and cell["features"]
    assert (lab / "h1_v1" / "h1_results.md").read_text().startswith("# H1 results")


def test_resource_limit_stops_the_run(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    discovery.decide(lab, 1, "approved", "PI", "as written")
    monkeypatch.setattr(discovery_run, "stage1", _force(discovery_run.stage1, stop=False))
    monkeypatch.setattr(discovery_run, "MAX_FITS", 3)
    r = discovery_run.run(lab, 1, Path("."), Path("."))
    assert r["fits"] == 3 and "resource limit" in r["stopped"]
    assert r["outcome"]["label"] == "inconclusive"
    assert discovery_run.recommend(r)["action"] == "stop"


def test_stage1_stop_trains_nothing(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    discovery.decide(lab, 1, "approved", "PI", "as written")
    monkeypatch.setattr(discovery_run, "stage1", _force(discovery_run.stage1, stop=True))
    r = discovery_run.run(lab, 1, Path("."), Path("."))
    assert r["fits"] == 0 and r["outcome"]["label"] == "negative"
    (lab / "trigger.json").write_text(
        json.dumps(
            {
                "trigger": {
                    "source": "a",
                    "target": "b",
                    "original_observed_macro_f1": 0.128,
                    "rerun_observed_macro_f1": 0.196,
                    "expected_range_macro_f1": [0.48, 0.99],
                }
            }
        )
    )
    (lab / "explanations.json").write_text(json.dumps({"code_verdicts": {"A": "weakened: x"}}))
    doc = discovery_run.record(lab, 1)
    assert doc["recommendation"]["action"] == "stop"
    assert doc["decisions_by_actor"]["researcher"]


def _force(fn, stop: bool):  # type: ignore[no-untyped-def]
    return lambda a, b: {**fn(a, b), "stop": stop}


def test_unused_features_are_not_called_stable() -> None:
    imp = pd.DataFrame(
        {"a": [0.6, 0.4, 0.0], "b": [0.5, 0.5, 0.0], "c": [0.7, 0.3, 0.0]},
        index=["x", "y", "z"],
    )
    sel = discovery_run.arms(["x", "y"], imp, ["x", "y", "z"])
    assert "z" not in sel["stability"] and sel["importance"] == ["x", "y"]

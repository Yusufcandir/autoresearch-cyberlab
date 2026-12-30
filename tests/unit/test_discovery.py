"""Phase 5 discovery loop: metric rules, the language-model check and approval gate A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from cyberlab_verify import discovery


def test_macro_f1_at_matches_sklearn_at_the_observed_share() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.8).astype(int)
    pred = np.where(rng.random(2000) < 0.3, 1 - y, y)
    assert discovery.by_hand_macro_f1(y, pred) == pytest.approx(
        f1_score(y, pred, average="macro"), abs=1e-9
    )


def test_llm_check_flags_numbers_not_in_the_evidence() -> None:
    ev = {"A": {"target_mean_auc": 0.4091}}
    good = {
        "explanations": [
            {"id": "A", "predicts": "x", "weakened_by": "y", "status": "weakened", "n": "0.409"},
            {"id": "B", "predicts": "x", "weakened_by": "y", "status": "uncertain"},
        ]
    }
    assert discovery.check_llm(good, ev)["passed"]
    bad = {**good, "explanations": [*good["explanations"], {"id": "C", "note": "AUC 0.731"}]}
    check = discovery.check_llm(bad, ev)
    assert not check["passed"]
    assert "0.731" in check["numbers_not_in_evidence"]
    assert check["explanations_missing_fields"] == ["C"]


def test_alert_rule_cannot_change_once_frozen(tmp_path: Path, monkeypatch) -> None:
    discovery.freeze_alert_rule(tmp_path)
    changed = {**discovery.ALERT_RULE, "name": "looser"}
    monkeypatch.setattr(discovery, "ALERT_RULE", changed)
    with pytest.raises(RuntimeError, match="differs from the frozen one"):
        discovery.freeze_alert_rule(tmp_path)


def test_only_an_approved_unchanged_protocol_can_launch(tmp_path: Path) -> None:
    v = discovery.register_protocol(tmp_path, discovery.h1_protocol())["version"]
    bad = discovery.register_protocol(tmp_path, discovery.h1_protocol("select-on-all"))["version"]
    assert discovery.launch(tmp_path, bad)["state"] == "blocked"
    discovery.decide(tmp_path, bad, "rejected", "PI", "uses the held-out network")
    res = discovery.launch(tmp_path, bad)
    assert res["state"] == "blocked" and "latest decision: rejected" in res["gate"]

    discovery.decide(tmp_path, v, "approved", "PI", "as written")
    assert discovery.launch(tmp_path, v)["state"] == "queued"
    # a changed protocol is a new version and needs its own decision
    changed = {**discovery.h1_protocol(), "resource_limit": "twice as many fits"}
    v2 = discovery.register_protocol(tmp_path, changed)["version"]
    assert v2 == 3 and discovery.launch(tmp_path, v2)["state"] == "blocked"
    with pytest.raises(ValueError, match="reason"):
        discovery.decide(tmp_path, v2, "approved", "PI", " ")
    actors = [
        r.split('"actor": "')[1].split('"')[0]
        for r in (tmp_path / "research_log.jsonl").read_text().splitlines()
    ]
    assert {"code", "researcher"} <= set(actors)


def test_disagreement_uses_the_code_label_not_a_substring() -> None:
    verdicts = {"A": "weakened: x", "B": "partly supported, not sufficient: y", "C": "5 of 38"}
    ans = {"explanations": [{"id": "A", "status": "weakened"}, {"id": "B", "status": "supported"}]}
    assert discovery.disagreements(ans, verdicts) == {
        "B": "model: supported; code: partly supported, not sufficient"
    }


def test_whole_numbers_are_checked_too() -> None:
    ev = {"ttl": 62.0, "rows": 2558}
    ans = {"explanations": [{"id": "A", "x": "TTL 62 vs 0-64, 2558 rows"}]}
    assert discovery.check_llm(ans, ev)["numbers_not_in_evidence"] == ["64"]


def test_a_missing_evidence_map_is_an_error_not_an_empty_result(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="evidence map not found"):
        discovery._literature(tmp_path / "missing.csv")

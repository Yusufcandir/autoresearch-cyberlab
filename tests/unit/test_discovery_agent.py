"""The model-led loop on synthetic networks, with a scripted model."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cyberlab_verify import ai_experiment, discovery, discovery_agent
from tests.unit.test_discovery_run import DIRS, FEATS, _frame

HIDDEN = "nf-cse-cic-ids2018-v2"
UNSW, TON = "nf-unsw-nb15-v2", "nf-ton-iot-v2"


def _why(status: str) -> dict[str, Any]:
    return {
        "name": f"idea {status}",
        "mechanism": "m",
        "predicts": "p",
        "weakened_by": "w",
        "status": status,
        "evidence_for": [{"id": "O1", "text": "some features point the other way"}],
        "evidence_against": [{"id": "O2", "text": "a paper disagrees"}],
    }


PROPOSAL: dict[str, Any] = {
    **{
        k: k
        for k in (
            "surprise", "distinguishing_observation", "novelty", "title", "question",
            "hypothesis", "prediction", "if_wrong",
        )
    },
    "explanations": [_why("supported"), _why("uncertain")],
    "min_gain": 0.02,
    "change": {"drop_features": ["f2", "f3"], "transform": "rank_per_network"},
}  # fmt: skip


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    loaded: list[str] = []

    def split(p: Path, which: str, feats: list[str]) -> pd.DataFrame:
        loaded.append(str(p))
        return _frame(str(p), which)

    for mod in (ai_experiment, discovery_agent):
        monkeypatch.setattr(mod, "_prepared", lambda root: ({n: Path(n) for n in DIRS}, FEATS))
        monkeypatch.setattr(mod, "_split", split)
    monkeypatch.setattr(discovery_agent.Tools, "overview", lambda self: {"results": 0.1963})
    monkeypatch.setattr(discovery_agent, "_live", lambda q: [])
    monkeypatch.setattr(ai_experiment, "SEEDS", (42, 43))
    col = "Main finding (authors, with page)"
    pd.DataFrame(
        {"Study": ["A 2026", "B 2025"], col: ["TTL reverses", "labels shift"], "Limitation": "x"}
    ).to_csv(tmp_path / "map.csv", index=False)
    (tmp_path / "loaded").write_text("")
    monkeypatch.setattr(discovery_agent, "LOADED", loaded, raising=False)
    return tmp_path


def _script(monkeypatch: pytest.MonkeyPatch, turns: list[Any]) -> list[str]:
    prompts: list[str] = []
    it = iter(turns)

    def ask(task: str, system: str, prompt: str) -> Any:
        prompts.append(prompt)
        return next(it)

    monkeypatch.setattr(discovery_agent, "_local_model", lambda: (ask, "scripted"))
    return prompts


def _turn(action: str, **args: Any) -> dict[str, Any]:
    return {"thinking": "t", "action": action, "args": args}


def _go(lab: Path, **kw: Any) -> dict[str, Any]:
    return discovery_agent.investigate(lab, lab / "o", lab, lab / "map.csv", HIDDEN, **kw)


LOOK = [_turn("directions"), _turn("search_papers", query="ttl reverses")]


def _review(verdict: str, claim: str = "correct", **kw: Any) -> dict[str, Any]:
    claims = [{"claim": "c", "id": "O1", "verdict": claim, "why": "y"}]
    tests = [{"explanation": e["name"], "tested_by": "transform"} for e in PROPOSAL["explanations"]]
    return {"tests": tests, "claims": claims, "objections": ["too vague"], "verdict": verdict, **kw}


OK = _review("accept", objections=[])


def test_a_wrong_claim_always_blocks_and_objections_reach_the_researcher(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    propose = _turn("propose", **PROPOSAL)
    rounds = [_review("accept", "wrong"), "nonsense", _review("revise", "wrong"), _review("revise")]
    prompts = _script(monkeypatch, [*LOOK, *(x for r in rounds for x in (propose, r))])
    assert _go(lab)["turns"] == 6
    assert "wrong: c (O1): y" in prompts[4]  # the first researcher sees the reviewer's reason
    body = json.loads((lab / "o" / "protocol_v1.json").read_text())["body"]
    assert body["open_objections_from_review"] == ["too vague"]


def test_early_objections_ask_for_a_revision(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    propose = _turn("propose", **PROPOSAL)
    _script(monkeypatch, [*LOOK, propose, _review("revise"), propose, OK])
    assert _go(lab)["turns"] == 4


def test_an_experiment_that_does_not_test_its_idea_is_sent_back(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    propose = _turn("propose", **PROPOSAL)
    half = [{"explanation": "idea supported", "tested_by": "transform"},
            {"explanation": "idea uncertain", "tested_by": "none"}]  # fmt: skip
    gap = "no part of the change tests the explanation 'idea uncertain'"
    accept = _review("accept", objections=[], tests=half)
    prompts = _script(monkeypatch, [*LOOK, *[propose, accept] * 3])
    _go(lab)
    assert gap in prompts[4]
    body = json.loads((lab / "o" / "protocol_v1.json").read_text())["body"]
    assert body["experiment_gaps"] == [gap]  # after the last round the researcher sees it


def test_near_copies_and_predictions() -> None:
    tools = object.__new__(discovery_agent.Tools)
    tools.feats = ["a", "b", "c"]
    tools.train = {"n": pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 9], "c": [4, 1, 3, 2]})}
    got = tools.near_copies({"drop_features": ["a"]})
    assert [(c["removed"], c["kept"]) for c in got] == [("a", "b")]
    r = {"verdict": "accept", "claims": [
        {"claim": "prediction", "verdict": "not_shown"}, {"claim": "a fact", "verdict": "not_shown"}
    ]}  # fmt: skip
    kept = discovery_agent.review(lambda *_: r, PROPOSAL, {"O0": 1, "O1": 1, "O2": 1}, [], [])
    assert [c["claim"] for c in kept["claims"]] == ["a fact"]


def test_whole_loop_from_question_to_recommendation(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = _script(monkeypatch, [*LOOK, _turn("propose", **PROPOSAL), OK])
    r = _go(lab)
    assert r["protocol_version"] == 1 and r["turns"] == 3
    # the hidden network was neither loaded nor named to the model
    assert HIDDEN not in discovery_agent.LOADED and HIDDEN not in "".join(prompts)
    with pytest.raises(PermissionError):
        ai_experiment.run(lab / "o", 1, lab)
    discovery.decide(lab / "o", 1, "approved", "PI", "fine")
    res = ai_experiment.run(lab / "o", 1, lab)
    assert res["fits"] == 4 * 2 * (2 + 2 + 3)  # networks x seeds x (base, proposed, parts, random)
    assert res["outcome"]["per_network"][HIDDEN]["hidden_from_model"]
    good = {
        "conclusion": "c", "status": "uncertain", "unexpected": "u", "remaining_uncertainty": "r",
        "action": "new_test", "reason": "x", "next_question": "q",
    }  # fmt: skip
    odd = {**good, "conclusion": "it rose by 0.98765"}
    _script(monkeypatch, [odd] * 3)
    doc = discovery_agent.conclude(lab / "o", 1)
    assert doc["conclusion_by_model"] and doc["numbers_code_could_not_find"] == ["0.98765"]
    _script(monkeypatch, [{**good, "action": "party"}, odd, good])
    doc = discovery_agent.conclude(lab / "o", 1)
    assert doc["conclusion_by_model"] == good and doc["decisions_by_actor"]["researcher"]
    with pytest.raises(FileExistsError):
        _go(lab)


def test_a_proposal_sent_back_gets_a_new_version(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    propose = _turn("propose", **PROPOSAL)
    _script(monkeypatch, [*LOOK, propose, OK])
    _go(lab)
    better = _turn("propose", **{**PROPOSAL, "change": {"transform": "log1p"}})
    prompts = _script(monkeypatch, [_turn("class_mix", network=UNSW), better, OK])
    o = lab / "o"
    r = discovery_agent.revise(lab, o, lab, lab / "map.csv", 1, "Yusuf", "it cannot test the idea")
    assert r["protocol_version"] == 2 and "it cannot test the idea" in prompts[0]
    assert json.dumps(PROPOSAL) in prompts[0]  # the whole proposal, not only its first lines
    saved = json.loads((o / "investigation.json").read_text())
    assert [s["id"] for s in saved["steps"]] == [f"O{i}" for i in range(7)]
    assert len(saved["reviews"]) == 2
    with pytest.raises(PermissionError):
        ai_experiment.run(o, 1, lab)


def test_the_hidden_network_and_bad_calls_are_refused(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = [
        _turn("class_mix", network=HIDDEN),
        _turn("feature_values", feature="nope"),
        _turn("relation", network=UNSW),
        _turn("delete_everything"),
        "not an object",
        _turn("directions"),
        _turn("directions"),
    ]
    _script(monkeypatch, turns)
    r = _go(lab, max_steps=len(turns))
    assert r["stopped"] == "no usable proposal" and not (lab / "o" / "protocol_v1.json").exists()
    steps = json.loads((lab / "o" / "investigation.json").read_text())["steps"][1:]
    assert ["error" in s["answer"] for s in steps] == [True] * 5 + [False, True]


def test_one_broken_reply_is_survived_and_three_stop_the_loop(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [None, *LOOK, None, None, None, _turn("directions")]

    def ask(task: str, system: str, prompt: str) -> Any:
        if (r := replies.pop(0)) is None:
            raise RuntimeError("not JSON")
        return r

    monkeypatch.setattr(discovery_agent, "_local_model", lambda: (ask, "scripted"))
    assert _go(lab)["turns"] == 2 and len(replies) == 1


def test_only_numbers_no_answer_shows_are_pointed_out() -> None:
    seen = {"O1": [0.41, 0.52, 0.9445], "O12": "paper"}
    feats = [*FEATS, "UP_TO_128"]

    def odd(text: str) -> list[str]:
        p = copy.deepcopy(PROPOSAL)
        p["explanations"][0]["evidence_for"] = [{"id": "O1", "text": text}]
        assert discovery_agent.check_proposal(p, seen | {"O2": ""}, feats, {"search_papers"}) == []
        return discovery_agent.numbers_to_check(p, seen, feats)

    assert odd("UP_TO_128 on nb15: 0.41-0.52, so 94.45% (O12)") == []
    assert odd("AUC 0.77 in 2022") == ["0.77", "2022"]


def test_tools_compute_from_the_visible_networks(lab: Path) -> None:
    t = discovery_agent.Tools(lab, lab, lab / "map.csv", HIDDEN)
    d = t.directions()
    assert d["columns"][:2] == [UNSW, TON]
    assert d["f2"][0] < 0.3 and d["f2"][1] > 0.7
    assert t.family_direction(UNSW, "f0")["dos"]["chance_higher_than_benign"] > 0.7
    assert abs(t.relation(UNSW, "f0", "f1")["attack"]) < 0.3
    assert t.search_papers("does TTL reverse")["read_in_full_by_project"][0]["study"] == "A 2026"


def test_a_proposal_needs_real_sources_and_a_runnable_change() -> None:
    seen = {"O1": {"auc": 0.4091}, "O2": "paper"}
    ok = {"search_papers"}

    def problems(p: dict[str, Any], used: set[str] = ok) -> str:
        return " ".join(discovery_agent.check_proposal(p, seen, FEATS, used))

    assert problems(PROPOSAL) == ""
    assert "search for papers" in problems(PROPOSAL, set())
    p = copy.deepcopy(PROPOSAL)
    p["explanations"][0]["evidence_for"] = [{"id": "O9", "text": "x"}]
    assert "O9" in problems(p)
    assert "two explanations" in problems({**PROPOSAL, "explanations": [_why("supported")]})
    assert "min_gain" in problems({**PROPOSAL, "min_gain": True})


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"code": "import os"},
        {"keep_features": ["f0"], "drop_features": ["f1"]},
        {"drop_features": FEATS},
        {"keep_features": ["f99"]},
        {"transform": "magic"},
        {"new_features": [{"name": "_y", "op": "ratio", "a": "f0", "b": "f1"}]},
        {"new_features": [{"name": "r", "op": "power", "a": "f0", "b": "f1"}]},
    ],
)
def test_changes_that_cannot_run_are_refused(change: dict[str, Any]) -> None:
    assert ai_experiment.check_change(change, FEATS)


def test_attack_families_become_classes_and_benign_stays_zero() -> None:
    df = pd.DataFrame({"_class": ["BENIGN", "DoS", "dos", "xss"], "_y": [0, 1, 1, 1]})
    y = ai_experiment._target(df, {"labels": "attack_families"})
    assert y.tolist() == [0, 1, 1, 2] and ai_experiment._target(df, {}).tolist() == [0, 1, 1, 1]


def test_too_many_fits_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    c = {"drop_features": ["f0"], "sources": "average_of_source_models", "threshold": "half"}
    assert "fits needed" in ai_experiment.check_change(c, FEATS)[0]


def test_change_is_applied_per_network_without_labels() -> None:
    df = _frame(UNSW, "train")
    new = [{"name": "r", "op": "ratio", "a": "f0", "b": "f1"}]
    change = {"keep_features": ["f0"], "new_features": new, "transform": "zscore_per_network"}
    x, cols = ai_experiment.apply_change(df, change, FEATS)
    assert cols == ["f0", "r"] and np.allclose(x[cols].mean(), 0, atol=1e-9)
    y, _ = ai_experiment.apply_change(df.assign(_y=0, _class="?"), change, FEATS)
    pd.testing.assert_frame_equal(x[cols], y[cols])


def _report(base: list[float], prop: list[float], rnd: float) -> dict[str, Any]:
    def arm(v: list[float]) -> dict[str, Any]:
        keys = ("macro_f1", "auc", "attack_recall", "false_positive_rate")
        return {
            "duplicate_share": 0.0,
            "seeds": {s: dict.fromkeys(keys, x) for s, x in enumerate(v)},
        }

    arms = {"baseline": arm(base), "proposed": arm(prop), "random_0": arm([rnd] * len(base))}
    cells = {HIDDEN: {"constant_macro_f1": 0.45, "arms": arms}}
    return {"hidden": HIDDEN, "min_gain": 0.02, "stopped": None, "cells": cells}


@pytest.mark.parametrize(
    ("prop", "rnd", "label"),
    [
        ([0.60, 0.61, 0.62, 0.60, 0.61], 0.5, "positive"),
        ([0.60, 0.61, 0.62, 0.60, 0.61], 0.7, "inconclusive"),
        ([0.51, 0.51, 0.51, 0.51, 0.51], 0.4, "inconclusive"),
        ([0.40, 0.41, 0.42, 0.40, 0.41], 0.3, "negative"),
    ],
)
def test_outcome_rule(prop: list[float], rnd: float, label: str) -> None:
    assert ai_experiment.outcome(_report([0.5] * 5, prop, rnd))["label"] == label


def test_a_run_stopped_by_the_limit_is_inconclusive(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _script(monkeypatch, [*LOOK, _turn("propose", **PROPOSAL), OK])
    _go(lab)
    discovery.decide(lab / "o", 1, "approved", "PI", "fine")
    monkeypatch.setattr(ai_experiment, "MAX_FITS", 5)
    r = ai_experiment.run(lab / "o", 1, lab)
    assert r["fits"] == 5 and r["outcome"]["label"] == "inconclusive" and "limit" in r["stopped"]


def test_a_stopped_run_starts_again_once_but_a_finished_one_does_not(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _script(monkeypatch, [*LOOK, _turn("propose", **PROPOSAL), OK])
    _go(lab)
    o = lab / "o"
    discovery.decide(o, 1, "approved", "PI", "fine")
    with pytest.raises(ValueError, match="never started"):
        ai_experiment.run(o, 1, lab, restart="x")
    with monkeypatch.context() as m:

        def stop(*a: Any) -> float:
            raise KeyboardInterrupt

        m.setattr(ai_experiment, "choose_threshold", stop)
        with pytest.raises(KeyboardInterrupt):
            ai_experiment.run(o, 1, lab)
    with pytest.raises(PermissionError):
        ai_experiment.run(o, 1, lab)
    r = ai_experiment.run(o, 1, lab, restart="too many threads")
    assert r["stopped"] is None and (o / "ai_v1_stopped1").is_dir()
    assert "too many threads" in (o / "research_log.jsonl").read_text()
    with pytest.raises(ValueError, match="already has a result"):
        ai_experiment.run(o, 1, lab, restart="again")


def test_a_restart_still_needs_the_approval(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _script(monkeypatch, [*LOOK, _turn("propose", **PROPOSAL), OK])
    _go(lab)
    (lab / "o" / "ai_v1").mkdir()
    with pytest.raises(PermissionError):
        ai_experiment.run(lab / "o", 1, lab, restart="x")


def test_explain_with_the_model_needs_the_papers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="evidence-map"):
        discovery.explain(tmp_path, tmp_path, use_llm=True)

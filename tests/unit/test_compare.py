"""Phase 6 Step 22 harness, with a scripted model and the offline scholarly fakes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cyberlab_orchestrator.offline import offline_responder
from cyberlab_verify import compare
from tests.fixtures.fakes import fake_gateway, fake_scholar

GOOD = {
    "decision": "ALREADY_ANSWERED",
    "rationale": "Prior work answers it.",
    "closest_prior_work": [
        {
            "title": "Deep learning for network intrusion detection on CIC-IDS2017",
            "year": 2021,
            "doi": "10.1000/real.one",
        }
    ],  # fmt: skip
    "claims": [
        {"claim": "Deep models were studied on CIC-IDS2017.", "source": "10.1000/real.one"},
        {"claim": "A made-up result.", "source": "10.9999/invented.by.llm"},
        {"claim": "Common knowledge.", "source": "none"},
    ],
    "proposed_test": None,
    "novelty": 1,
}


def scripted(critic: str = "revise") -> Any:
    def answer(task: str, system: str, prompt: str) -> str:
        if task == "compare.record":
            return json.dumps(GOOD)
        if task == "compare.queries":
            return json.dumps({"queries": ["intrusion detection CIC-IDS2017"]})
        if task == "compare.novelty":
            return json.dumps({"papers": [], "already_answered_by": ["10.1000/real.one"],
                               "novelty": 1, "note": "n"})  # fmt: skip
        if task == "compare.citations":
            return json.dumps({"claims": [{"n": 0, "support": "supported", "why": "w"}]})
        if task == "compare.critic":
            return json.dumps({"verdict": critic, "objections": ["check it"]})
        return offline_responder(task, system, prompt)

    return answer


def _run(tmp: Path, approach: str, critic: str = "revise") -> dict[str, Any]:
    return compare.run_one(
        tmp / approach,
        approach,
        "Is the KDD Cup 1999 dataset still "
        "suitable for evaluating intrusion detectors?",  # fmt: skip
        llm=fake_gateway(scripted(critic)),
        scholar=fake_scholar(),
    )


def test_check_record() -> None:
    assert compare.check_record(GOOD) == []
    assert compare.check_record("text")
    bad = {**GOOD, "decision": "MAYBE", "novelty": 7}
    assert len(compare.check_record(bad)) == 2
    open_ = {**GOOD, "decision": "OPEN_WORTH_TESTING"}
    assert compare.check_record(open_) == [
        "OPEN_WORTH_TESTING needs a proposed_test with hypothesis, data, model, metric, fails_if"
    ]


@pytest.mark.parametrize("approach", compare.APPROACHES)
def test_every_approach_completes_and_logs(tmp_path: Path, approach: str) -> None:
    m = _run(tmp_path, approach)
    assert m["completed"], m["problems"]
    tasks = [c["task"] for c in m["calls"]]
    assert tasks.count("compare.record") >= 1 and m["model_calls"] <= compare.MAX_CALLS
    searched = any(t["tool"].startswith("search.") for t in m["tool_calls"])
    assert searched == (approach in ("A2", "A4"))  # A3/A4-N search inside the literature agent
    if approach == "A1":
        assert tasks == ["compare.record"] and m["tool_calls"] == []
    if approach in ("A3", "A4", "A4-N"):
        assert {"orchestrator.plan", "literature.matrix", "gap.analysis"} <= set(tasks)
    assert ("compare.novelty" in tasks) == (approach == "A4")
    if approach.startswith("A4"):
        steps = json.loads((tmp_path / approach / "steps.json").read_text())
        support = {c["n"]: c["support"] for c in steps["citations"]}
        assert support == {0: "supported", 1: "source not found", 2: "no source given"}
        assert tasks.count("compare.critic") == 2 and len(steps["revisions"]) == 1


def test_a4_stops_when_the_critic_accepts(tmp_path: Path) -> None:
    m = _run(tmp_path, "A4", critic="accept")
    assert [c["task"] for c in m["calls"]].count("compare.record") == 1


def test_records_are_never_rerun(tmp_path: Path) -> None:
    _run(tmp_path, "A1")
    with pytest.raises(FileExistsError):
        _run(tmp_path, "A1")


def test_over_budget_is_kept_as_incomplete(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(compare, "MAX_CALLS", 2)
    m = _run(tmp_path, "A4")
    assert not m["completed"] and "BudgetExceeded" in m["error"]
    assert (tmp_path / "A4" / "run.json").exists()


def test_paid_model_is_refused(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    m = compare.run_one(tmp_path / "x", "A1", "Some research question here")
    assert not m["completed"] and "local model" in m["error"]


def test_plan_runs_ablation_only_on_its_cases() -> None:
    tasks = {"development": [], "evaluation": [{"id": f"E{i}"} for i in range(1, 5)],
             "novelty_ablation_cases": ["E2"]}  # fmt: skip
    todo = compare.plan(tasks, "evaluation", 3, list(compare.APPROACHES))
    assert len(todo) == 4 * 4 * 3 + 3
    assert {q for a, q, _ in todo if a == "A4-N"} == {"E2"}
    assert todo == compare.plan(tasks, "evaluation", 3, list(compare.APPROACHES))


def test_an_interrupted_record_is_kept_not_redone(tmp_path: Path) -> None:
    task = tmp_path / "tasks.json"
    task.write_text(json.dumps({"development": [{"id": "D1", "question": "Some question here"}],
                                "evaluation": []}))  # fmt: skip
    folder = tmp_path / "out" / "A1" / "D1" / "r1"
    folder.mkdir(parents=True)
    (folder / "answered").touch()  # killed after the model had answered, before run.json
    got = compare.run_all(task, tmp_path / "out", "development", 1, ["A1"])
    assert got == {"A1": {"attempted": 1, "completed": 0, "tokens": 0, "calls": 0}}
    assert "interrupted" in json.loads((folder / "run.json").read_text())["error"]


def test_a_second_copy_is_refused(tmp_path: Path) -> None:
    import fcntl

    task = tmp_path / "tasks.json"
    task.write_text(json.dumps({"development": [], "evaluation": []}))
    out = tmp_path / "out"
    out.mkdir()
    with (out / ".lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already running"):
            compare.run_all(task, out, "development", 1, ["A1"])


def test_a_record_without_a_claim_file_is_left_alone(tmp_path: Path) -> None:
    task = tmp_path / "tasks.json"
    task.write_text(json.dumps({"development": [{"id": "D1", "question": "Some question here"}],
                                "evaluation": []}))  # fmt: skip
    folder = tmp_path / "out" / "A1" / "D1" / "r1"
    folder.mkdir(parents=True)
    old = json.dumps({"approach": "A1", "completed": True, "tokens": 9, "model_calls": 1})
    (folder / "run.json").write_text(old)
    compare.run_all(task, tmp_path / "out", "development", 1, ["A1"])
    assert (folder / "run.json").read_text() == old
    with pytest.raises(FileExistsError):
        compare.run_one(folder, "A1", "Some question here")


def test_novelty_check_sees_papers_the_agents_did_not_find(
    tmp_path: Path, monkeypatch: Any
) -> None:
    run = compare.Run(tmp_path, "Some research question here", fake_gateway(scripted()),
                      fake_scholar())  # fmt: skip
    pool = [{"title": f"Pool {i}", "doi": f"10.1/{i}", "abstract": ""} for i in range(20)]
    new = [{"title": "New", "doi": "10.2/new", "abstract": ""}]
    monkeypatch.setattr(run, "search", lambda q: new)
    compare._novelty(run, {"closest_prior_work": [{"title": "Pool 9"}]}, pool)
    titles = [p["title"] for p in run.steps["novelty_candidates"]]
    assert titles[:2] == ["Pool 9", "New"] and len(titles) == 12


def test_the_paper_a_question_cites_is_looked_up(tmp_path: Path, monkeypatch: Any) -> None:
    from cyberlab_verify import literature_search

    full = "A Short Title: With a Much Longer Subtitle About Intrusion Detection Systems"
    monkeypatch.setattr(literature_search, "_openalex", lambda *a: [
        {"title": "Something else", "year": 2020, "doi": None, "abstract": ""},
        {"title": full, "year": 2010, "doi": None, "abstract": "text"}])  # fmt: skip
    base = scripted("accept")

    def answer(task: str, system: str, prompt: str) -> str:
        if task == "compare.cited":
            return json.dumps({"works": [{"title": "A Short Title", "year": 2010}]})
        return str(base(task, system, prompt))

    m = compare.run_one(tmp_path / "r", "A4", "Some research question here",
                        llm=fake_gateway(answer), scholar=fake_scholar())  # fmt: skip
    assert m["completed"], m["problems"]
    steps = json.loads((tmp_path / "r" / "steps.json").read_text())
    assert [w["title"] for w in steps["cited_works"]] == [full]


def test_a_wrong_field_gets_one_repair(tmp_path: Path) -> None:
    def model(answers: list[Any]) -> Any:
        return fake_gateway(lambda task, system, prompt: json.dumps(answers.pop(0)))

    bad = {**GOOD, "novelty": 0}
    m = compare.run_one(tmp_path / "a", "A1", "Some research question here", llm=model([bad, GOOD]))
    assert m["completed"] and m["model_calls"] == 2
    m = compare.run_one(tmp_path / "b", "A1", "Some research question here", llm=model([bad, bad]))
    assert not m["completed"] and m["model_calls"] == 2


@pytest.mark.parametrize("approach", ["A2", "A3", "A4"])
def test_a_refused_search_waits_and_never_answers_without_papers(
    tmp_path: Path, monkeypatch: Any, approach: str
) -> None:
    naps: list[float] = []
    monkeypatch.setattr(compare.time, "sleep", naps.append)
    scholar = fake_scholar()
    works, refusals = scholar.client.get, [2]

    def get(url: str, **kw: Any) -> Any:
        if "openalex" in url and refusals[0] > 0:
            refusals[0] -= 1
            return httpx.Response(429, headers={"Retry-After": "300"})
        return works(url, **kw)

    monkeypatch.setattr(scholar.client, "get", get)
    q = "Is the KDD Cup 1999 dataset still suitable for evaluating intrusion detectors?"
    m = compare.run_one(tmp_path / "a", approach, q, fake_gateway(scripted()), scholar)
    assert m["completed"] and naps == [301, 301] and m["waited_seconds"] == 602

    refusals[0] = 1000
    scholar.client.get = get
    m = compare.run_one(tmp_path / "b", approach, q, fake_gateway(scripted()), scholar)
    assert not m["completed"] and "SearchRefused" in m["error"]


def test_a_start_stopped_before_any_answer_is_started_again(
    tmp_path: Path, monkeypatch: Any
) -> None:
    task = tmp_path / "tasks.json"
    task.write_text(json.dumps({"development": [{"id": "D1", "question": "Some research question here"}],
                                "evaluation": []}))  # fmt: skip
    folder = tmp_path / "out" / "A1" / "D1" / "r1"
    folder.mkdir(parents=True)
    (folder / "claimed").touch()

    def child(cmd: list[str], check: bool) -> None:
        compare.run_one(Path(cmd[3]), cmd[4], cmd[5], llm=fake_gateway(scripted()))

    monkeypatch.setattr(compare.subprocess, "run", child)
    got = compare.run_all(task, tmp_path / "out", "development", 1, ["A1"])
    assert got["A1"]["attempted"] == got["A1"]["completed"] == 1
    assert (folder.parent / "stopped-r1-1" / "claimed").exists()
    assert (folder / "answered").exists()


def test_a_file_without_questions_is_an_error(tmp_path: Path) -> None:
    f = tmp_path / "t.json"
    f.write_text('{"development": [], "evaluation": []}')
    with pytest.raises(ValueError, match="no evaluation questions"):
        compare.run_all(f, tmp_path / "out")

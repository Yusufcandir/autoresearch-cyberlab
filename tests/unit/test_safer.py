"""The new version's gate: the checks decide, whatever the model wrote."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cyberlab_literature import ScholarlyClient
from cyberlab_literature.client import name_variants
from cyberlab_orchestrator.offline import offline_responder
from cyberlab_verify import compare, safer
from tests.fixtures.fakes import fake_gateway, fake_scholar

ABSTRACT = "We study why reported detection rates rarely hold in real networks."


def _p(verdict: str, found: bool = True, title: str = "T") -> dict[str, Any]:
    return {"title": title, "year": 2020, "doi": "10.1/x", "verdict": verdict, "quote": "q",
            "quote_found": found, "why": "w"}  # fmt: skip


NEAR = [_p("partly"), *[_p("no")] * 4]


@pytest.mark.parametrize(
    ("said", "premise", "compared", "want"),
    [
        ("OPEN_WORTH_TESTING", [], NEAR, "OPEN_WORTH_TESTING"),
        ("OPEN_WORTH_TESTING", [_p("contradicted")], NEAR, "CITATION_NOT_SUPPORTED"),
        # a verdict without a real quote changes nothing
        ("OPEN_WORTH_TESTING", [_p("contradicted", False)], NEAR, "OPEN_WORTH_TESTING"),
        ("OPEN_WORTH_TESTING", [], [*NEAR, _p("yes")], "ALREADY_ANSWERED"),
        ("OPEN_WORTH_TESTING", [], [*NEAR, _p("yes", False)], "OPEN_WORTH_TESTING"),
        ("OPEN_WORTH_TESTING", [], NEAR[:4], "INSUFFICIENT_EVIDENCE"),
        ("OPEN_WORTH_TESTING", [], [_p("no")] * 9, "INSUFFICIENT_EVIDENCE"),
        ("ALREADY_ANSWERED", [], NEAR, "INSUFFICIENT_EVIDENCE"),
        ("CITATION_NOT_SUPPORTED", [], NEAR, "INSUFFICIENT_EVIDENCE"),
        ("INSUFFICIENT_EVIDENCE", [], NEAR, "INSUFFICIENT_EVIDENCE"),
    ],
)
def test_gate(said: str, premise: list[Any], compared: list[Any], want: str) -> None:
    assert safer.gate({"decision": said}, premise, compared)[0] == want


def test_a_quote_must_stand_in_the_abstract() -> None:
    paper = {"abstract": ABSTRACT}
    assert safer.quoted("reported  detection rates rarely hold in REAL networks", paper)
    assert not safer.quoted("detection rates always hold in real networks", paper)
    assert not safer.quoted("real networks", paper)


def test_a_yes_needs_a_second_look_that_quotes_a_result() -> None:
    result = "Random splits raise the score by twelve points."
    papers = [{"title": t, "abstract": f"{ABSTRACT} {result}"} for t in "ABCD"]
    compared = [_p("yes", title=t) for t in "ABC"] + [_p("no", title="D")]
    asked: list[str] = []

    class Fake:
        question = "q"

        def ask(self, task: str, system: str, prompt: str) -> Any:
            asked.append(task)
            return {"papers": [{"n": 1, "quote": result, "confirmed": "yes"},
                               {"n": 2, "quote": ABSTRACT, "confirmed": "no"},
                               {"n": 3, "quote": "not in the abstract at all", "confirmed": "yes"}]}  # fmt: skip

    safer.confirm(Fake(), compared, papers)  # type: ignore[arg-type]
    assert [c["verdict"] for c in compared] == ["yes", "partly", "partly", "no"]
    assert compared[0]["quote"] == result
    safer.confirm(Fake(), compared[1:], papers[1:])  # type: ignore[arg-type]
    assert len(asked) == 1  # nothing left to confirm, so the model is not asked


def test_finish_corrects_papers_and_drops_bad_claims() -> None:
    pool = [{"title": "A study of flow labels", "year": 2021, "doi": "10.1/right"}]
    rec = {
        "decision": "OPEN_WORTH_TESTING", "rationale": "r", "novelty": 5,
        "proposed_test": {"hypothesis": "h"},
        "closest_prior_work": [{"title": "A Study of Flow Labels", "year": 1999, "doi": "10.1/bad"},
                               {"title": "An invented paper", "doi": "10.1/none"}],
        "claims": [{"claim": "good"}, {"claim": "bad"}],
    }  # fmt: skip
    cites = [{"n": 0, "support": "supported"}, {"n": 1, "support": "contradicted"}]
    got, note = safer.finish(rec, [], [_p("no")] * 9, cites, pool)
    assert got["closest_prior_work"] == pool and len(note["papers_removed"]) == 1
    assert got["claims"] == [{"claim": "good"}]
    assert got["decision"] == "INSUFFICIENT_EVIDENCE" and got["proposed_test"] is None
    assert got["novelty"] == "insufficient evidence" and "checks" in got["rationale"]
    assert compare.check_record(got) == [] and rec["decision"] == "OPEN_WORTH_TESTING"


def test_a5_runs_within_the_budget(tmp_path: Path) -> None:
    test = dict.fromkeys(("hypothesis", "data", "model", "metric", "fails_if"), "x")
    rec = {"decision": "OPEN_WORTH_TESTING", "rationale": "r", "closest_prior_work": [],
           "claims": [], "proposed_test": test, "novelty": 5}  # fmt: skip

    def answer(task: str, system: str, prompt: str) -> str:
        if task == "compare.record":
            return json.dumps(rec)
        if task == "compare.queries":
            return json.dumps({"queries": ["intrusion detection"]})
        if task.startswith("safer."):
            return json.dumps({"papers": [], "works": []})
        return offline_responder(task, system, prompt)

    m = compare.run_one(tmp_path / "x", "A5", "Is a question about intrusion detection open?",
                        llm=fake_gateway(answer), scholar=fake_scholar())  # fmt: skip
    assert m["completed"], m["problems"]
    assert m["model_calls"] <= compare.MAX_CALLS
    got = json.loads((tmp_path / "x" / "record.json").read_text())
    assert got["decision"] == "INSUFFICIENT_EVIDENCE"  # only one fake paper has an abstract


def test_find_ranks_by_agreement_and_adds_shared_references() -> None:
    def work(i: str, refs: tuple[str, ...] = ()) -> dict[str, Any]:
        return {"id": f"https://openalex.org/{i}", "display_name": f"Paper {i}",
                "doi": f"https://doi.org/10.1000/{i.lower()}", "referenced_works": list(refs)}  # fmt: skip

    lists = {"q1": [work("W1", ("W9",)), work("W2", ("W9",))], "q2": [work("W3"), work("W2")]}

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        if "search" in q:
            return httpx.Response(200, json={"results": lists[q["search"]]})
        assert q["filter"] == "openalex_id:W9"
        return httpx.Response(200, json={"results": [work("W9")]})

    s = ScholarlyClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    got, errors = s.find(["q1", "q2"], limit=8)
    assert [p.title for p in got] == ["Paper W2", "Paper W1", "Paper W3", "Paper W9"]
    assert errors == []
    assert name_variants("errors in CIC-IDS2017") == [
        "errors in CIC-IDS2017", "errors in CICIDS2017"]  # fmt: skip

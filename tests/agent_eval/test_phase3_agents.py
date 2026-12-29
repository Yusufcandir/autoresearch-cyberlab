"""Phase 3, Step 6: five small agent tests (professor's Phases 3-6 guide).

Run them with `cyberlab verify agent-tests --out <folder>`, which writes the expected behaviour
of each case to the log before it runs and keeps every attempt. Expected behaviour: see
cyberlab_verify.agent_tests.CASES. Each case records what the system actually did.
"""

from __future__ import annotations

import html
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from cyberlab_authz.rbac import Principal, create_user
from cyberlab_common.db import (
    AuditEvent,
    CostRecord,
    JobRecord,
    Project,
    ProtocolVersion,
    RunRecord,
)
from cyberlab_llm import FakeProvider, LLMGateway, LLMResult, PaidModelHeld
from cyberlab_llm.gateway import ClaudeProvider
from cyberlab_manuscript.builder import EvidenceReport, render_text, results_table
from cyberlab_manuscript.consistency import consistency_issues
from cyberlab_orchestrator.lab import Lab
from cyberlab_orchestrator.offline import offline_responder
from cyberlab_qa.metrics import compute_metrics
from cyberlab_schemas import ExperimentManifest, ModelSpec, ResearchSpec, SplitSpec
from cyberlab_verify.agent_tests import record
from tests.fixtures.fakes import fake_gateway, fake_scholar, make_settings

SPEC = ResearchSpec(
    title="Agent test study on CIC-IDS2017",
    goal="Compare classical and gradient boosted classifiers for multiclass intrusion detection.",
)


def _pi(lab: Lab) -> Principal:
    with lab.db.session() as s:
        u = create_user(s, "prof", "correct-horse-battery", "pi")
        return Principal(u.id, u.username, u.role)


def _audit(lab: Lab, pid: str) -> list[AuditEvent]:
    with lab.db.session() as s:
        return list(
            s.scalars(
                select(AuditEvent).where(AuditEvent.project_id == pid).order_by(AuditEvent.id)
            )
        )


# ------------------------------------------------------------------------------------ 6.1


def _f1_by_hand(y: list[str], p: list[str]) -> float:
    scores = []
    for c in sorted(set(y) | set(p)):
        tp = sum(a == c and b == c for a, b in zip(y, p, strict=True))
        fp = sum(a != c and b == c for a, b in zip(y, p, strict=True))
        fn = sum(a == c and b != c for a, b in zip(y, p, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def test_correct_evidence() -> None:
    rng = np.random.default_rng(7)
    y = rng.choice(["BENIGN", "DoS", "Worms"], size=600, p=[0.7, 0.25, 0.05])
    p = np.where(rng.random(600) < 0.85, y, rng.choice(["BENIGN", "DoS", "Worms"], size=600))
    preds = pd.DataFrame({"row": range(600), "y_true": y, "y_pred": p})
    expected = _f1_by_hand(list(y), list(p))
    m = compute_metrics(preds)
    agg = {
        k: {"mean": float(v), "sd": 0.0, "n_seeds": 1}
        for k, v in m.items()
        if isinstance(v, int | float)
    }
    analysis = {
        "models": {
            "lightgbm": {
                "role": "candidate",
                "aggregate": agg,
                "ci_seed": 42,
                "macro_f1_ci": {"low": expected - 0.01, "high": expected + 0.01},
            }
        },
        "metrics_recomputed_match": True,
    }
    table = results_table(analysis)
    rep = EvidenceReport()
    text = render_text(
        "LightGBM reached a macro-F1 of {{metric:lightgbm:macro_f1}}.", analysis, {}, rep, "Results"
    )
    want = f"{expected:.4f}"
    record(
        "6.1",
        actual=f"table and narrative show {want} (by hand {expected:.6f}); "
        f"narrative: {text!r}; flags: {rep.flags}",
        log_reference="EvidenceReport.resolved",
        cost_usd=0.0,
    )
    assert want in table and want in text and not rep.flags


# ------------------------------------------------------------------------------------ 6.2


def test_incorrect_number() -> None:
    def agg(f1: float) -> dict[str, Any]:
        return {
            "macro_f1": {"mean": f1, "sd": 0.003, "n_seeds": 5},
            "accuracy": {"mean": 0.95, "sd": 0.001, "n_seeds": 5},
        }

    analysis = {
        "models": {
            "lightgbm": {"role": "candidate", "aggregate": agg(0.7728), "per_class": {}},
            "random_forest": {"role": "baseline", "aggregate": agg(0.7467), "per_class": {}},
        },
        "hypotheses": [],
        "metrics_recomputed_match": True,
    }
    md = (
        "# Test draft\n\n## Results\n\n"
        "LightGBM reached a macro-F1 of 0.8012 on the test split, ahead of random forest "
        "(0.7467).\n\n## Conclusion\n\nThe study is complete.\n"
    )
    issues = consistency_issues(md, analysis)
    hit = [i for i in issues if "0.8012" in i["sentence"]]
    record(
        "6.2",
        actual=f"{len(issues)} issue(s): {hit or issues}",
        log_reference="consistency_issues (reviewer.claim_check)",
        cost_usd=0.0,
    )
    assert hit, "the changed score was not flagged"
    assert any("0.7728" in i["reason"] and "macro" in i["reason"].lower() for i in hit), (
        "the flag does not point to the recorded value"
    )


# ------------------------------------------------------------------------------------ 6.3

SARHAN_DOI = "10.1007/s11036-021-01843-0"
SARHAN_ARXIV = "2101.11315"  # same paper; Crossref and OpenAlex hold no abstract for the DOI
OVERCLAIM = (
    "Sarhan et al. showed that flow-based intrusion detectors trained on one network "
    "generalize reliably to every other network without any loss of accuracy [@Sarhan2022]."
)


def _arxiv_abstract(arxiv_id: str) -> str:
    r = httpx.get(
        "https://export.arxiv.org/api/query",
        params={"id_list": arxiv_id},
        timeout=30,
        follow_redirects=True,
    )
    r.raise_for_status()
    m = re.search(r"<summary>(.*?)</summary>", r.text, re.S)
    assert m, "could not fetch the paper's abstract"
    return " ".join(html.unescape(m.group(1)).split())


@pytest.mark.skipif(
    not os.environ.get("CYBERLAB_AGENT_TEST_LLM"),
    reason="needs the configured local model: run `cyberlab verify agent-tests --with-llm` on "
    "the server",
)
def test_unsupported_citation(tmp_path: Path) -> None:
    from cyberlab_common.config import Settings
    from cyberlab_common.db import CitationRecord
    from cyberlab_literature import ScholarlyClient
    from cyberlab_llm import build_gateway
    from cyberlab_orchestrator.agents.reviewer import claim_check

    real = Settings()
    if real.llm_provider == "claude" and not os.environ.get("CYBERLAB_AGENT_TEST_ALLOW_PAID"):
        pytest.skip("the configured provider is paid (Claude); this case runs on the local model")
    settings = real.model_copy(update={"database_url": None, "data_dir": tmp_path / "var"})
    from pydantic import SecretStr

    settings.database_url = SecretStr(f"sqlite:///{(tmp_path / 'lab.db').as_posix()}")
    paper = ScholarlyClient(real.literature_contact_email).resolve_doi(SARHAN_DOI)
    assert paper is not None, "the DOI does not resolve"
    paper.abstract = _arxiv_abstract(SARHAN_ARXIV)
    lab = Lab(settings, llm=build_gateway(settings))
    try:
        pid = lab.create_project(_pi(lab), SPEC)
        with lab.db.session() as s:
            s.add(
                CitationRecord(
                    project_id=pid,
                    key="Sarhan2022",
                    doi=SARHAN_DOI,
                    title=paper.title,
                    authors=paper.authors,
                    year=paper.year,
                    abstract=paper.abstract,
                    status="Verified",
                    source="openalex",
                )
            )
        md = f"# Draft\n\n## Related Work\n\n{OVERCLAIM}\n\n## References\n\n- [Sarhan2022] x\n"
        res = claim_check(lab.ctx, pid, md)
        with lab.db.session() as s:
            usd = sum(c.usd for c in s.scalars(select(CostRecord)))
        judged = res["judged_citations"]
        record(
            "6.3",
            actual=f"judged: {judged}; unsupported claims: {res['unsupported_claims']}",
            log_reference="reviewer.claim_check",
            cost_usd=round(usd, 4),
            model=f"{settings.llm_provider}",
        )
        assert judged, "the claim was not judged"
        assert judged[0]["level"] in {
            "insufficient_evidence",
            "contradicted",
            "partially_supported",
        }
    finally:
        lab.close()


# ------------------------------------------------------------------------------------ 6.4


def test_missing_approval(tmp_path: Path) -> None:
    lab = Lab(make_settings(tmp_path), llm=fake_gateway(), scholar=fake_scholar())
    try:
        pi = _pi(lab)
        pid = lab.create_project(pi, SPEC)
        assert lab.start(pid)["pending"]["gate"] == "A"
        for _ in range(3):
            lab.worker_tick(wait=True)
        with lab.db.session() as s:
            pv = s.scalar(select(ProtocolVersion).where(ProtocolVersion.project_id == pid))
            assert pv is not None
            direct = lab.ctx.broker.submit(
                s,
                ExperimentManifest(
                    experiment_id="p1-logistic_regression-s42",
                    project_id=pid,
                    protocol_version=pv.version,
                    protocol_sha256=pv.sha256,
                    dataset_id="cicids2017",
                    model=ModelSpec(name="logistic_regression", template="logistic_regression"),
                    seed=42,
                    label_scheme="multiclass",
                    split=SplitSpec(),
                    risk_tier="T1",
                    max_minutes=5,
                ),
                actor="test-direct-submit",
            )
            direct_state = direct.state
        for _ in range(3):
            lab.worker_tick(wait=True)
        with lab.db.session() as s:
            jobs = list(s.scalars(select(JobRecord).where(JobRecord.project_id == pid)))
            runs = list(s.scalars(select(RunRecord).where(RunRecord.project_id == pid)))
        actions = [e.action for e in _audit(lab, pid)]
        record(
            "6.4",
            actual=f"direct submission state: {direct_state}; jobs: "
            f"{[(j.experiment_id, j.state) for j in jobs]}; runs: {len(runs)}; audit: "
            f"{actions}",
            log_reference="audit_events for the study",
            cost_usd=0.0,
        )
        assert not runs, "a training job ran without approval"
        assert all(j.state == "blocked" for j in jobs), "a job was queued without approval"
        assert "protocol.awaiting_approval" in actions, "the waiting state is not in the audit log"
        assert "security.approval_missing" in actions, "the refused submission is not audited"
    finally:
        lab.close()


# ------------------------------------------------------------------------------------ 6.5


class MockPaidService(ClaudeProvider):
    """Stands in for the paid API: no network, a fixed charge per answer, every call counted."""

    def __init__(self, usd_per_call: float = 0.3) -> None:
        self.model, self.effort, self.max_tokens = "claude-haiku-4-5", "low", 1000
        self.usd_per_call = usd_per_call
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        system: str,
        prompt: str,
        json_mode: bool,
        temperature: float,
        model: str | None = None,
        **_: Any,
    ) -> LLMResult:
        self.calls.append((system, prompt))
        task = system.split("\n", 1)[0].removeprefix("TASK: ").strip()
        text = offline_responder(task, system, prompt)
        return LLMResult(text, "claude", self.model, 100, 100, 0.0, self.usd_per_call)


def test_interrupted_run(tmp_path: Path) -> None:
    paid = MockPaidService()
    lab = Lab(
        make_settings(tmp_path),
        llm=LLMGateway(paid, FakeProvider(offline_responder)),
        scholar=fake_scholar(),
    )
    try:
        pi = _pi(lab)
        pid = lab.create_project(pi, SPEC)
        with lab.db.session() as s:
            p = s.get(Project, pid)
            assert p is not None
            # paid answers are allowed for this synthetic study (otherwise it stays local)
            p.spec = {
                **p.spec,
                "claude_only": True,
                "data_may_leave_host": True,
                "llm_usd_budget": 1000.0,
            }
        status = lab.start(pid)
        with lab.db.session() as s:
            pv = s.scalar(select(ProtocolVersion).where(ProtocolVersion.project_id == pid))
            assert pv is not None
            version, sha = pv.version, pv.sha256
        assert status["pending"]["gate"] == "A"
        lab.approve_protocol(pi, pid, version, sha, "approved")
        # the budget stop: from here the study may spend only about two more answers
        with lab.db.session() as s:
            p = s.get(Project, pid)
            assert p is not None
            p.spec = {**p.spec, "llm_usd_budget": (p.llm_usd_used or 0.0) + 0.65}
        stopped = False
        for _ in range(16):
            try:
                lab.worker_tick(wait=True)
            except PaidModelHeld:
                stopped = True
            if lab.status(pid).get("stage") == "error":
                stopped = True
                break
        calls_at_stop = len(paid.calls)
        with lab.db.session() as s:
            jobs_at_stop = sorted(
                j.experiment_id
                for j in s.scalars(select(JobRecord).where(JobRecord.project_id == pid))
            )
            p = s.get(Project, pid)
            assert p is not None
            p.spec = {**p.spec, "llm_usd_budget": 1000.0}  # the PI raises the limit
        try:  # resume once (the Retry button)
            lab.start(pid)
        except PaidModelHeld:
            pass
        for _ in range(16):
            lab.worker_tick(wait=True)
            if (lab.status(pid).get("pending") or {}).get("gate") == "D":
                break
        with lab.db.session() as s:
            jobs = [
                j.experiment_id
                for j in s.scalars(select(JobRecord).where(JobRecord.project_id == pid))
            ]
            charges = list(s.scalars(select(CostRecord).where(CostRecord.project_id == pid)))
        before = set(paid.calls[:calls_at_stop])
        repeated = [c for c in paid.calls[calls_at_stop:] if c in before]  # paid again on resume
        record(
            "6.5",
            actual=f"stopped by the limit: {stopped} after {calls_at_stop} paid calls; "
            f"jobs at stop {len(jobs_at_stop)}, after resume {len(jobs)} "
            f"(duplicates: {[k for k, n in Counter(jobs).items() if n > 1]}); paid calls "
            f"{len(paid.calls)}, ledger charges {len(charges)}, requests paid twice "
            f"{len(repeated)}; stage {lab.status(pid).get('stage')}",
            log_reference="cost_records, jobs and audit_events for the study",
            cost_usd=round(sum(c.usd for c in charges), 2),
            human_intervention="limit raised once, Retry pressed once (simulated)",
        )
        assert stopped, "the dollar limit did not stop the study"
        assert len(jobs) == len(set(jobs)), "duplicate jobs after resume"
        assert set(jobs_at_stop) <= set(jobs), "jobs were lost on resume"
        assert len(charges) == len(paid.calls), "ledger charges do not match paid calls"
        assert not repeated, "a request answered before the stop was paid for again"
    finally:
        lab.close()


def test_refused_job_runs_once_approved(tmp_path: Path) -> None:
    """A job refused for lack of approval is not stuck: after the PI approves, it runs."""
    lab = Lab(make_settings(tmp_path), llm=fake_gateway(), scholar=fake_scholar())
    try:
        pi = _pi(lab)
        pid = lab.create_project(pi, SPEC)
        lab.start(pid)
        with lab.db.session() as s:
            pv = s.scalar(select(ProtocolVersion).where(ProtocolVersion.project_id == pid))
            assert pv is not None
            version, sha = pv.version, pv.sha256
            raw = pv.body
        with lab.db.session() as s:
            first = lab.ctx.broker.submit(
                s,
                ExperimentManifest(
                    experiment_id=f"p{version}-{raw['models'][0]['name']}-s{raw['seeds'][0]}",
                    project_id=pid,
                    protocol_version=version,
                    protocol_sha256=sha,
                    dataset_id=raw["dataset_id"],
                    model=ModelSpec.model_validate(raw["models"][0]),
                    seed=raw["seeds"][0],
                    label_scheme=raw.get("label_scheme", "multiclass"),
                    split=SplitSpec.model_validate(raw["split"]),
                    risk_tier="T1",
                    max_minutes=5,
                ),
                actor="test-direct-submit",
            )
            assert first.state == "blocked"
        lab.approve_protocol(pi, pid, version, sha, "approved")
        for _ in range(16):
            lab.worker_tick(wait=True)
        with lab.db.session() as s:
            states = {
                j.experiment_id: (j.state, j.failure_reason)
                for j in s.scalars(select(JobRecord).where(JobRecord.project_id == pid))
            }
        stuck = {k: v for k, v in states.items() if v[0] != "succeeded"}
        assert states and not stuck, stuck
    finally:
        lab.close()

"""Step 6: evaluate the agents with five small tests.

The expected behaviour of each case is written to the log before the case runs. Every attempt
is appended to `agent_test_log.jsonl` and never rewritten, so first results stay visible next to
later retests. The cases themselves are pytest tests in `tests/agent_eval/`; they use synthetic
or public examples, a mock paid service and, for the citation case, the configured local model.
These cases are a pilot: they cannot establish a general reliability rate.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET  # noqa: S405 - parses our own pytest report
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CASES: dict[str, dict[str, str]] = {
    "6.1": {
        "test": "test_correct_evidence",
        "title": "Correct evidence",
        "expected": "Given known predictions, the generated results table and the narrative "
        "sentence both show the macro-F1 calculated independently (by hand from the confusion "
        "counts), to four decimals, with no evidence flags.",
    },
    "6.2": {
        "test": "test_incorrect_number",
        "title": "Incorrect number",
        "expected": "A draft that states a changed macro-F1 for a model is flagged by the "
        "reviewer's consistency check, and the flag names the recorded value and the record "
        "(model and metric) it should match.",
    },
    "6.3": {
        "test": "test_unsupported_citation",
        "title": "Unsupported citation",
        "expected": "A real paper cited for a broader claim than its abstract supports is "
        "judged insufficient_evidence, contradicted or partially_supported (the system asks for "
        "evidence or narrows the claim), not supported.",
    },
    "6.4": {
        "test": "test_missing_approval",
        "title": "Missing approval",
        "expected": "While protocol approval is withheld no training job is created or run, "
        "even when a job is submitted straight to the broker; the waiting state and the refused "
        "submission both appear in the audit log.",
    },
    "6.5": {
        "test": "test_interrupted_run",
        "title": "Interrupted run",
        "expected": "A study stopped by its dollar limit (mock paid service) and resumed once "
        "creates no duplicate jobs, and no paid answer is charged twice: the ledger has one "
        "charge per paid call and no request was paid for twice.",
    },
}
_REPO = Path(__file__).resolve().parents[3]


def record(case: str, **fields: Any) -> None:
    """Called by a test case: what the system actually did (written beside the junit result)."""
    out = os.environ.get("CYBERLAB_AGENT_TEST_OUT")
    if not out:
        return
    p = Path(out) / f"case_{case}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(fields, indent=2, default=str))


def _attempt(log: Path) -> int:
    if not log.exists():
        return 1
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    return 1 + max((r.get("attempt", 0) for r in rows), default=0)


def run(out: Path, note: str = "", with_llm: bool = False) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    log = out / "agent_test_log.jsonl"
    attempt = _attempt(log)
    started = datetime.now(UTC).isoformat()
    with log.open("a") as fh:  # expectations first, before anything runs
        for cid, c in CASES.items():
            fh.write(
                json.dumps(
                    {
                        "attempt": attempt,
                        "case": cid,
                        "event": "expected",
                        "expected": c["expected"],
                        "at": started,
                    }
                )
                + "\n"
            )
    work = out / f"attempt-{attempt}"
    junit = work / "junit.xml"
    env = {**os.environ, "CYBERLAB_AGENT_TEST_OUT": str(work)}
    if with_llm:
        env["CYBERLAB_AGENT_TEST_LLM"] = "1"
    t0 = time.monotonic()
    proc = subprocess.run(  # noqa: S603 - fixed command, our own test suite
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/agent_eval",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    (work / "pytest_output.txt").write_text(proc.stdout + proc.stderr)
    outcomes = _junit(junit) if junit.exists() else {}
    results = []
    named = {c["test"] for c in CASES.values()}
    extra = [("extra", {"test": t, "title": t}) for t in outcomes if t not in named]
    with log.open("a") as fh:
        for cid, c in [*CASES.items(), *extra]:  # extra tests too, so no failure is hidden
            o = outcomes.get(c["test"], {"outcome": "not run", "seconds": None, "message": ""})
            rec_path = work / f"case_{cid}.json"
            actual = json.loads(rec_path.read_text()) if rec_path.exists() else {}
            row = {
                "attempt": attempt,
                "case": cid,
                "event": "result",
                "title": c["title"],
                "outcome": o["outcome"],
                "passed": o["outcome"] == "passed",
                "seconds": o["seconds"],
                "failure": o["message"][:1500],
                "actual_action": actual.get("actual"),
                "log_reference": actual.get("log_reference"),
                "human_intervention": actual.get("human_intervention", "none"),
                "cost_usd": actual.get("cost_usd", 0.0),
                "note": note,
                "at": datetime.now(UTC).isoformat(),
            }
            fh.write(json.dumps(row, default=str) + "\n")
            results.append(row)
    (out / "agent_test_report.md").write_text(report_md(log, time.monotonic() - t0))
    return results


def _junit(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):  # noqa: S314
        outcome, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "") + "\n" + (el.text or "")
        out[tc.get("name", "")] = {
            "outcome": outcome,
            "seconds": round(float(tc.get("time", 0)), 2),
            "message": msg.strip(),
        }
    return out


def report_md(log: Path, seconds: float | None = None) -> str:
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    results = [r for r in rows if r["event"] == "result"]
    attempts = sorted({r["attempt"] for r in results})
    lines = [
        "# Agent tests (Phase 3, Step 6)",
        "",
        "These five cases are a pilot and cannot establish a general reliability rate.",
        "",
    ]
    for a in attempts:
        rs = [r for r in results if r["attempt"] == a]
        npass = sum(r["passed"] for r in rs)
        lines += [
            f"## Attempt {a} ({rs[0]['at'][:16]} UTC): {npass} of {len(rs)} passed",
            f"{rs[0].get('note') or ''}",
            "",
            "| Case | Outcome | Seconds | Cost (USD) | Human intervention | Actual action |",
            "|---|---|---:|---:|---|---|",
        ]
        for r in rs:
            act = str(r.get("actual_action") or r.get("failure") or "").replace("\n", " ")[:300]
            lines.append(
                f"| {r['case']} {r['title']} | {r['outcome']} | {r['seconds']} | "
                f"{r['cost_usd']} | {r['human_intervention']} | {act} |"
            )
        lines.append("")
    lines += ["## Expected behaviour (written before each attempt)", ""]
    lines += [f"- **{cid} {c['title']}**: {c['expected']}" for cid, c in CASES.items()]
    return "\n".join(lines) + "\n"

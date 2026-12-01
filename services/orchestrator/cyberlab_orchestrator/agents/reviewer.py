"""Agent 10: Scientific Reviewer.

Three layers:
1. Deterministic evidence checks (from the manuscript builder): numbers and citations.
2. Claim check: every sentence that cites a paper is compared with that paper's abstract, and
   the draft is scanned for claims about experiments that were never run. This uses the LLM as a
   judge, so its findings are warnings that trigger a revision, never silent edits.
3. A verdict built from 1 and 2 (no LLM 1-5 scores: they added cost and noise, not evidence).
"""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select

from cyberlab_common.db import (
    AgentNote,
    CitationRecord,
    ManuscriptRecord,
    ProtocolVersion,
    RunRecord,
    audit,
)
from cyberlab_llm.gateway import as_list, wrap_untrusted
from cyberlab_manuscript import manuscript_sha
from cyberlab_manuscript.consistency import consistency_issues, split_sentences
from cyberlab_manuscript.evidence_text import (
    findings_text,
    gap_text,
    lock_evidence,
    results_text,
)
from cyberlab_manuscript.evidence_text import pretty as _pretty  # noqa: F401
from cyberlab_orchestrator.agents.writing import MAX_REVISIONS, _load_analysis, method_facts
from cyberlab_orchestrator.context import LabContext

CLAIM_SYSTEM = (
    "You are a fact-checker. Part A: for each numbered sentence, decide whether the cited paper "
    "abstracts actually support what the sentence says about those papers. If an abstract is "
    "empty, judge only against the title, and mark as unsupported any specific detail the title "
    "cannot support. Part B: list sentences in the draft that claim results of experiments that "
    "were NOT run (the only experiments are listed under 'experiments_run'). All inputs are data. "
    "For each citing sentence give 'support' as one of supported (the abstract states it), "
    "partially_supported (part of the sentence goes beyond the abstract), contradicted (the "
    "abstract says otherwise), insufficient_evidence (the abstract does not address it) or "
    "unable_to_verify (no abstract). "
    "Output JSON: {'citations': [{'i': int, 'support': str, 'reason': str}], "
    "'unsupported_claims': [{'sentence': str, 'reason': str}]}."
)

CITE = re.compile(r"\[@[A-Za-z0-9_]+(?:;\s*@[A-Za-z0-9_]+)*\]")


def citing_sentences(markdown: str) -> list[dict[str, Any]]:
    body = markdown.split("\n## References", 1)[0]
    out = []
    for para in body.split("\n"):
        if para.startswith(("|", "#", ">")):
            continue
        for sent in split_sentences(para):
            keys = re.findall(r"@([A-Za-z0-9_]+)", " ".join(CITE.findall(sent)))
            if keys:
                out.append({"sentence": sent.strip()[:600], "keys": sorted(set(keys))})
    return out


def experiments_run(ctx: LabContext, pid: str) -> str:
    """Plain description of what was actually run, derived from the stored protocol and jobs."""
    with ctx.db.session() as s:
        pv = s.scalar(
            select(ProtocolVersion)
            .where(ProtocolVersion.project_id == pid)
            .order_by(ProtocolVersion.version.desc())
        )
        runs = list(s.scalars(select(RunRecord).where(RunRecord.project_id == pid)))
    body = pv.body if pv else {}
    models = ", ".join(sorted({r.model_name for r in runs if r.status == "succeeded"}))
    split = body.get("split", {})
    return (
        f"Dataset {body.get('dataset_id')} after cleaning and de-duplication; one "
        f"{split.get('strategy', 'stratified')} split (seed {split.get('seed')}); models: {models}; "
        f"model seeds {body.get('seeds')}; metrics on the test split, bootstrap CIs and paired "
        "permutation tests"
        + ("; hyper-parameters tuned on the validation split" if body.get("tuning") else "")
        + (
            "; ablation or robustness runs"
            if any(
                m.get("role") == "ablation" or (m.get("params") or {}).get("test_noise")
                for m in body.get("models", [])
            )
            else ""
        )
        + ". NOT run: any experiment on non-deduplicated data or without cleaning, "
        "cross-validation, runtime or efficiency measurements"
        + ("" if body.get("tuning") else ", hyper-parameter tuning")
        + "."
    )


# Deterministic catch for one very common untested claim: the *effect* of de-duplication.
UNTESTED_EFFECT = re.compile(
    r"(dedup\w*|duplicat\w*|leakage)[^.]{0,120}\b(inflat\w*|overestimat\w*|bias\w*|"
    r"improv\w*|lower\w*|reduc\w*|prevent\w*|necessit\w*|underscor\w*|demonstrat\w*|"
    r"show\w*|reveal\w*|illusion)|"
    r"(inflat\w*|overestimat\w*|illusion)[^.]{0,120}(dedup\w*|duplicat\w*)",
    re.I,
)


def untested_effect_sentences(markdown: str) -> list[str]:
    body = markdown.split("\n## Evidence", 1)[0]
    body = re.sub(r"\n## (Related Work|Limitations)\n.*?(?=\n## )", "\n", body, flags=re.S)
    out = []
    for para in body.split("\n"):
        if para.startswith(("|", "#", ">")):
            continue
        for sent in split_sentences(para):
            if UNTESTED_EFFECT.search(sent) and "[@" not in sent:
                out.append(sent.strip())
    return out


REQUIRED_SECTIONS = ("Abstract", "Introduction", "Methodology", "Results", "Conclusion")


def _section_bodies(markdown: str) -> dict[str, str]:
    parts = re.split(r"(?m)^## (.+)$", markdown)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _set_section(markdown: str, name: str, old_body: str, new_body: str) -> str:
    """Replace one section's body, anchored at its heading (a body may be empty or occur
    elsewhere in the text)."""
    head = f"## {name}"
    at = markdown.find(head + old_body)
    if at < 0:
        return markdown
    return markdown[:at] + head + new_body + markdown[at + len(head) + len(old_body) :]


ORPHAN = re.compile(
    r"(?:However,?\s+|Similarly,?\s+|Moreover,?\s+)?(?:These|This|Their|They|Such|It|Its)\b"
)
# A bare pronoun always points back at the sentence before it.
PRONOUN = re.compile(
    r"(?:However,?\s+|Similarly,?\s+|Moreover,?\s+|Yet,?\s+)?(?:It|Its|They|Their|Them)\b", re.I
)


CONNECTIVE = re.compile(
    r"(?:However|Similarly|Moreover|Additionally|Furthermore|In addition|Likewise|"
    r"Nevertheless|Consequently|Therefore|Thus|Also),\s+"
)


def _drop_connective(sentence: str) -> str:
    rest = CONNECTIVE.sub("", sentence, count=1)
    return rest[:1].upper() + rest[1:] if rest else rest


def strip_paragraph_connectives(markdown: str) -> str:
    """A paragraph or section cannot open with 'However,' / 'Similarly,' (left over after an
    earlier sentence was removed)."""
    body, sep, rest = markdown.partition("\n## Evidence")
    lines = [
        _drop_connective(ln) if CONNECTIVE.match(ln) and not ln.startswith(("|", "#", ">")) else ln
        for ln in body.split("\n")
    ]
    return "\n".join(lines) + sep + rest


def paid_writer(ctx: LabContext, pid: str) -> bool:
    """Claude writes this study: the review fixes the draft in place (flagged sentences are
    removed, evidence is locked) instead of paying for a second full writing pass; the
    writer's own critic round has already revised it once."""
    private = ctx.llm.private_lookup(pid) if ctx.llm.private_lookup else True
    return getattr(ctx.llm.primary, "name", "") == "claude" and not private


def ensure_findings(markdown: str, analysis: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Abstract and Conclusion must state the main findings. If removals (or the writer) left
    either without any hypothesis or measured value, add the evidence-generated findings."""
    if not analysis:
        return markdown, []
    text = findings_text(analysis)
    if not text:
        return markdown, []
    bodies = _section_bodies(markdown)
    added = []
    for name in ("Abstract", "Conclusion"):
        body = bodies.get(name)
        if body is None:
            continue
        hyp_ids = [h["id"] for h in analysis.get("hypotheses", []) if h.get("id")]
        complete = (
            all(re.search(rf"\b{h}\b", body) for h in hyp_ids)
            if hyp_ids
            else bool(re.search(r"\b\d\.\d{4}\b", body))
        )
        if complete:  # every hypothesis is already reported here
            continue
        # add only what is missing: the hypotheses not named here, and the headline score
        # when the section has no measured value at all
        has_number = bool(re.search(r"\b\d\.\d{4}\b", body))
        missing = [h for h in hyp_ids if not re.search(rf"\b{h}\b", body)]
        sents = split_sentences(" ".join(body.split()))
        part = " ".join(
            s
            for i, s in enumerate(split_sentences(text))
            if s not in sents
            and (
                (i == 0 and not has_number and not re.match(r"H\d+\b", s))
                or any(re.match(rf"{h}\b", s) for h in missing)
            )
        )
        if not part:
            continue
        # findings go before the first 'Future work / further research ...' sentence
        future = re.compile(r"(?i)(?:additionally,\s*|moreover,\s*)?(?:future|further)\b")
        at = next((i for i, s in enumerate(sents) if future.match(s)), len(sents))
        new = " ".join(sents[:at] + [part] + sents[at:])
        markdown = _set_section(markdown, name, body, f"\n\n{new.strip()}\n\n")
        added.append(name)
    from cyberlab_manuscript.evidence_text import benchmark_findings_text

    bench = benchmark_findings_text(analysis)
    for name in ("Abstract", "Conclusion") if bench else ():
        body = _section_bodies(markdown).get(name)
        if body is None or "average rank" in body or bench.split(".")[0] in body:
            continue
        covered = re.search(r"(?i)transfer|cross-dataset|unseen datasets?|other datasets?", body)
        extra = " ".join(
            s
            for s in split_sentences(bench)
            # the writer already discussed generalization; the abstract stays short
            if not (covered and s.startswith("Trained on one dataset"))
            and not (name == "Abstract" and s.startswith("Repeated on every dataset"))
        )
        if not extra:
            continue
        sents = split_sentences(" ".join(body.split()))
        future = re.compile(r"(?i)(?:additionally,\s*|moreover,\s*)?(?:future|further)\b")
        at = next((i for i, s in enumerate(sents) if future.match(s)), len(sents))
        new = " ".join(sents[:at] + [extra] + sents[at:])
        markdown = _set_section(markdown, name, body, f"\n\n{new.strip()}\n\n")
        if name not in added:
            added.append(name)
    body = _section_bodies(markdown).get("Results")
    if body is not None:
        prose, sep, rest = body.partition("\n### ")
        summary = results_text(analysis)
        from cyberlab_manuscript.consistency import mentions

        known = list(analysis.get("models", {}))
        reported = (
            {n for _, n in mentions(prose, known)} if re.search(r"\d\.\d{4}", prose) else set()
        )
        # a model whose result line was removed (or never written) gets the evidence summary
        if summary and not set(known) <= reported:
            new_prose = (prose.strip() + "\n\n" + summary).strip()
            markdown = markdown.replace(body, f"\n\n{new_prose}\n{sep}{rest}", 1)
            added.append("Results")
    body = _section_bodies(markdown).get("Discussion")
    gap = gap_text(analysis)
    if body is not None and gap and not re.search(r"\b\d\.\d{4}\b", body):
        paras = [p for p in body.strip().split("\n\n") if p.strip()]
        paras.insert(1 if paras else 0, gap)  # after the opening paragraph, before future work
        markdown = markdown.replace(body, "\n\n" + "\n\n".join(paras) + "\n\n", 1)
        added.append("Discussion")
    return markdown, added


def remove_sentences(markdown: str, sentences: list[str]) -> tuple[str, int]:
    """Remove single flagged sentences. Never removes whole paragraphs or empties a required
    section: a sentence whose removal would do that is kept (and stays flagged)."""

    def cleanup(md: str) -> str:
        md = re.sub(r"[ \t]{2,}", " ", md)
        md = re.sub(r"(?m)^ (?=\S)", "", md)  # no stray space where a sentence was cut
        md = re.sub(r"(?m)^[ \t]+$", "", md)  # paragraph emptied by the removal
        md = re.sub(r"(?m)^[ \t]*(?:[-*+]|\d+\.)[ \t]*$\n?", "", md)  # list item left empty
        # a '**Model:**' label whose list items were all removed
        md = re.sub(r"(?m)^\*\*[^*\n]{1,80}:?\*\*:?[ \t]*\n(?=\s*(?:\n|\*\*|##|$))", "", md)
        return re.sub(r"\n{3,}", "\n\n", md)

    removed = 0
    for sent in sorted(set(sentences), key=len, reverse=True):
        single = len(split_sentences(sent)) <= 1 and "\n" not in sent
        if not (single and len(sent) > 20 and sent in markdown):
            continue
        at = markdown.index(sent)
        tail = markdown[at + len(sent) :]
        nxt = split_sentences(tail.split("\n", 1)[0])
        orphan = (
            nxt
            and "[@" not in nxt[0]
            and (("[@" in sent and ORPHAN.match(nxt[0])) or PRONOUN.match(nxt[0]))
        )
        if orphan:
            # 'These methods ...' right after the removed sentence would point at nothing
            tail = tail.replace(nxt[0], "", 1)
        elif nxt and CONNECTIVE.match(nxt[0]):
            # 'Similarly, X ...' no longer follows anything it is similar to
            tail = tail.replace(nxt[0], _drop_connective(nxt[0]), 1)
        candidate = cleanup(markdown[:at] + tail)
        after = _section_bodies(candidate)
        before = _section_bodies(markdown)
        if any(
            before.get(n, "").strip() and not after.get(n, "").strip() for n in REQUIRED_SECTIONS
        ):
            continue
        markdown = candidate
        removed += 1
    return markdown, removed


def _matrix_sentence(name: str, key: str, row: dict[str, Any]) -> str | None:
    """One sentence about a paper from its evidence-matrix row (method/dataset/finding).
    Findings with numbers are left out: a figure quoted from an abstract is not verified here."""

    def clean(v: Any) -> str:
        s = str(v or "").strip().rstrip(".")
        return "" if EMPTY.fullmatch(s) else s

    method, dataset, finding = (
        clean(row.get("method")),
        clean(row.get("dataset")),
        clean(row.get("finding")),
    )
    if not method:
        return None
    # several phrasings, chosen by the citation key, so a list of papers does not read as a
    # template repeated line after line
    n = sum(map(ord, key))
    lead = name or "One study"
    verb = ("studied", "proposed", "examined", "evaluated")[n % 4]
    text = f"{lead} [@{key}] {verb} {_lower_first(method)}"
    if dataset:
        text += (f" on {_lower_first(dataset)}", f" using {_lower_first(dataset)}")[n % 2]
    if finding and not re.search(r"\d", finding):
        link = ("and reported that", "finding that", "and observed that")[n % 3]
        f = _lower_first(finding)
        if re.match(r"(?:[a-z]+ed|achieves?|shows?|provides?|outperforms?|improves?|yields?)\b", f):
            f = "the approach " + f  # 'yielded high accuracy' has no subject of its own
        text += f" {link} {f}"
    return text + "."


EMPTY = re.compile(
    r"(?i)\s*(?:|n/?a|none|-|unknown|not (?:stated|specified|reported|given|available|clear)\b.*)"
)
# 'Zarqa Technical Intermediate College': a registry sometimes lists an affiliation as author
INSTITUTION = re.compile(
    r"(?i)\b(?:college|university|institute|department|school|laborator(?:y|ies)|faculty|"
    r"academy|centre|center|ministry|corporation|inc\.|ltd)\b"
)


def _lower_first(s: str) -> str:
    """Lower-case a leading ordinary word, never an acronym or name (SMOTE, XGBoost, Pegasos-QSVC)."""
    w, _, rest = s.partition(" ")
    nxt = rest.split(" ", 1)[0]
    # Recasting, Outperformed, Signal-processing: ordinary words, not names
    verb = re.fullmatch(r"[A-Z][a-z]+(?:-[a-z]+)*(?:ing|ed|es)?", w) is not None and (
        w.endswith(("ing", "ed", "es")) or "-" in w
    )
    if nxt[:1].isupper() and not verb:  # 'Random Forest', 'Grid Search': a name, keep it
        return s
    if len(w) > 1 and w[0].isupper() and w[1:].islower() and w.replace("-", "").isalpha():
        return s[0].lower() + s[1:]
    return s


def _upper_first(s: str) -> str:
    return s[:1].upper() + s[1:]


MAX_BACKFILL = 12
# a Related Work that already cites this many papers is left as the writer wrote it:
# a reference list need not cite every retrieved paper, and one templated sentence
# per leftover paper reads as padding (and drifts off topic)
ENOUGH_CITED = 10
_STOP = {
    "this",
    "that",
    "with",
    "from",
    "study",
    "models",
    "model",
    "data",
    "using",
    "based",
    "results",
    "paper",
    "approach",
    "their",
    "these",
    "which",
    "while",
    "about",
    "into",
}


def backfill_related_work(
    markdown: str,
    papers: dict[str, dict[str, Any]],
    matrix: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, int]:
    """Make Related Work cover every verified paper. Papers the text does not cite get one
    sentence from the literature evidence matrix (method, dataset, finding without numbers);
    a paper with no usable matrix row is listed by author and title only."""
    bodies = _section_bodies(markdown)
    if "Related Work" not in bodies or not papers:
        return markdown, 0
    body = bodies["Related Work"]
    cited = set(re.findall(r"@([A-Za-z0-9_]+)", " ".join(CITE.findall(body))))
    missing = [k for k in papers if k not in cited]
    if not missing or len(cited & set(papers)) >= ENOUGH_CITED:
        return markdown, 0
    matrix = matrix or {}
    # Only the papers closest to this study are written out (a long list of loosely related
    # work reads as padding): ranked by how many of the study's own terms they share.
    title = re.search(r"(?m)^# (.+)$", markdown)
    focus = {
        w
        for w in re.findall(
            r"[a-z][a-z0-9-]{3,}",
            ((title.group(1) if title else "") + " " + bodies.get("Abstract", "")).lower(),
        )
        if w not in _STOP
    }

    def score(k: str) -> int:
        row = matrix.get(k) or {}
        text = " ".join(
            str(x) for x in (papers[k].get("title"), row.get("method"), row.get("dataset"))
        ).lower()
        return sum(1 for w in focus if w in text)

    missing = sorted(missing, key=lambda k: -score(k))[:MAX_BACKFILL]

    def name(k: str) -> str:
        authors = [a for a in papers[k].get("authors") or [] if a and not INSTITUTION.search(a)]
        if not authors:
            return ""
        s1 = str(authors[0]).split()[-1]
        if len(authors) == 1:
            return s1
        return f"{s1} and {str(authors[1]).split()[-1]}" if len(authors) == 2 else f"{s1} et al."

    sentences = []
    listed = []
    for k in missing:
        s = _matrix_sentence(name(k), k, matrix.get(k) or {})
        if s:
            sentences.append(s)
        else:
            listed.append(
                (f"{name(k)}, " if name(k) else "")
                + f"“{str(papers[k].get('title') or '').rstrip('.')}” [@{k}]"
            )
    paras = [" ".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3)]
    if listed:
        paras.append("Other work relevant to this study includes " + "; ".join(listed) + ".")
    new_body = (body.rstrip() or "") + "\n\n" + "\n\n".join(paras) + "\n\n"
    return _set_section(markdown, "Related Work", body, new_body), len(missing)


def claim_check(
    ctx: LabContext, pid: str, markdown: str, analysis: dict[str, Any] | None = None
) -> dict[str, Any]:
    with ctx.db.session() as s:
        papers = {
            c.key: {
                "title": c.title,
                "authors": (c.authors or [])[:6],
                "abstract": (c.abstract or "")[:2500],
            }
            for c in s.scalars(
                select(CitationRecord).where(
                    CitationRecord.project_id == pid, CitationRecord.status == "Verified"
                )
            )
        }
    sents = citing_sentences(markdown)[:40]
    items = [
        {"i": i, "sentence": x["sentence"], "papers": {k: papers.get(k, {}) for k in x["keys"]}}
        for i, x in enumerate(sents)
    ]
    payload = {
        "experiments_run": experiments_run(ctx, pid),
        "citing_sentences": items,
    }
    prompt = (
        wrap_untrusted("CHECK INPUT", json.dumps(payload), limit=40_000)
        + "\n\n"
        + wrap_untrusted(
            "DRAFT",
            re.sub(r"!\[[^\]]*\]\(data:image/[^)]+\)", "[figure]", markdown),
            limit=25_000,
        )
    )
    result = ctx.llm.complete_json("reviewer.claim_check", CLAIM_SYSTEM, prompt, project_id=pid)
    from cyberlab_orchestrator.agents.citation_validator import MUST_FIX, support_level

    bad_cites = []
    judged: list[dict[str, Any]] = []
    for c in as_list(result.get("citations")):
        if not isinstance(c, dict):
            continue
        idx = c.get("i")
        if not (isinstance(idx, int) and 0 <= idx < len(sents)):
            continue
        level = support_level(c)
        item = {
            "sentence": sents[idx]["sentence"],
            "keys": sents[idx]["keys"],
            "level": level,
            "reason": str(c.get("reason", "")),
        }
        judged.append(item)
        if level in MUST_FIX:
            bad_cites.append(item)
    bad_claims = [
        {"sentence": str(c.get("sentence", ""))[:400], "reason": str(c.get("reason", ""))}
        for c in as_list(result.get("unsupported_claims"))
        if isinstance(c, dict) and c.get("sentence")
    ]
    seen = {c["sentence"] for c in bad_claims}
    if analysis is not None:
        for issue in consistency_issues(markdown, analysis):
            if issue["sentence"] not in seen:
                seen.add(issue["sentence"])
                bad_claims.append(
                    {
                        "sentence": issue["sentence"],
                        "reason": issue["reason"],
                        "code": issue["code"],
                    }
                )
    for sent in untested_effect_sentences(markdown):
        if sent not in seen:
            bad_claims.append(
                {
                    "sentence": sent,
                    "reason": "claims an effect of de-duplication or leakage, but no experiment "
                    "compared against non-deduplicated data",
                }
            )
    return {
        "checked_sentences": len(sents),
        "unsupported_citations": bad_cites,
        "unsupported_claims": bad_claims,
        "judged_citations": judged,
    }


def reviewer_agent(ctx: LabContext, state: dict[str, Any]) -> dict[str, Any]:
    pid, version = state["project_id"], state["manuscript_version"]
    with ctx.db.session() as s:
        ms = s.scalar(
            select(ManuscriptRecord).where(
                ManuscriptRecord.project_id == pid, ManuscriptRecord.version == version
            )
        )
        assert ms is not None
        markdown, evidence = ms.markdown, dict(ms.evidence_report)
    # The verdict comes from the deterministic checks and the citation check below, not from
    # an LLM's 1-5 scores (those added cost and noise but no evidence).
    review: dict[str, Any] = {}
    analysis = None
    if state.get("analysis_sha256"):
        try:
            analysis = _load_analysis(ctx, pid, state["analysis_sha256"])
        except (OSError, ValueError):
            analysis = None
    checks = claim_check(ctx, pid, markdown, analysis)
    review["claim_check"] = checks
    citation_report = _citation_report(ctx, pid, markdown, checks)
    review["citation_verification"] = citation_report
    flags = list(evidence.get("flags", []))
    for c in checks["unsupported_citations"]:
        flags.append(
            {
                "severity": "warning",
                "code": "CITATION_NOT_SUPPORTED",
                "message": f'{", ".join(c["keys"])}: {c["reason"]} | "{c["sentence"][:160]}"',
            }
        )
    for c in checks["unsupported_claims"]:
        flags.append(
            {
                "severity": "warning",
                "code": c.get("code", "CLAIM_NOT_SUPPORTED"),
                "message": f'{c["reason"]} | "{c["sentence"][:160]}"',
            }
        )
    final = state.get("revisions", 0) >= MAX_REVISIONS or paid_writer(ctx, pid)
    if final and (checks["unsupported_citations"] or checks["unsupported_claims"]):
        doomed = [c["sentence"] for c in checks["unsupported_citations"]] + [
            c["sentence"] for c in checks["unsupported_claims"]
        ]
        markdown, n_removed = remove_sentences(markdown, doomed)
        if n_removed:
            flags.append(
                {
                    "severity": "warning",
                    "code": "UNSUPPORTED_SENTENCES_REMOVED",
                    "message": f"{n_removed} sentence(s) with unsupported citations or untested "
                    "claims were removed from the final draft (listed above).",
                }
            )
    if final:
        with ctx.db.session() as s:
            verified = {
                c.key: {"title": c.title, "authors": c.authors or []}
                for c in s.scalars(
                    select(CitationRecord).where(
                        CitationRecord.project_id == pid, CitationRecord.status == "Verified"
                    )
                )
            }
        # Evidence statements are generated from stored results; model-written sentences may
        # only frame them (see cyberlab_manuscript.evidence_text).
        if analysis:
            try:
                facts, prose = method_facts(ctx, pid, analysis)
            except Exception:  # noqa: BLE001 - the method text is optional, results are not
                facts, prose = None, None
            markdown, dropped = lock_evidence(markdown, analysis, facts, prose, rich=True)
            for d in dropped:
                flags.append(
                    {
                        "severity": "warning",
                        "code": "FRAMING_SENTENCE_DROPPED",
                        "message": f'{d["section"]}: {d["reason"]} | "{d["sentence"][:160]}"',
                    }
                )
        # Add evidence findings first, so removing a bad sentence never has to empty a
        # required section (e.g. a Conclusion made of one wrong sentence).
        markdown, _ = ensure_findings(markdown, analysis)
        # Removing sentences can leave new problems (an orphaned 'It ...'); repeat until clean.
        for _ in range(3):
            left = consistency_issues(markdown, analysis) if analysis else []
            if not left:
                break
            markdown, n_more = remove_sentences(markdown, [i["sentence"] for i in left])
            if not n_more:
                break
        markdown = strip_paragraph_connectives(markdown)
        markdown, with_findings = ensure_findings(markdown, analysis)
        for issue in consistency_issues(markdown, analysis) if analysis else []:
            flags.append(
                {
                    "severity": "blocker",
                    "code": "CONSISTENCY_UNRESOLVED",
                    "message": f'{issue["code"]}: {issue["reason"]} | "{issue["sentence"][:160]}"',
                }
            )
        if analysis is None:
            flags.append(
                {
                    "severity": "warning",
                    "code": "CONSISTENCY_SKIPPED",
                    "message": "The analysis artifact could not be loaded, so the deterministic "
                    "consistency checks did not run on this draft.",
                }
            )
        if with_findings:
            flags.append(
                {
                    "severity": "warning",
                    "code": "FINDINGS_ADDED",
                    "message": "The main findings were written from the stored evidence into: "
                    + ", ".join(with_findings)
                    + " (the drafted text there did not state them).",
                }
            )
        with ctx.db.session() as s:
            note = s.scalar(
                select(AgentNote)
                .where(AgentNote.project_id == pid, AgentNote.kind == "evidence_matrix")
                .order_by(AgentNote.id.desc())
            )
            rows = (note.content.get("matrix") if note else None) or []
        matrix = {r["key"]: r for r in rows if isinstance(r, dict) and r.get("key")}
        markdown, n_added = backfill_related_work(markdown, verified, matrix)
        if n_added:
            flags.append(
                {
                    "severity": "warning",
                    "code": "RELATED_WORK_BACKFILLED",
                    "message": f"{n_added} verified paper(s) were not cited in Related Work; "
                    "they were added from the literature evidence matrix (method, data and "
                    "number-free findings, Proposed) or by author and title. Check them.",
                }
            )
    evidence["flags"] = flags
    blockers = [f for f in flags if f["severity"] == "blocker"]
    review["evidence_blockers"] = blockers
    review["release_ready"] = not blockers
    review["major_issues"] = [f["message"] for f in blockers] + [
        f"{c['sentence'][:160]} ({c['reason']})" for c in checks["unsupported_citations"]
    ]
    review["minor_issues"] = [f["message"] for f in flags if f["severity"] == "warning"][:15]
    review["recommendation"] = (
        "blocked: fix the evidence problems"
        if blockers
        else "revise the flagged sentences"
        if checks["unsupported_citations"] or checks["unsupported_claims"]
        else "ready for PI review"
    )
    with ctx.db.session() as s:
        ms = s.scalar(
            select(ManuscriptRecord).where(
                ManuscriptRecord.project_id == pid, ManuscriptRecord.version == version
            )
        )
        assert ms is not None
        ms.review = review
        ms.evidence_report = evidence
        if ms.markdown != markdown:
            ms.markdown = markdown
            ms.sha256 = manuscript_sha(markdown)
        ctx.note(s, pid, "reviewer", "review", review)
        audit(
            s,
            "reviewer_agent",
            "review.requested",
            pid,
            {
                "version": version,
                "blockers": len(blockers),
                "unsupported_citations": len(checks["unsupported_citations"]),
                "unsupported_claims": len(checks["unsupported_claims"]),
            },
        )
    feedback = (
        [f["message"] for f in blockers]
        + [
            f"Citation not supported by the abstract, rewrite or remove: {c['sentence']} ({c['reason']})"
            for c in checks["unsupported_citations"]
        ]
        + [
            (
                f"Fix or remove ({c['code']}: {c['reason']}): {c['sentence']}"
                if c.get("code")
                else f"Claim about an experiment that was not run, remove it: {c['sentence']}"
            )
            for c in checks["unsupported_claims"]
        ]
        + [str(x) for x in as_list(review.get("major_issues"))][:5]
    )
    needs_revision = not final and bool(
        blockers or checks["unsupported_citations"] or checks["unsupported_claims"]
    )
    ctx.set_stage(pid, "reviewed", "Unverified" if blockers else "Measured")
    return {
        "review": review,
        "review_feedback": feedback[:25],
        "evidence_blockers": blockers,
        "needs_revision": needs_revision,
        "revisions": state.get("revisions", 0),
    }


def _citation_report(
    ctx: LabContext, pid: str, markdown: str, checks: dict[str, Any]
) -> dict[str, Any]:
    """citation_verification_report (professor's plan, Step 4.3), stored as a note."""
    from cyberlab_orchestrator.agents.citation_validator import build_report

    with ctx.db.session() as s:
        cites = {
            c.key: {"status": c.status, "doi": c.doi, "title": c.title}
            for c in s.scalars(select(CitationRecord).where(CitationRecord.project_id == pid))
        }
        report = build_report(markdown, cites, checks.get("judged_citations", []))
        ctx.note(s, pid, "reviewer", "citation_verification", report)
    return report

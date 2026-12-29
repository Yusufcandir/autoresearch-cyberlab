"""Step 7: check what the manuscript actually says.

7.1 `evidence_table`: one row per claim (a sentence with a number or a verdict, abstract and
    conclusion first) with its location, exact text, the stored result each number comes from,
    a verification result and a suggested correction.
7.2 The same pass flags broad statements about new networks, hypothesis tags such as
    "H1 (supported)", and effects reported as significant whose interval includes zero; it also
    lists every interval the manuscript gives for one comparison, so two intervals show up.
7.3 `export_formats` renders Markdown, Word, LaTeX and the print page (PDF where a headless
    Chromium is installed) from one manuscript file; `format_check` then looks in each format
    for the abstract, table and conclusion numbers, placeholders, repeated text and figures.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from cyberlab_manuscript.consistency import UNRESOLVED, sections, split_sentences
from cyberlab_verify.reproduce import write_json

DATA_URI = re.compile(r"\(data:[^)]{50,}\)")
DECIMAL = re.compile(r"(?<![\w.])([+\-−]?)(\d+\.\d+(?:e[+\-−]?\d+)?)(?![\w.]*\d)")
COUNT = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d{3,})(?![\w.,]*\d)")
NOT_A_RESULT = re.compile(r"(?:Table|Figure|Fig\.|Section|seed|H|v|19|20)\s*$", re.I)
VERDICT = re.compile(
    r"\b(supported|not supported|significant\w*|exceed\w*|outperform\w*|best|ranked first|"
    r"higher|lower|lowered|drop\w*|fail\w*|loss)\b",
    re.I,
)
BROAD = re.compile(
    r"\b(?:all|any|every|other|new|unseen|real[- ]world|production|operational)\s+"
    r"(?:new\s+|unseen\s+)?(?:networks?|environments?|deployments?|traffic|settings)\b|"
    r"\bgenerali[sz]\w*\s+(?:poorly|badly|to new|to unseen|beyond)\b|"
    r"\b(?:robust\w*|fail\w*)\s+(?:on|to|in|for)\s+(?:a\s+)?(?:new|unseen|another)\s+network",
    re.I,
)
TRANSFER = re.compile(
    r"\b(?:transfer\w*|generali[sz]\w*|cross-dataset|robust\w*|deploy\w*)\b", re.I
)
SWEEPING = re.compile(r"\b(?:all|every|any)\b|new network|deployment", re.I)
QUALIFIED = re.compile(
    r"\bfour\b|(?<!-)\bdatasets\b|NetFlow|tested|binary|untuned|default settings|our (?:\w+ )?setting",
    re.I,
)
HEDGE = re.compile(r"\b(?:may|might|could) not\b", re.I)
OWN_RESULTS = {"Abstract", "Results", "Discussion", "Conclusion"}
TAG = re.compile(r"\bH\d+\s*\((?:supported|not supported|inconclusive|rejected)\)", re.I)
UNCERTAIN = re.compile(r"uncertain|includes? zero|spans? zero|borderline|inconclusive", re.I)
INTERVAL = re.compile(r"([+\-−]?\d\.\d+)\s*\[\s*([+\-−]?\d\.\d+)\s*,\s*([+\-−]?\d\.\d+)\s*\]")
PLACEHOLDER = re.compile(r"\{\{|\}\}|\[\[|\]\]|\bTODO\b|\bTBD\b|\bXX+\b|lorem ipsum|<insert", re.I)
FIRST = ("Abstract", "Conclusion")
SKIP = {"Evidence", "References"}
GENERALIZATION_FIX = (
    "Broad statement about networks beyond the tested data: tie it to the four NetFlow-v2 "
    "datasets and the tested settings (binary task, untuned models, argmax labels)."
)


def _num(text: str) -> float:
    return float(text.replace("−", "-").replace(",", ""))


def _tolerance(text: str) -> float:
    """Half a unit in the last written place, e.g. 0.00005 for 0.7728 and 0.00005 for 2.86e-02."""
    mant, _, exp = text.replace("−", "-").partition("e")
    places = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (int(exp or 0) - places) + 1e-12


def facts(pkg: Path) -> list[tuple[str, float]]:
    """Every numeric value stored in the package's JSON reports, with its path, plus run count."""
    out: list[tuple[str, float]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, int | float):
            out.append((path, float(node)))
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    for f in sorted(pkg.glob("*.json")):
        try:
            walk(json.loads(f.read_text()), f.name)
        except json.JSONDecodeError:
            continue
    # the selected settings the methods section reports live with each benchmark run
    for f in sorted(pkg.glob("runs/*/model_info.json")):
        if "@" not in f.parent.name:
            walk(json.loads(f.read_text()).get("params") or {}, f"runs/{f.parent.name}.params")
    runs = pkg / "runs.csv"
    if runs.exists():
        with runs.open() as fh:
            out.append(("runs.csv (rows)", float(sum(1 for _ in csv.DictReader(fh)))))
    return out


def match(text: str, sign: str, known: list[tuple[str, float]]) -> list[str]:
    """Paths whose value equals the written number at the precision it was written."""
    value, tol = _num(sign + text), _tolerance(text)
    hits = [
        p for p, v in known if abs(v - value) <= tol or (not sign and abs(abs(v) - value) <= tol)
    ]
    hits.sort(key=lambda p: (p.count("[") + p.count("."), len(p)))
    return hits


def closest(value: float, known: list[tuple[str, float]]) -> tuple[str, float] | None:
    near = [(p, v) for p, v in known if v and abs(v - value) <= 0.02 * max(abs(value), 1e-9)]
    return min(near, key=lambda pv: abs(pv[1] - value)) if near else None


def numbers(sentence: str) -> list[tuple[str, str]]:
    """(sign, number) for each stated result in a sentence: decimals and counts of 100 or
    more, leaving out table, figure and hypothesis numbers, versions and years."""
    found: list[tuple[int, str, str]] = []
    for m in DECIMAL.finditer(sentence):
        if not NOT_A_RESULT.search(sentence[: m.start()]):
            found.append((m.start(), m.group(1), m.group(2)))
    taken = {s for s, _, _ in found}
    for m in COUNT.finditer(sentence):
        t = m.group(1)
        if "," not in t and 1900 <= int(t) <= 2100:
            continue
        if m.start() not in taken and not NOT_A_RESULT.search(sentence[: m.start()]):
            found.append((m.start(), "", t))
    return [(sign, t) for _, sign, t in sorted(found)]


def comparisons(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Hypothesis tests and ablations with their stored effect interval and adjusted p."""
    out = []
    for h in analysis.get("hypotheses") or []:
        out.append({"name": h.get("id"), "a": h.get("a"), "b": h.get("b"), **_effect(h)})
    for a in analysis.get("ablations") or []:
        out.append(
            {
                "name": f"ablation {a.get('model')}",
                "a": a.get("base"),
                "b": a.get("model"),
                "dropped": a.get("dropped") or [],
                **_effect(a),
            }
        )
    return [c for c in out if c.get("point") is not None]


def _effect(row: dict[str, Any]) -> dict[str, Any]:
    e = row.get("effect") or {}
    test = row.get("test") or {}
    return {
        "point": e.get("point"),
        "low": e.get("low"),
        "high": e.get("high"),
        "n_boot": e.get("n_boot"),
        "p_holm": row.get("p_holm"),
        "one_sided": "one-sided" in str(test.get("method", "")),
        "claimed": row.get("result") == "supported" or bool(row.get("significant")),
    }


def interval_findings(text: str, analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Each stored comparison against the intervals the manuscript gives for it (7.2)."""
    stated: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for m in INTERVAL.finditer(text):
        stated[f"{abs(_num(m.group(1))):.4f}"].add((m.group(2), m.group(3)))
    out = []
    for c in comparisons(analysis):
        key = f"{abs(float(c['point'])):.4f}"
        found = sorted(stated.get(key, set()))
        spans_zero = c["low"] is not None and c["low"] < 0 < c["high"]
        problems = []
        if len(found) > 1:
            problems.append(
                f"{len(found)} different intervals for one difference ({key}): "
                + "; ".join(f"[{lo}, {hi}]" for lo, hi in found)
                + ". Report one, from one bootstrap."
            )
        if spans_zero and c["claimed"]:
            p = f"{c['p_holm']:.3f}" if c["p_holm"] is not None else "?"
            sided = "one-sided " if c["one_sided"] else ""
            problems.append(
                f"called significant/supported, but the interval [{c['low']:+.4f}, "
                f"{c['high']:+.4f}] includes zero. Report it with the Holm-adjusted {sided}"
                f"p = {p} and say the size of the effect, and whether there is one, is uncertain."
            )
        out.append(
            {
                "comparison": c["name"],
                "difference": key,
                "stored_interval": [c["low"], c["high"]],
                "n_boot": c["n_boot"],
                "p_holm": c["p_holm"],
                "one_sided": c["one_sided"],
                "intervals_in_manuscript": found,
                "problems": problems,
            }
        )
    return out


def _claims(markdown: str) -> list[tuple[str, int, str]]:
    """(section, paragraph number, sentence) for prose, abstract and conclusion first."""
    parts = [(t, b) for t, b in sections(markdown) if t not in SKIP]
    parts.sort(key=lambda tb: FIRST.index(tb[0]) if tb[0] in FIRST else len(FIRST))
    out = []
    for title, body in parts:
        paras = [
            p
            for p in body.split("\n")
            if p.strip() and not p.startswith(("|", "#", ">", "![", "*Figure", "*Table"))
        ]
        for i, para in enumerate(paras, 1):
            out += [(title, i, s) for s in split_sentences(para.lstrip("-*+ "))]
    return out


def is_broad(sentence: str, section: str) -> bool:
    """A statement of this study's results about networks beyond the four tested datasets: a
    sweeping transfer or robustness claim that names no dataset or tested setting (7.2)."""
    if section not in OWN_RESULTS or HEDGE.search(sentence) or QUALIFIED.search(sentence):
        return False
    return bool(BROAD.search(sentence) or (TRANSFER.search(sentence) and SWEEPING.search(sentence)))


def evidence_table(pkg: Path, out: Path, manuscript: Path | None = None) -> dict[str, Any]:
    """Write evidence_table.csv/.md and claims_report.json for the package's manuscript."""
    if manuscript is None:
        drafts = sorted(pkg.glob("manuscript-v*.md"), key=lambda p: int(re.sub(r"\D", "", p.stem)))
        if not drafts:
            raise FileNotFoundError(f"no manuscript-v*.md in {pkg}")
        manuscript = drafts[-1]
    md = DATA_URI.sub("(embedded figure)", manuscript.read_text())
    known = facts(pkg)
    analysis = json.loads((pkg / "analysis.json").read_text())
    rows: list[dict[str, Any]] = []
    for n, (section, para, sentence) in enumerate(_claims(md), 1):
        nums = numbers(sentence)
        issues = []
        if TAG.search(sentence):
            issues.append(
                "hypothesis written as a tag, e.g. 'H1 (supported)': write the comparison as a "
                "sentence with its adjusted p-value"
            )
        if is_broad(sentence, section):
            issues.append(GENERALIZATION_FIX)
        if any(tok in sentence for tok in UNRESOLVED) or PLACEHOLDER.search(sentence):
            issues.append("placeholder left in the text")
        if not nums and not issues and not VERDICT.search(sentence):
            continue
        sources, missing = [], []
        for sign, t in nums:
            hits = match(t, sign, known)
            if hits:
                sources.append(f"{sign}{t} = {hits[0]}")
            else:
                near = closest(_num(sign + t), known)
                hint = f" (closest stored value {near[1]:.4f} at {near[0]})" if near else ""
                missing.append(f"{sign}{t}{hint}")
        cites = re.findall(r"@([\w:-]+)", sentence)
        if missing:
            result = "NOT FOUND"
            fix = "Check against the stored results: " + "; ".join(missing)
        elif issues:
            result, fix = "REWORD", ""
        elif nums:
            result, fix = "VERIFIED", ""
        elif cites:
            result = "CHECK SOURCE"
            sources.append("cited: " + ", ".join(cites))
            fix = "Check that the cited abstract says this (citation_verification_report.json)"
        else:
            result, fix = "CHECK BY HAND", "Verdict without a number: check it against the source"
        rows.append(
            {
                "claim": n,
                "location": f"{section}, paragraph {para}",
                "claim_text": sentence,
                "source": "; ".join(sources),
                "verification": result,
                "correction": " ".join(x for x in [fix, *issues] if x),
            }
        )
    intervals = interval_findings(md, analysis)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "evidence_table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["claim"])
        w.writeheader()
        w.writerows(rows)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["verification"]] += 1
    report = {
        "manuscript": manuscript.name,
        "claims": len(rows),
        "by_result": dict(counts),
        "interval_checks": intervals,
        "repeated_sentences": repeated_sentences(md),
        "placeholders": sorted(set(PLACEHOLDER.findall(md)) | {t for t in UNRESOLVED if t in md}),
        "hypothesis_tags": sorted(set(TAG.findall(md))),
        "figures": figure_check(manuscript),
    }
    write_json(out / "claims_report.json", report)
    (out / "evidence_table.md").write_text(_markdown(rows, report))
    return report


def repeated_sentences(md: str, min_len: int = 40) -> list[dict[str, Any]]:
    seen: dict[str, list[str]] = defaultdict(list)
    for section, _, s in _claims(md):
        key = re.sub(r"\W+", " ", s.lower()).strip()
        if len(key) >= min_len:
            seen[key].append(section)
    return [{"sentence": k, "sections": v} for k, v in seen.items() if len(v) > 1]


def figure_check(manuscript: Path) -> dict[str, Any]:
    """Figures cited in the text against the images actually present."""
    md = manuscript.read_text()
    images = re.findall(r"!\[([^\]]*)\]\(([^)\s]+)", md)
    present = {int(n) for alt, _ in images for n in re.findall(r"Figure\s+(\d+)", alt)}
    missing_files = [
        t for _, t in images if not t.startswith("data:") and not (manuscript.parent / t).exists()
    ]
    body = DATA_URI.sub("", md)
    cited = {int(n) for n in re.findall(r"\bFig(?:ure|\.)\s*(\d+)", body)}
    return {
        "images": len(images),
        "cited_without_image": sorted(cited - present),
        "image_files_missing": missing_files,
    }


def _markdown(rows: list[dict[str, Any]], report: dict[str, Any]) -> str:
    def cell(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    lines = [
        f"# Evidence table: {report['manuscript']}",
        "",
        "Results: " + ", ".join(f"{k} {v}" for k, v in sorted(report["by_result"].items())),
        "",
        "## Intervals and adjusted p-values",
        "",
    ]
    for c in report["interval_checks"]:
        lo, hi = c["stored_interval"]
        lines.append(
            f"- {c['comparison']}: stored interval [{lo:+.4f}, {hi:+.4f}] "
            f"(n_boot {c['n_boot']}), Holm-adjusted p {c['p_holm']}; manuscript gives "
            + (", ".join(f"[{a}, {b}]" for a, b in c["intervals_in_manuscript"]) or "none")
        )
        lines += [f"  - {p}" for p in c["problems"]]
    lines += [
        "",
        "## Claims",
        "",
        "| # | Location | Claim | Source | Result | Correction |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        "| "
        + " | ".join(
            cell(r[k])
            for k in ("claim", "location", "claim_text", "source", "verification", "correction")
        )
        + " |"
        for r in rows
    ]
    f = report["figures"]
    lines += [
        "",
        "## Text checks",
        "",
        f"- Hypothesis tags: {', '.join(report['hypothesis_tags']) or 'none'}",
        f"- Placeholders: {', '.join(report['placeholders']) or 'none'}",
        f"- Repeated sentences: {len(report['repeated_sentences'])}",
        f"- Figures: {f['images']} images; cited without an image: "
        f"{f['cited_without_image'] or 'none'}; missing image files: "
        f"{f['image_files_missing'] or 'none'}",
        "",
    ]
    return "\n".join(lines)


def export_formats(manuscript: Path, out: Path, bib: Path | None = None) -> dict[str, str]:
    """Render every format from the same manuscript file (7.3)."""
    from cyberlab_api.journal import journal_page
    from cyberlab_manuscript.docx_export import markdown_to_docx
    from cyberlab_manuscript.figures import extract_figures
    from cyberlab_manuscript.latex import markdown_to_latex
    from cyberlab_manuscript.layout import place_floats

    md = manuscript.read_text()
    stem = manuscript.stem
    out.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    (out / f"{stem}.md").write_text(place_floats(md))
    made["markdown"] = f"{stem}.md"
    (out / f"{stem}.docx").write_bytes(markdown_to_docx(place_floats(md)))
    made["word"] = f"{stem}.docx"
    md_files, figs = extract_figures(md)
    tex = out / "latex"
    tex.mkdir(exist_ok=True)
    (tex / f"{stem}.tex").write_text(markdown_to_latex(place_floats(md_files), stem))
    bib = bib or manuscript.with_suffix(".bib")
    if bib.exists():
        shutil.copy(bib, tex / f"{stem}.bib")
    for name, data in figs.items():
        (tex / name).write_bytes(data)
    made["latex"] = f"latex/{stem}.tex"
    html = out / f"{stem}-print.html"
    html.write_text(journal_page(md, re.sub(r"\D", "", stem) or stem))
    made["print_html"] = html.name
    chromium = next(
        (
            c
            for c in (
                "/opt/pw-browsers/chromium",
                shutil.which("chromium"),
                shutil.which("chromium-browser"),
                shutil.which("google-chrome"),
            )
            if c and Path(c).exists()
        ),
        None,
    )
    if chromium:
        pdf = out / f"{stem}.pdf"
        subprocess.run(  # noqa: S603 - a found browser binary and our own file
            [
                chromium,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                f"--print-to-pdf={pdf}",
                "--no-pdf-header-footer",
                html.resolve().as_uri(),
            ],
            check=False,
            capture_output=True,
            timeout=180,
        )
        if pdf.exists():
            made["pdf"] = pdf.name
    if "pdf" not in made:
        made["pdf"] = f"not made: open {html.name} in a browser and use Print, Save as PDF"
    return made


def _text_of(path: Path) -> str:
    if path.suffix == ".docx":
        from docx import Document

        d = Document(io.BytesIO(path.read_bytes()))
        parts = [p.text for p in d.paragraphs]
        parts += [c.text for t in d.tables for r in t.rows for c in r.cells]
        return "\n".join(parts)
    if path.suffix == ".pdf":
        tool = shutil.which("pdftotext")
        if not tool:
            return ""
        r = subprocess.run([tool, str(path), "-"], capture_output=True, text=True)  # noqa: S603
        return r.stdout
    text = DATA_URI.sub("", path.read_text())
    if path.suffix == ".html":
        text = re.sub(r"<style.*?</style>|<script.*?</script>", " ", text, flags=re.S)
        text = re.sub(r"<[^>]+>", " ", text)
    return text.replace("$-$", "-").replace("\\%", "%")


def key_numbers(md: str) -> list[str]:
    """Numbers in the abstract, the conclusion and the tables: these must agree in every format."""
    md = DATA_URI.sub("", md)
    picked = [b for t, b in sections(md) if t in FIRST]
    picked += [ln for ln in md.splitlines() if ln.startswith("|")]
    return sorted({m.group(2) for m in DECIMAL.finditer("\n".join(picked))})


def format_check(manuscript: Path, exported: Path) -> dict[str, Any]:
    """Look for the key numbers, tags, placeholders and figures in each exported format."""
    md = manuscript.read_text()
    wanted = key_numbers(md)
    figures = len(re.findall(r"!\[[^\]]*\]\(", md))
    out: dict[str, Any] = {"key_numbers": len(wanted), "formats": {}}
    for f in sorted(exported.rglob("*")):
        if f.suffix not in {".md", ".docx", ".tex", ".html", ".pdf"}:
            continue
        text = _text_of(f)
        if not text:
            out["formats"][f.name] = {"checked": False, "reason": "no text extractor"}
            continue
        flat = re.sub(r"\s+", " ", text)
        if f.suffix == ".docx":
            with zipfile.ZipFile(f) as z:
                images = sum(1 for n in z.namelist() if n.startswith("word/media/"))
        elif f.suffix == ".tex":
            images = len(re.findall(r"\\includegraphics", text))
        elif f.suffix == ".html":
            images = len(re.findall(r"<img\b", f.read_text()))
        elif f.suffix == ".md":
            images = len(re.findall(r"!\[[^\]]*\]\(", f.read_text()))
        else:
            images = None
        out["formats"][f.name] = {
            "checked": True,
            "missing_key_numbers": [n for n in wanted if n not in flat],
            "hypothesis_tags": sorted(set(TAG.findall(flat))),
            "placeholders": sorted(
                p
                for p in set(PLACEHOLDER.findall(flat))
                if not (f.suffix == ".tex" and p in ("{{", "}}", "[[", "]]"))  # LaTeX syntax
            ),
            "figures": images,
            "figures_expected": figures,
        }
    return out

"""Phase 4, Steps 9, 11.2 and 13.1: a logged, repeatable literature search on free indexes.

Every query to every index is one row of search_log.csv (date, source, exact query, records
returned, error). Records are merged by DOI, then by title; a preprint and its published version
are grouped (same normalised title, one of them a preprint/arXiv record); papers whose index entry
has no open full text are flagged as abstract-only. Exclusions are applied later, by a person,
in the evidence map; this file only records what the indexes returned.
"""

from __future__ import annotations

import csv
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from cyberlab_literature.client import (
    OPENALEX,
    SEMANTIC_SCHOLAR,
    _abstract_from_index,
    _clean,
    _norm_title,
    normalize_doi,
    title_similarity,
)

CROSSREF_SEARCH = "https://api.crossref.org/works"
ARXIV = "https://export.arxiv.org/api/query"
SOURCES = ("openalex", "crossref", "semantic_scholar", "arxiv")
PAUSE = {"openalex": 0.2, "crossref": 0.2, "semantic_scholar": 1.0, "arxiv": 3.0}  # seconds
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _get(client: httpx.Client, url: str, params: dict[str, Any], tries: int = 4) -> httpx.Response:
    """GET with backoff on 429/5xx (Semantic Scholar rate-limits keyless clients)."""
    r = client.get(url, params=params)
    for i in range(tries - 1):
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(3 * 2**i)
        r = client.get(url, params=params)
    r.raise_for_status()
    return r


def _arxiv_id(value: str | None) -> str | None:
    """Plain id without URL or version, so records from different indexes match."""
    return re.sub(r"v\d+$", "", value.rsplit("/abs/", 1)[-1]) if value else None


def _rec(source: str, **kw: Any) -> dict[str, Any]:
    kw.setdefault("doi", None)
    kw["doi"] = normalize_doi(kw["doi"])
    kw["title"] = _clean(kw.get("title")) or ""
    return {"source": source, **kw}


def _openalex(client: httpx.Client, q: str, n: int, from_year: int) -> list[dict[str, Any]]:
    # no type filter: conference papers and preprints count (Step 9.3 groups preprints)
    params = {"search": q, "per-page": str(n), "filter": f"from_publication_date:{from_year}-01-01"}
    return [_from_openalex(w) for w in _get(client, OPENALEX, params).json().get("results", [])]


def _from_openalex(w: dict[str, Any]) -> dict[str, Any]:
    loc = (w.get("primary_location") or {}).get("source") or {}
    oa = w.get("open_access") or {}
    ids = w.get("ids") or {}
    return _rec(
        "openalex",
        openalex_id=str(w.get("id", "")).rsplit("/", 1)[-1],
        doi=w.get("doi"),
        title=w.get("display_name"),
        year=w.get("publication_year"),
        venue=loc.get("display_name"),
        type=w.get("type"),
        authors="; ".join(
            (a.get("author") or {}).get("display_name") or ""
            for a in (w.get("authorships") or [])[:6]
        ),
        cited_by=w.get("cited_by_count") or 0,
        full_text_url=oa.get("oa_url"),
        arxiv=_arxiv_id(ids.get("arxiv")),
        abstract=_abstract_from_index(w.get("abstract_inverted_index")),
    )


def _crossref(client: httpx.Client, q: str, n: int, from_year: int) -> list[dict[str, Any]]:
    params = {
        "query.bibliographic": q,
        "rows": str(n),
        "filter": f"from-pub-date:{from_year}",
        "select": "DOI,title,issued,container-title,type,author,is-referenced-by-count,link",
    }
    out = []
    for m in _get(client, CROSSREF_SEARCH, params).json().get("message", {}).get("items", []):
        parts = (m.get("issued") or {}).get("date-parts") or [[None]]
        out.append(
            _rec(
                "crossref",
                doi=m.get("DOI"),
                title=(m.get("title") or [""])[0],
                year=(parts[0] or [None])[0],
                venue=(m.get("container-title") or [None])[0],
                type=m.get("type"),
                authors="; ".join(
                    f"{a.get('given', '')} {a.get('family', '')}".strip()
                    for a in (m.get("author") or [])[:6]
                ),
                cited_by=m.get("is-referenced-by-count") or 0,
            )
        )
    return out


def _semantic_scholar(client: httpx.Client, q: str, n: int, from_year: int) -> list[dict[str, Any]]:
    params = {
        "query": q,
        "limit": str(n),
        "year": f"{from_year}-",
        "fields": "title,externalIds,year,venue,authors,citationCount,openAccessPdf,"
        "publicationTypes,abstract",
    }
    out = []
    for w in _get(client, SEMANTIC_SCHOLAR, params).json().get("data") or []:
        ext = w.get("externalIds") or {}
        out.append(
            _rec(
                "semantic_scholar",
                doi=ext.get("DOI"),
                arxiv=_arxiv_id(ext.get("ArXiv")),
                title=w.get("title"),
                year=w.get("year"),
                venue=w.get("venue"),
                type=",".join(w.get("publicationTypes") or []),
                authors="; ".join(a.get("name", "") for a in (w.get("authors") or [])[:6]),
                cited_by=w.get("citationCount") or 0,
                full_text_url=(w.get("openAccessPdf") or {}).get("url"),
                abstract=w.get("abstract"),
            )
        )
    return out


def _arxiv(client: httpx.Client, q: str, n: int, from_year: int) -> list[dict[str, Any]]:
    terms = " AND ".join(
        f'all:"{t.strip()}"' if " " in t.strip() else f"all:{t.strip()}" for t in q.split(" AND ")
    )
    r = _get(client, ARXIV, {"search_query": terms, "max_results": str(n)})
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", _ATOM):  # noqa: S314
        year = int((e.findtext("a:published", "", _ATOM) or "0")[:4] or 0)
        if year and year < from_year:
            continue
        aid = (e.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        doi = e.findtext("{http://arxiv.org/schemas/atom}doi")
        out.append(
            _rec(
                "arxiv",
                doi=doi,
                arxiv=_arxiv_id(aid),
                title=" ".join((e.findtext("a:title", "", _ATOM) or "").split()),
                year=year or None,
                venue="arXiv",
                type="preprint",
                authors="; ".join(
                    a.findtext("a:name", "", _ATOM) for a in e.findall("a:author", _ATOM)[:6]
                ),
                full_text_url=f"https://arxiv.org/pdf/{aid}" if aid else None,
                abstract=" ".join((e.findtext("a:summary", "", _ATOM) or "").split()),
            )
        )
    return out


_SEARCH = {
    "openalex": _openalex,
    "crossref": _crossref,
    "semantic_scholar": _semantic_scholar,
    "arxiv": _arxiv,
}


def _is_preprint(r: dict[str, Any]) -> bool:
    return (
        (r.get("type") or "") == "preprint"
        or (r.get("venue") or "").lower() == "arxiv"
        or ((r.get("doi") or "").startswith("10.48550/"))
    )


def merge(records: list[dict[str, Any]], min_similarity: float = 0.93) -> list[dict[str, Any]]:
    """One row per work. Same DOI, or titles at least `min_similarity` alike, are one work;
    a preprint and a published record of the same title are kept as one work with both ids."""
    works: list[dict[str, Any]] = []
    by_doi: dict[str, dict[str, Any]] = {}
    for r in records:
        if not r["title"]:
            continue
        w = by_doi.get(r["doi"]) if r["doi"] else None
        if w is None:
            nt = _norm_title(r["title"])
            words = set(nt.split())
            w = next(
                (
                    x
                    for x in works
                    if x["_nt"] == nt
                    # cheap shared-words test first: the edit comparison is slow
                    or (
                        len(words & x["_words"]) >= 0.6 * len(words | x["_words"])
                        and title_similarity(x["title"], r["title"]) >= min_similarity
                    )
                ),
                None,
            )
        if w is None:
            w = {
                "_nt": nt,
                "_words": words,
                "title": r["title"],
                "found_by": [],
                "queries": [],
                "dois": [],
                "preprint_ids": [],
            }
            works.append(w)
        if r["source"] not in w["found_by"]:
            w["found_by"].append(r["source"])
        if r.get("query_id") and r["query_id"] not in w["queries"]:
            w["queries"].append(r["query_id"])
        if r["doi"]:
            target = "preprint_ids" if _is_preprint(r) else "dois"
            if r["doi"] not in w[target]:
                w[target].append(r["doi"])
            by_doi[r["doi"]] = w
        if r.get("arxiv") and f"arXiv:{r['arxiv']}" not in w["preprint_ids"]:
            w["preprint_ids"].append(f"arXiv:{r['arxiv']}")
        published = not _is_preprint(r)
        # prefer the published version's metadata; fill gaps from anything
        for k in ("year", "venue", "type", "authors", "openalex_id", "abstract", "full_text_url"):
            if r.get(k) and (not w.get(k) or (published and k in ("year", "venue", "type"))):
                w[k] = r[k]
        w["cited_by"] = max(int(w.get("cited_by") or 0), int(r.get("cited_by") or 0))
        w["has_published_version"] = w.get("has_published_version", False) or published
    for i, w in enumerate(works, 1):
        w["work_id"] = f"W{i:03d}"
        w["doi"] = (w["dois"] or [None])[0]
        w["abstract_only"] = not w.get("full_text_url") and not any(
            p.startswith("arXiv:") or p.startswith("10.48550/") for p in w["preprint_ids"]
        )
        w["preprint_and_published"] = bool(w["preprint_ids"]) and bool(w["dois"])
        del w["_nt"], w["_words"]
    return works


def citations(client: httpx.Client, doi: str, n: int = 50) -> dict[str, list[dict[str, Any]]]:
    """Backward (references) and forward (citing papers) records for one DOI via OpenAlex."""
    w = _get(client, f"{OPENALEX}/doi:{normalize_doi(doi)}", {}).json()
    wid = str(w.get("id", "")).rsplit("/", 1)[-1]
    refs = [str(x).rsplit("/", 1)[-1] for x in (w.get("referenced_works") or [])]
    back: list[dict[str, Any]] = []
    for i in range(0, len(refs), 50):
        chunk = "|".join(refs[i : i + 50])
        back += [
            _from_openalex(x)
            for x in _get(client, OPENALEX, {"filter": f"openalex_id:{chunk}", "per-page": "50"})
            .json()
            .get("results", [])
        ]
    fwd = [
        _from_openalex(x)
        for x in _get(
            client,
            OPENALEX,
            {"filter": f"cites:{wid}", "per-page": str(n), "sort": "cited_by_count:desc"},
        )
        .json()
        .get("results", [])
    ]
    return {"references": back, "cited_by": fwd}


FIELDS = [
    "work_id",
    "title",
    "year",
    "venue",
    "type",
    "doi",
    "dois",
    "preprint_ids",
    "preprint_and_published",
    "abstract_only",
    "full_text_url",
    "cited_by",
    "found_by",
    "queries",
    "authors",
    "openalex_id",
]


def run(
    queries: list[str],
    out: Path,
    *,
    sources: tuple[str, ...] = SOURCES,
    per_query: int = 25,
    from_year: int = 2015,
    seeds: list[str] | None = None,
    client: httpx.Client | None = None,
    label: str = "search",
) -> dict[str, Any]:
    """Run every query on every source, follow references and citing papers of `seeds`
    (DOIs of the closest matches), and write <label>_log.csv, <label>_records.csv/json."""
    out.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": "autoresearch-cyberlab/0.1 (academic research platform)"},
    )
    log: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []

    def one_source(src: str) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        done = []
        for qi, base in enumerate(queries, 1):
            q = base if src == "arxiv" else base.replace(" AND ", " ")  # only arXiv has AND
            row: dict[str, Any] = {
                "query_id": f"Q{qi:02d}",
                "source": src,
                "query": q,
                "from_year": from_year,
                "limit": per_query,
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            try:
                got = _SEARCH[src](client, q, per_query, from_year)
                row.update(records=len(got), error="")
            except (httpx.HTTPError, ET.ParseError) as exc:
                got = []
                row.update(records=0, error=f"{type(exc).__name__}: {exc}"[:200])
            for g in got:
                g["query_id"] = row["query_id"]
            done.append((row, got))
            time.sleep(PAUSE[src])
        return done

    # one thread per index: indexes run side by side, each still gets one request at a time
    with ThreadPoolExecutor(len(sources)) as pool:
        by_source = list(pool.map(one_source, sources))
    for rows in zip(*by_source, strict=True):
        for row, got in rows:
            log.append(row)
            raw += got
    for si, doi in enumerate(seeds or [], 1):
        try:
            found, error = citations(client, doi), ""
        except httpx.HTTPError as exc:
            found, error = {"references": [], "cited_by": []}, f"{type(exc).__name__}: {exc}"[:200]
        for direction, got in found.items():
            qid = f"S{si:02d}-{direction}"
            for g in got:
                g["query_id"] = qid
            raw += got
            log.append(
                {
                    "query_id": qid,
                    "source": "openalex",
                    "query": f"{direction} of doi:{doi}",
                    "from_year": "",
                    "limit": 50,
                    "records": len(got),
                    "error": error,
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
    works = merge(raw)
    with (out / f"{label}_log.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]) if log else ["query_id"])
        wr.writeheader()
        wr.writerows(log)
    with (out / f"{label}_records.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        for w in works:
            wr.writerow({k: "|".join(v) if isinstance(v, list) else v for k, v in w.items()})
    (out / f"{label}_records.json").write_text(json.dumps(works, indent=1, default=str))
    return {
        "queries": len(queries),
        "seeds": len(seeds or []),
        "index_calls": len(log),
        "failed_calls": sum(1 for r in log if r["error"]),
        "records_returned": len(raw),
        "unique_works": len(works),
        "preprint_and_published": sum(1 for w in works if w["preprint_and_published"]),
        "abstract_only": sum(1 for w in works if w["abstract_only"]),
    }

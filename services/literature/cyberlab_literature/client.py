"""OpenAlex search plus Crossref/OpenAlex DOI verification.

A citation is `Verified` only when its DOI resolves at Crossref (or OpenAlex) and the
registered title matches the claimed title. Anything an LLM proposes without a resolvable
DOI stays `Unverified` and the manuscript builder refuses to treat it as a reference (AT-03).
"""

from __future__ import annotations

import html
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

import httpx

OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works/"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/search"


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    return d if re.match(r"^10\.\d{4,9}/\S+$", d) else None


def _norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKD", t).lower()
    return re.sub(r"[^a-z0-9 ]+", " ", t).strip()


def title_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _norm_title(a), _norm_title(b)).ratio()


def name_variants(query: str) -> list[str]:
    """The query, and the same query with the other common spelling of a dataset's name.

    shortcut: only CIC-IDS2017/2018 is known to be written two ways, add others when seen."""
    return list(dict.fromkeys([query, re.sub(r"\bCIC-IDS-?(?=\d)", "CICIDS", query)]))


@dataclass
class Paper:
    title: str
    doi: str | None
    year: int | None
    authors: list[str] = field(default_factory=list)
    venue: str | None = None
    abstract: str | None = None
    cited_by: int = 0
    source: str = "openalex"
    status: str = "Unverified"
    verification_note: str = ""
    refs: list[str] = field(default_factory=list)  # OpenAlex ids of the papers it cites


def _clean(text: str | None) -> str | None:
    """Registries sometimes return HTML entities or tags in titles (e.g. 'Computers &amp; Security')."""
    if text is None:
        return None
    return re.sub(r"<[^>]+>", "", html.unescape(text)).strip()


def _abstract_from_index(idx: dict[str, list[int]] | None) -> str | None:
    if not idx:
        return None
    words: dict[int, str] = {}
    for word, positions in idx.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words))


def _names(raw: Any) -> list[str]:
    """Author names from a registry list; blank or missing names are dropped."""
    return [n.strip() for n in raw if isinstance(n, str) and n.strip()][:12]


def _first_year(date_parts: Any) -> int | None:
    """Crossref 'date-parts' is [[year, month, day]] but may be [], [[]] or [[None]]."""
    try:
        year = date_parts[0][0]
    except (IndexError, KeyError, TypeError):
        return None
    return year if isinstance(year, int) else None


def citation_key(p: Paper) -> str:
    names = _names(p.authors)
    first = names[0].split()[-1] if names else "anon"
    word = next((w for w in _norm_title(p.title).split() if len(w) > 3), "paper")
    key = f"{first}{p.year or 'nd'}{word}"
    return re.sub(r"[^A-Za-z0-9]", "", unicodedata.normalize("NFKD", key))


def bibtex_entry(p: Paper, key: str | None = None) -> str:
    key = key or citation_key(p)
    fields = {
        "title": "{" + p.title + "}",
        "author": " and ".join(p.authors) or "Unknown",
        "year": str(p.year or ""),
        "journal": p.venue or "",
        "doi": p.doi or "",
    }
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
    return f"@article{{{key},\n{body}\n}}"


class ScholarlyClient:
    def __init__(
        self,
        contact_email: str | None = None,
        client: httpx.Client | None = None,
        openalex_key: str | None = None,
    ):
        headers = {"User-Agent": "autoresearch-cyberlab/0.1 (academic research platform)"}
        self.params: dict[str, str] = {}
        if contact_email:
            self.params["mailto"] = contact_email
        self.client = client or httpx.Client(timeout=30, headers=headers, follow_redirects=True)
        if openalex_key:

            def sign(request: httpx.Request) -> None:
                # a header, not a URL parameter: error messages and logs contain the URL
                if request.url.host == "api.openalex.org":
                    request.headers["Authorization"] = f"Bearer {openalex_key}"

            self.client.event_hooks = {"request": [sign]}

    def search(self, query: str, limit: int = 10, from_year: int = 2015) -> list[Paper]:
        params = {
            "search": query,
            "per-page": str(min(limit, 50)),
            "filter": f"from_publication_date:{from_year}-01-01,"
            "type:article|conference-paper|book-chapter|preprint|review",
            "sort": "relevance_score:desc",
            **self.params,
        }
        r = self.client.get(OPENALEX, params=params)
        r.raise_for_status()
        return [self._from_openalex(w) for w in r.json().get("results", [])]

    def find(
        self, queries: list[str], limit: int = 30, extra: list[list[Paper]] | None = None
    ) -> tuple[list[Paper], list[str]]:
        """The papers closest to several queries together, best first, and what went wrong.

        Each paper scores by its place in every result list (reciprocal rank fusion), so a paper
        two queries agree on beats one that only repeats popular words. Papers that the best
        results cite in common are added: a key paper often uses other words than the question."""
        lists, errors = list(extra or []), []
        for q in dict.fromkeys(v for text in queries for v in name_variants(text)):
            try:
                lists.append(self.search(q, limit=25, from_year=2000))
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"search failed for {q!r}: {exc}")
        papers: dict[str, Paper] = {}
        score: dict[str, float] = {}
        for found in lists:
            for i, p in enumerate(found):
                key = p.doi or _norm_title(p.title)
                papers.setdefault(key, p)
                score[key] = score.get(key, 0) + 1 / (60 + i)
        best = sorted(papers, key=lambda k: -score[k])
        shared = Counter(r for k in best[:20] for r in set(papers[k].refs))
        ids = [r for r, n in shared.most_common(40) if n >= 2]
        if ids:
            try:
                r = self.client.get(
                    OPENALEX,
                    params={"filter": "openalex_id:" + "|".join(ids), "per-page": "50",
                            **self.params},
                )  # fmt: skip
                r.raise_for_status()
                place = {
                    str(w.get("id")).rsplit("/", 1)[-1]: self._from_openalex(w)
                    for w in r.json().get("results", [])
                }
                new = [place[i] for i in ids if i in place]
                new = [p for p in new if (p.doi or _norm_title(p.title)) not in papers]
                # a quarter of the places, after the best direct hits
                top = [papers[k] for k in best]
                at = limit - limit // 4
                return [*top[:at], *new[: limit // 4], *top[at:]][:limit], errors
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"shared-reference search failed: {exc}")
        return [papers[k] for k in best[:limit]], errors

    def snowball(self, dois: list[str], limit: int = 25) -> list[Paper]:
        """Backward snowballing: the papers that the given papers cite (OpenAlex
        referenced_works). Results are candidates and are verified like any other paper."""
        ids: list[str] = []
        for doi in dois:
            d = normalize_doi(doi)
            if not d:
                continue
            try:
                r = self.client.get(f"{OPENALEX}/doi:{d}", params=self.params)
            except httpx.HTTPError:
                continue
            if r.status_code != 200:
                continue
            for w in (r.json().get("referenced_works") or [])[:40]:
                wid = str(w).rsplit("/", 1)[-1]
                if wid and wid not in ids:
                    ids.append(wid)
        out: list[Paper] = []
        for i in range(0, min(len(ids), 150), 50):
            try:
                r = self.client.get(
                    OPENALEX,
                    params={
                        "filter": "openalex_id:" + "|".join(ids[i : i + 50]),
                        "per-page": "50",
                        **self.params,
                    },
                )
            except httpx.HTTPError:
                break
            if r.status_code != 200:
                break
            out += [self._from_openalex(w) for w in r.json().get("results", [])]
        out.sort(key=lambda p: -p.cited_by)
        return out[:limit]

    def search_semantic_scholar(self, query: str, limit: int = 10) -> list[Paper]:
        """Second search source (professor's plan, Step 4.1). Results are only candidates:
        each is verified against Crossref/OpenAlex by its DOI like any other paper."""
        params = {
            "query": query,
            "limit": str(min(limit, 50)),
            "fields": "title,externalIds,year,authors,venue,abstract,citationCount",
        }
        r = self.client.get(SEMANTIC_SCHOLAR, params=params)
        for wait in (2, 4):  # keyless clients are often rate-limited
            if r.status_code != 429:
                break
            time.sleep(wait)
            r = self.client.get(SEMANTIC_SCHOLAR, params=params)
        r.raise_for_status()  # callers log it: "no answer" is not "no papers"
        out = []
        for w in r.json().get("data", []) or []:
            doi = normalize_doi((w.get("externalIds") or {}).get("DOI"))
            if not doi:
                continue
            out.append(
                Paper(
                    title=_clean(w.get("title")) or "",
                    doi=doi,
                    year=w.get("year"),
                    authors=_names(a.get("name") for a in (w.get("authors") or [])),
                    venue=_clean(w.get("venue")),
                    abstract=_clean(w.get("abstract")),
                    cited_by=int(w.get("citationCount") or 0),
                    source="semantic_scholar",
                )
            )
        return out

    @staticmethod
    def _from_openalex(w: dict[str, Any]) -> Paper:
        loc = (w.get("primary_location") or {}).get("source") or {}
        return Paper(
            title=_clean(w.get("display_name") or w.get("title")) or "",
            doi=normalize_doi(w.get("doi")),
            year=w.get("publication_year"),
            authors=_names(
                (a.get("author") or {}).get("display_name") for a in w.get("authorships") or []
            ),
            venue=_clean(loc.get("display_name")),
            abstract=_abstract_from_index(w.get("abstract_inverted_index")),
            cited_by=int(w.get("cited_by_count") or 0),
            refs=[str(x).rsplit("/", 1)[-1] for x in w.get("referenced_works") or []],
        )

    def resolve_doi(self, doi: str) -> Paper | None:
        d = normalize_doi(doi)
        if d is None:
            return None
        r = self.client.get(CROSSREF + d, params=self.params)
        if r.status_code == 200:
            m = r.json().get("message", {})
            year = _first_year((m.get("issued") or {}).get("date-parts"))
            return Paper(
                title=_clean((m.get("title") or [""])[0]) or "",
                doi=d,
                year=year,
                authors=_names(
                    f"{a.get('given') or ''} {a.get('family') or a.get('name') or ''}"
                    for a in m.get("author") or []
                ),
                venue=_clean((m.get("container-title") or [None])[0]),
                source="crossref",
            )
        r2 = self.client.get(f"{OPENALEX}/doi:{d}", params=self.params)
        if r2.status_code == 200:
            return self._from_openalex(r2.json())
        return None

    def verify(self, claimed: Paper, min_similarity: float = 0.85) -> Paper:
        """Return a copy of `claimed` with status Verified or Unverified and a reason."""
        if not normalize_doi(claimed.doi):
            claimed.status, claimed.verification_note = "Unverified", "no valid DOI"
            return claimed
        try:
            found = self.resolve_doi(claimed.doi or "")
        except httpx.HTTPError as exc:
            claimed.status, claimed.verification_note = "Unverified", f"lookup failed: {exc}"
            return claimed
        if found is None:
            claimed.status, claimed.verification_note = "Unverified", "DOI does not resolve"
            return claimed
        sim = title_similarity(claimed.title, found.title)
        if sim < min_similarity:
            claimed.status = "Unverified"
            claimed.verification_note = f"title mismatch ({sim:.2f}): registry says {found.title!r}"
            return claimed
        found.abstract = found.abstract or claimed.abstract
        found.cited_by = claimed.cited_by
        found.status, found.verification_note = "Verified", f"{found.source} title match {sim:.2f}"
        return found

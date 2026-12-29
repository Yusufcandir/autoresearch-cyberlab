"""Phase 4 search log: every index call is logged, duplicates merge, preprints are paired."""

import csv

import httpx

from cyberlab_verify import literature_search as ls

ARXIV = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2101.00001v2</id><published>2021-01-01T00:00:00Z</published>
<title>Cross-dataset intrusion detection</title><summary>s</summary>
<author><name>A B</name></author></entry></feed>"""


def _handler(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    if "openalex" in host:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": "https://doi.org/10.1000/x",
                        "display_name": "Cross-Dataset Intrusion Detection",
                        "publication_year": 2022,
                        "type": "article",
                        "primary_location": {"source": {"display_name": "J"}},
                    }
                ]
            },
        )
    if "crossref" in host:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {"DOI": "10.1000/X", "title": ["Cross-dataset intrusion detection"]},
                        {"DOI": "10.1000/y", "title": ["Something else entirely"]},
                    ]
                }
            },
        )
    if "arxiv" in host:
        return httpx.Response(200, text=ARXIV)
    return httpx.Response(404)


def test_search_is_logged_merged_and_preprints_paired(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "PAUSE", dict.fromkeys(ls.SOURCES, 0))
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    r = ls.run(["a b AND c"], tmp_path, client=client)
    log = list(csv.DictReader((tmp_path / "search_log.csv").open()))
    assert [x["source"] for x in log] == list(ls.SOURCES)
    assert log[0]["query"] == "a b c" and log[3]["query"] == "a b AND c"
    assert r["failed_calls"] == 1 and "404" in log[2]["error"]  # a failed index is not silent
    assert r["records_returned"] == 4 and r["unique_works"] == 2
    rows = list(csv.DictReader((tmp_path / "search_records.csv").open()))
    first = next(x for x in rows if x["doi"] == "10.1000/x")
    assert first["preprint_ids"] == "arXiv:2101.00001" and first["year"] == "2022"
    assert first["preprint_and_published"] == "True" and first["abstract_only"] == "False"
    assert next(x for x in rows if x["doi"] == "10.1000/y")["abstract_only"] == "True"

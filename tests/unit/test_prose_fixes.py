"""Prose problems found in a real draft (UNSW-NB15, v6) and the rules that now prevent them."""

from __future__ import annotations

from typing import Any

from cyberlab_manuscript.builder import evidence_integers, strip_internal_ids
from cyberlab_manuscript.consistency import class_claim_problem
from cyberlab_manuscript.evidence_text import _rebuild, _renumber


def _analysis() -> dict[str, Any]:
    def pc(worms: float, backdoor: float) -> dict[str, Any]:
        return {
            "Worms": {"recall": worms, "support": 43},
            "Backdoor": {"recall": backdoor, "support": 57},
        }

    return {
        "models": {
            "random_forest": {"seeds": [42, 43, 44], "per_class": pc(0.4186, 0.5789)},
            "lightgbm": {"seeds": [42, 43, 44], "per_class": pc(0.4884, 0.5614)},
        }
    }


def test_per_class_recall_claim_is_checked() -> None:
    a, known = _analysis(), ["random_forest", "lightgbm"]
    bad = "LightGBM exhibits better recall for smaller classes such as Worms and Backdoor."
    assert "Backdoor" in (class_claim_problem(bad, a, known) or "")
    assert class_claim_problem("LightGBM has better recall on Worms.", a, known) is None
    assert class_claim_problem("LightGBM is fast.", a, known) is None


def test_recorded_integers_are_not_unsupported_numbers() -> None:
    nums = evidence_integers(_analysis())
    assert {"42", "43", "44", "57", "500", "1000"} <= nums
    assert "0.5" not in nums


def test_internal_finding_ids_are_removed() -> None:
    s = "Accuracy can mislead (Finding F-acc). Ranking (F1) holds [C012]."
    assert strip_internal_ids(s) == "Accuracy can mislead. Ranking holds."
    assert strip_internal_ids("macro-F1 of 0.60 [@Gupta2025improving]") == (
        "macro-F1 of 0.60 [@Gupta2025improving]"
    )


def test_dangling_pronoun_after_a_removed_paragraph_end() -> None:
    body = "LightGBM won by a lot.\n\nIt contrasts with deep models. Tree ensembles are cheap."
    out = _rebuild(body, {"LightGBM won by a lot."})
    assert "It contrasts" not in out and "Tree ensembles are cheap." in out


def test_first_and_lastly_with_two_points_become_first_and_second() -> None:
    out = _renumber(["First, one model.", "Lastly, one metric."])
    assert out == ["First, one model.", "Second, one metric."]
    three = _renumber(["First, a.", "Second, b.", "Finally, c."])
    assert three[-1] == "Finally, c."


def test_institution_is_not_an_author_and_empty_dataset_is_skipped() -> None:
    from cyberlab_orchestrator.agents.reviewer import EMPTY, INSTITUTION, _matrix_sentence

    assert INSTITUTION.search("Zarqa Technical Intermediate College")
    assert not INSTITUTION.search("Dena Abu Laila")
    assert EMPTY.fullmatch("Not specified explicitly in abstract")
    s = _matrix_sentence(
        "Laila and Aljawarneh",
        "College2025optimizing",
        {"method": "SMOTE with ensembles", "dataset": "Not specified explicitly in abstract"},
    )
    assert s is not None and "Not specified" not in s and "Main finding reported" not in s


def test_hypothesis_label_is_not_doubled() -> None:
    assert strip_internal_ids("better (H1 H1 (supported)).") == "better (H1 supported)."
    assert strip_internal_ids("H1 H1 (supported)") == "H1 (supported)"


def test_author_year_mentions_become_citations() -> None:
    from cyberlab_manuscript.builder import link_author_year

    cites = {
        "Abbas2023optimization": {"status": "Verified", "authors": ["Qaiser Abbas"], "year": 2023},
        "Gupta2025improving": {"status": "Verified", "authors": ["Harsh Gupta"], "year": 2025},
    }
    md = "## Related Work\n\nAbbas et al. (2023) proposed X. Gupta (2025) compared Y. Lee (2020) Z.\n"
    out = link_author_year(md, cites)
    assert "Abbas et al. [@Abbas2023optimization] proposed" in out
    assert "Gupta [@Gupta2025improving] compared" in out and "Lee (2020)" in out


def test_false_positive_rate_claims_are_checked() -> None:
    from cyberlab_manuscript.consistency import fpr_claim_problem

    def m(fpr: float) -> dict[str, Any]:
        return {
            "aggregate": {"false_positive_rate": {"mean": fpr}},
            "per_class": {"Backdoor": {"recall": 0.5}, "BENIGN": {"recall": 0.9}},
        }

    a = {"models": {"lightgbm": m(0.22), "random_forest": m(0.39)}}
    known = ["lightgbm", "random_forest"]
    assert fpr_claim_problem("LightGBM exhibits high false positive rates.", a, known)
    assert fpr_claim_problem("Random forest has a higher false-positive rate.", a, known) is None
    assert fpr_claim_problem("It has high false positive rates for Backdoor.", a, known)


def test_backfilled_finding_gets_a_subject_and_names_stay_capitalised() -> None:
    from cyberlab_orchestrator.agents.reviewer import _lower_first, _matrix_sentence

    assert _lower_first("Random Forest achieved high accuracy").startswith("Random Forest")
    s = _matrix_sentence(
        "Abbas et al.",
        "Abbas2023optimization",
        {"method": "hybrid ensemble", "finding": "Yielded high overall accuracy"},
    )
    assert s is not None and "that the approach yielded" in s


def test_budget_exhaustion_is_not_reported_as_no_sections() -> None:
    import pytest

    from cyberlab_llm import BudgetExceeded
    from cyberlab_orchestrator.agents.writing import write_sections

    class Ctx:
        class llm:  # noqa: N801
            @staticmethod
            def complete_json(*a, **kw):  # type: ignore[no-untyped-def]
                raise BudgetExceeded("project p used 1001258/1000000 LLM tokens")

    with pytest.raises(BudgetExceeded):
        write_sections(Ctx(), "p", {})  # type: ignore[arg-type]


def test_v10_leftovers() -> None:
    from cyberlab_orchestrator.agents.reviewer import _lower_first

    assert strip_internal_ids("leakage (Validation Warning: session_identifiers). X") == (
        "leakage. X"
    )
    assert strip_internal_ids("confirms it (H1: H1 (supported)).") == "confirms it (H1 supported)."
    assert strip_internal_ids("**Deep Learning:**\nDeep models were used.") == (
        "Deep models were used."
    )
    assert _lower_first("Recasting UNSW-NB15 data").startswith("recasting")
    assert _lower_first("Outperformed Random Forest").startswith("outperformed")
    assert _lower_first("Grid Search tuning").startswith("Grid Search")
    assert "0.05" in evidence_integers({})


def test_general_rare_class_claim_is_checked_on_the_smallest_classes() -> None:
    a = _analysis()
    for m in a["models"].values():
        m["per_class"]["Fuzzers"] = {"recall": 0.7, "support": 4000}
    claim = "LightGBM exhibits better recall for rare attack classes."
    assert class_claim_problem(claim, a, ["random_forest", "lightgbm"])  # Backdoor: RF higher


def test_v12_claims_are_checked() -> None:
    from cyberlab_manuscript.consistency import (
        NOVELTY,
        OVERFIT,
        tested_pair_called_untested,
    )
    from cyberlab_orchestrator.agents.reviewer import _lower_first

    known = ["lightgbm", "random_forest", "resnet_mlp"]
    tested = {frozenset(("lightgbm", "random_forest"))}
    wrong = (
        "LightGBM had a higher mean macro-F1 than Random Forest, but the difference was not "
        "tested for significance."
    )
    assert tested_pair_called_untested(wrong, known, tested)
    right = "LightGBM versus the ResNet-MLP was not tested for significance."
    assert tested_pair_called_untested(right, known, tested) is None
    assert NOVELTY.search("this study uniquely evaluates LightGBM")
    assert OVERFIT.search("indicating overfitting to the majority class")
    assert _lower_first("Signal-processing feature construction").startswith("signal-processing")


def test_v14_false_positive_direction_and_fragments() -> None:
    from cyberlab_manuscript.consistency import fpr_claim_problem

    def m(fpr: float) -> dict[str, Any]:
        return {"aggregate": {"false_positive_rate": {"mean": fpr}}, "per_class": {}}

    a = {"models": {"lightgbm": m(0.2247), "random_forest": m(0.3897), "resnet_mlp": m(0.3712)}}
    known = ["lightgbm", "random_forest", "resnet_mlp"]
    wrong = (
        "The false positive rate is lower for Random Forest compared to LightGBM and ResNet-MLP."
    )
    assert fpr_claim_problem(wrong, a, known)
    assert fpr_claim_problem("Random forest minimizes false alarms best.", a, known)
    assert fpr_claim_problem("LightGBM had the lowest false-positive rate.", a, known) is None
    assert fpr_claim_problem("Random forest had a higher false-positive rate.", a, known) is None
    assert strip_internal_ids("leakage (Validation Warnings). Next.") == "leakage. Next."
    assert strip_internal_ids("Metrics matter. This aligns with\n\nNext para.") == (
        "Metrics matter.\n\nNext para."
    )


def test_v20_claims_are_checked() -> None:
    from cyberlab_manuscript.consistency import COMPARE, fpr_claim_problem

    def m(fpr: float) -> dict[str, Any]:
        return {"aggregate": {"false_positive_rate": {"mean": fpr}}, "per_class": {}}

    a = {"models": {"lightgbm": m(0.2247), "random_forest": m(0.3897)}}
    known = ["lightgbm", "random_forest"]
    s = (
        "The higher macro-F1 scores suggest better performance, but random forest has a lower "
        "false positive rate compared to LightGBM."
    )
    assert fpr_claim_problem(s, a, known)
    assert COMPARE.search("LightGBM achieves different performance from random forest")
    low = "LightGBM has lower recall for Worms and Backdoor."
    assert "Worms" in (class_claim_problem(low, _analysis(), known) or "")
    assert strip_internal_ids("# Title\n\n## Related Work\n\n# Deep Learning\nText.") == (
        "# Title\n\n## Related Work\n\nText."
    )


def test_pilot_benchmark_draft_problems() -> None:
    from cyberlab_manuscript.builder import link_author_year
    from cyberlab_manuscript.consistency import (
        NOT_REPORTED,
        SUPERIORITY,
        absolute_recall_problem,
        consistency_issues,
    )
    from cyberlab_orchestrator.agents.reviewer import backfill_related_work

    # added Related Work goes under its heading, not above the Abstract
    md = "# T\n\n## Abstract\n\nA deep tabular study.\n\n## Related Work\n\n## Methodology\n\nM.\n"
    papers = {f"K{i}": {"title": f"Paper {i}", "authors": ["A B"]} for i in range(20)}
    out, n = backfill_related_work(md, papers, {})
    assert out.index("## Related Work") < out.index("Paper") and out.startswith("# T")
    assert n == 12  # capped to the closest papers

    # bare citation keys become citations
    cites = {"India2024enhanced": {"status": "Verified"}}
    assert "[@India2024enhanced]" in link_author_year(
        "## Discussion\n\nConsistent with India2024enhanced, deep models lag.\n", cites
    )

    # absolute recall claims, 'ranks highest', 'does not evaluate FPR'
    a = {"models": {"xgboost": {"per_class": {"Worms": {"recall": 1.0}}}}}
    assert absolute_recall_problem(
        "XGBoost's low recall for rare classes like Worms.", a, ["xgboost"]
    )
    assert SUPERIORITY.search("While LightGBM ranks highest in macro-F1")
    assert NOT_REPORTED.search("the study does not evaluate other metrics like false positive rate")

    # the generated hypothesis verdict is not read as a claim
    gen = (
        "H2 (the FT-Transformer scores higher than the ResNet-MLP on macro-F1; 0.7102 vs "
        "0.7131) was not supported (one-sided paired permutation test on macro-F1, p = 0.635)."
    )
    an = {
        "models": {"ft_transformer": {}, "resnet_mlp": {}},
        "hypotheses": [
            {"id": "H2", "a": "ft_transformer", "b": "resnet_mlp", "result": "not supported"}
        ],
    }
    assert consistency_issues(f"# T\n\n## Conclusion\n\n{gen}\n", an) == []


def test_benchmark_v4_problems() -> None:
    from cyberlab_manuscript.builder import drop_repeated_sentences, link_author_year
    from cyberlab_manuscript.consistency import absolute_recall_problem, best_claim_problem

    def m(f1: float, worms: float) -> dict[str, Any]:
        return {
            "aggregate": {"macro_f1": {"mean": f1}},
            "per_class": {"Worms": {"recall": worms, "support": 8}},
        }

    a = {"models": {"xgboost": m(0.7736, 1.0), "lightgbm": m(0.7643, 0.875)}}
    known = ["xgboost", "lightgbm"]
    assert best_claim_problem(
        "LightGBM achieves the highest macro-F1 score among the models.", a, known
    )
    assert best_claim_problem("XGBoost achieves the highest macro-F1.", a, known) is None
    assert absolute_recall_problem(
        "For example, the recall for the smallest class, Worms, is particularly low.", a, known
    )
    cites = {"Siroj2025optimizing": {"status": "Verified", "authors": ["A Siroj"], "year": 2025}}
    assert "[@Siroj2025optimizing]" in link_author_year(
        "## Discussion\n\nAs in [Siroj et al., 2025], trees work.\n", cites
    )
    rw = (
        "# T\n\n## Related Work\n\nThese works explore deep learning models for intrusion "
        "detection but do not compare them with tree ensembles on NetFlow data. Recent work "
        "explores deep learning models for intrusion detection but does not compare them with "
        "tree ensembles on NetFlow data.\n\n## Methodology\n\nM.\n"
    )
    assert drop_repeated_sentences(rw).count("NetFlow data") == 1


def test_comma_counts_from_the_evidence_are_kept() -> None:
    from cyberlab_manuscript.builder import EvidenceReport, render_text

    rep = EvidenceReport()
    analysis = {"models": {}, "dataset": {"n_rows_clean": 48532}}
    out = render_text(
        "Rows after cleaning: 48,532 of 99,999.", analysis, {}, rep, "methodology", guardrail=True
    )
    assert "48,532" in out


def test_four_dataset_benchmark_draft_problems() -> None:
    from cyberlab_manuscript.builder import trim_citation_dumps
    from cyberlab_manuscript.consistency import absolute_recall_problem, compared_pairs, mentions
    from cyberlab_manuscript.evidence_text import benchmark_findings_text

    def m(worms: float, shell: float) -> dict[str, Any]:
        return {
            "aggregate": {"macro_f1": {"mean": 0.7}},
            "per_class": {
                "Worms": {"recall": worms, "support": 8},
                "Shellcode": {"recall": shell, "support": 30},
                "DoS": {"recall": 0.9, "support": 900},
            },
        }

    a = {"models": {"xgboost": m(1.0, 0.95), "lightgbm": m(0.875, 0.9)}}
    known = ["xgboost", "lightgbm", "random_forest", "resnet_mlp", "ft_transformer"]
    # class names before 'recall', and 'rare classes' without names
    assert absolute_recall_problem(
        "For rare classes like Worms and Shellcode, recall was low, with XGBoost achieving "
        "1.0000 on Worms.",
        a,
        known,
    )
    assert absolute_recall_problem("Per-class recall for rare attack classes was low.", a, known)
    assert absolute_recall_problem("Recall was high for DoS but low for Worms.", a, known) is None
    # group words stand for every such model in the study
    got = {n for _, n in mentions("Tree ensembles outperform deep tabular models.", known)}
    assert got == set(known)
    pairs = set(
        compared_pairs("Tree ensembles are more effective than deep tabular models.", known)
    )
    assert ("xgboost", "resnet_mlp") in pairs and ("lightgbm", "ft_transformer") in pairs
    # a citation group of 19 keys keeps the first four
    keys = "; ".join(f"@k{i}" for i in range(19))
    out = trim_citation_dumps(f"Research such as [{keys}] explores this. Two [@a; @b] stay.")
    assert "[@k0; @k1; @k2; @k3]" in out and "@k4" not in out and "[@a; @b]" in out
    # the cross-dataset result for the Abstract and Conclusion, with per-dataset verdicts
    analysis = {
        "models": {},
        "hypotheses": [{"id": "H1", "a": "xgboost", "b": "resnet_mlp", "result": "supported"}],
        "benchmark": {
            "datasets": ["main", "other"],
            "per_dataset": {"other": {"hypotheses": [{"id": "H1", "result": "not supported"}]}},
            "ranking": {
                "applicable": True,
                "average_rank": {"xgboost": 1.5, "resnet_mlp": 1.5001},
                "p_value": 0.107,
            },
        },
    }
    import cyberlab_manuscript.evidence_text as et

    real = et.dataset_label
    et.dataset_label = lambda d: d.upper()  # type: ignore[assignment]
    try:
        text = benchmark_findings_text(analysis)
    finally:
        et.dataset_label = real  # type: ignore[assignment]
    assert "XGBoost had the best average rank" in text
    assert "did not find a significant difference" in text
    assert "H1 held on one of the two datasets (not on OTHER)" in text


def test_validator_counts_runs_on_every_benchmark_dataset() -> None:
    from cyberlab_qa.scientific_validator import validate_experiment_configuration

    protocol = {
        "dataset_id": "a",
        "benchmark_datasets": ["b"],
        "models": [{"name": "rf"}],
        "seeds": [1, 2],
    }
    runs = [{"model": "rf", "seed": s, "status": "succeeded", "dataset": None} for s in (1, 2)]
    got = validate_experiment_configuration(protocol, runs, {"models": {}})
    assert got["status"] == "WARNING" and "rf seed 1 on b" in got["detail"]
    runs += [{"model": "rf", "seed": s, "status": "succeeded", "dataset": "b"} for s in (1, 2)]
    got = validate_experiment_configuration(protocol, runs, {"models": {}})
    assert "all 4 planned runs on 2 datasets" in got["detail"]


def test_four_dataset_v6_framing_is_kept() -> None:
    from cyberlab_manuscript.builder import strip_internal_ids
    from cyberlab_manuscript.consistency import compared_pairs, consistency_issues
    from cyberlab_manuscript.evidence_text import _states_all_hypotheses, forbidden

    known = ["lightgbm", "ft_transformer", "resnet_mlp", "random_forest", "xgboost"]
    question = (
        "This study evaluates whether deep tabular models like FT-Transformer and ResNet-MLP "
        "outperform tree ensembles like LightGBM and random forest."
    )
    assert forbidden(question, "", known) is None
    analysis = {
        "models": {n: {} for n in known},
        "hypotheses": [
            {"id": "H1", "a": "lightgbm", "b": "ft_transformer", "result": "supported"},
            {"id": "H3", "a": "lightgbm", "b": "random_forest", "result": "not supported"},
        ],
        "dataset": {"split_overlap_rows": 0},
    }
    lim = "First, it does not fully evaluate session-level or temporal leakage."
    md = f"# T\n\n## Introduction\n\n{question}\n\n## Limitations\n\n{lim}\n\n"
    assert consistency_issues(md, analysis) == []
    # the group word after ', suggesting that' is not an object of the comparison
    assert compared_pairs(
        "LightGBM outperforms the FT-Transformer, suggesting that tree ensembles remain strong.",
        known,
    ) == [("lightgbm", "ft_transformer")]
    assert _states_all_hypotheses("A (H1, supported) and B (H3, not supported).", analysis)
    assert strip_internal_ids("## Discussion\n\nThe study also reveals X.\n").endswith(
        "The study reveals X.\n"
    )


def test_journal_layout_pieces() -> None:
    from cyberlab_manuscript.builder import resolve_refs
    from cyberlab_manuscript.evidence_text import _setting
    from cyberlab_manuscript.figures import _cliques
    from cyberlab_manuscript.latex import markdown_to_latex

    md = (
        "## Results\n\nSee {{ref:table_main}} and {{ref:figure_ci}}.\n\n"
        "*Table 3. Main results per model (means and standard deviations over seeds).*\n\n"
        "*Figure 1. Macro-F1 of each model with 95% bootstrap confidence intervals.*\n"
    )
    assert "See Table 3 and Figure 1." in resolve_refs(md)
    # settings: three significant digits, never four decimals (that reads as a score)
    assert _setting(0.04429649570464297) == "4.43e-02" and _setting(0.9567) == "0.957"
    ranks = {"a": 1.75, "b": 2.25, "c": 2.75, "d": 4.0, "e": 4.25}
    assert _cliques(list(ranks), ranks, 3.05) == [(0, 4)]
    assert _cliques(list(ranks), ranks, 1.0) == [(0, 2), (3, 4)]
    tex = markdown_to_latex(
        "# T\n\n## Abstract\n\nShort.\n\n## Results\n\nAs Table 1 shows.\n\n### Main results\n\n"
        "*Table 1. Main results per model.*\n\n| Model | F1 |\n|---|---|\n| A | **0.9** |\n"
    )
    assert r"\begin{abstract}" in tex and r"Table~\ref{tab:1}" in tex and r"\label{tab:1}" in tex
    assert r"\subsection{Main results}" not in tex and r"\textbf{0.9}" in tex


def test_v10_ollama_draft_problems() -> None:
    from cyberlab_manuscript.builder import link_author_year, strip_internal_ids

    cites = {"Abbas2024x": {"status": "Verified", "authors": ["S Abbas"], "year": 2024}}
    md = (
        "## Related Work\n\nSmith et al. (2021) evaluated tree ensembles. Abbas et al. (2024) "
        "used deep models. The related work section provides a detailed comparison of prior "
        "research. It also situates the current study within existing research.\n\n"
        "## Methodology\n\nCite Sarhan, Layeghy and Portmann (2022) and the dataset.\n"
    )
    out = strip_internal_ids(link_author_year(md, cites))
    assert "Smith et al." not in out and "Abbas et al. [@Abbas2024x]" in out
    assert "section provides" not in out and "situates" not in out
    assert "Layeghy and Portmann (2022)" in out  # licence text is not prose
    intro = (
        "## Introduction\n\nThis study addresses these gaps by evaluating five models. The "
        "primary metric is macro-F1. Flow-based intrusion detection is critical for IoT "
        "networks.\n\n## Related Work\n\nX.\n"
    )
    fixed = strip_internal_ids(intro)
    assert (
        "## Introduction\n\nFlow-based intrusion detection is critical for IoT networks. " in fixed
    )
    assert "This study evaluates five models." in fixed


def test_findings_are_compact() -> None:
    from cyberlab_manuscript.evidence_text import findings_text

    a = {
        "models": {"a": {"aggregate": {"macro_f1": {"mean": 0.8, "sd": 0.01}}}},
        "hypotheses": [
            {
                "id": "H1",
                "a": "a",
                "b": "b",
                "metric": "macro_f1",
                "result": "supported",
                "a_mean": 0.8,
                "b_mean": 0.7,
                "test": {"p_value": 0.002},
                "p_holm": 0.006,
            }
        ],
    }
    text = findings_text(a)
    assert (
        "H1 (a scores higher than b on macro-F1) was supported (Holm-adjusted p = 0.006)." in text
    )
    assert "permutation" not in text and "0.8000 vs" not in text


def test_floats_follow_their_paragraph_and_journal_page() -> None:
    from cyberlab_api.journal import journal_page
    from cyberlab_manuscript.layout import place_floats

    md = (
        "# A study\n\n## Abstract\n\nWe test things [@K1].\n\n## Results\n\n"
        "Table 1 lists scores [@K2].\n\nFigure 1 shows them.\n\n### Main results\n\n"
        "*Table 1. Main results per model.*\n\n| Model | F1 |\n|---|---|\n| A | 0.9 |\n\n"
        "### Figures\n\n![Figure 1](data:image/png;base64,iVBORw0KGgo=)\n\n"
        "*Figure 1. Recall per class and model.*\n\n## Discussion\n\nText.\n\n"
        "## References\n\n- [K1] Ann Lee, Bo Kim (2020). First paper. Venue A. doi:10.1/a\n"
        "- [K2] Cy Dee (2021). Second paper. Venue B. doi:10.1/b\n"
    )
    out = place_floats(md)
    assert out.index("Table 1 lists") < out.index("*Table 1.") < out.index("Figure 1 shows")
    assert out.index("Figure 1 shows") < out.index("![Figure 1]")
    assert "### Main results" not in out and "### Figures" not in out
    page = journal_page(md, 3)
    assert "TABLE I</span>" in page and "<b>Fig. 1.</b>" in page and "Table I lists" in page
    assert '<li id="ref-K2"><span class="n">[1]</span> C. Dee' in page  # body citation order


def test_generalization_study_v2_fixes() -> None:
    from cyberlab_manuscript.evidence_text import benchmark_findings_text, efficiency_text
    from cyberlab_manuscript.layout import ieee_reference, references

    md = (
        "## References\n\n- [Fu2023x] Yan Fu, Ann Lee (None). DLNID model. . doi:None\n"
        "- [Ab2024y] Sam AboulEla, Rana Kashef (2024). MM-NIDS. Sensors. doi:10.1/b\n"
    )
    refs = references(md)
    assert set(refs) == {"Fu2023x", "Ab2024y"}  # a missing year no longer drops the paper
    before, venue, after = ieee_reference(refs["Ab2024y"])
    assert before.startswith("S. AboulEla and R. Kashef, ") and after == ", 2024, doi: 10.1/b."
    eff = {
        "models": {
            "rf": {"efficiency": {"train_seconds": 4.4, "inference_ms_per_1000": 10.3}},
            "xgb": {"efficiency": {"train_seconds": 4.7, "inference_ms_per_1000": 0.0}},
        }
    }
    assert "< 0.1 to 10.3 ms per 1,000 test rows" in efficiency_text(eff)
    a = {
        "models": {},
        "benchmark": {"datasets": ["x", "y"], "per_dataset": {}, "ranking": {}},
        "transfer": {
            "models": {
                "xgboost": {"in_domain": 0.9231, "cross_domain": 0.4560},
                "lightgbm": {"in_domain": 0.9222, "cross_domain": 0.4174},
            }
        },
    }
    assert "fell from about 0.92–0.92 in-domain to 0.42–0.46" in benchmark_findings_text(a)


def test_sentence_without_words_does_not_crash_the_repeat_check() -> None:
    """A wordless sentence ('H1.') before a long one divided by zero and stopped the writer."""
    from cyberlab_manuscript.builder import drop_repeated_sentences

    md = (
        "## Discussion\n\nH1. The tree ensembles reached higher macro scores across most of "
        "the evaluated network datasets in this study.\n"
    )
    assert "tree ensembles" in drop_repeated_sentences(md)


def test_listed_verdicts_are_not_said_twice() -> None:
    from cyberlab_manuscript.builder import tidy_prose

    out = tidy_prose("On X, H1 (supported) and H2 (supported) were supported, so A beat B.")
    assert out == "On X, H1 and H2 were supported, so A beat B."
    # a verdict that disagrees with the wording is left visible
    out = tidy_prose("H1 (supported) and H3 (not supported) were supported.")
    assert "(not supported)" in out


def test_findings_are_added_only_where_missing() -> None:
    from cyberlab_orchestrator.agents.reviewer import ensure_findings

    analysis = {
        "models": {"xgboost": {"aggregate": {"macro_f1": {"mean": 0.7674, "sd": 0.0044}}}},
        "hypotheses": [
            {"id": "H1", "a": "xgboost", "b": "rf", "result": "supported", "p_holm": 0.003},
            {"id": "H2", "a": "xgboost", "b": "mlp", "result": "supported", "p_holm": 0.006},
        ],
    }
    md = (
        "# T\n\n## Abstract\n\nXGBoost reached 0.7674 ± 0.0044; H1 (supported).\n\n"
        "## Introduction\n\nText.\n\n## Conclusion\n\nShort.\n\n## Evidence\n"
    )
    out, added = ensure_findings(md, analysis)
    abstract = out.split("## Abstract")[1].split("## Introduction")[0]
    assert "H2" in abstract
    assert "highest mean" not in abstract  # the headline score is already there
    assert abstract.count("H1") == 1
    assert "Abstract" in added


def test_related_work_is_not_padded_when_the_writer_cites_enough() -> None:
    from cyberlab_orchestrator.agents.reviewer import ENOUGH_CITED, backfill_related_work

    papers = {f"K{i}": {"title": f"Paper {i}", "authors": ["A B"]} for i in range(30)}
    cites = "; ".join(f"@K{i}" for i in range(ENOUGH_CITED))
    md = f"## Related Work\n\nPrior work [{cites}].\n\n## Methodology\n\nM.\n"
    out, n = backfill_related_work(md, papers, {})
    assert n == 0 and out == md


def test_study_scope_lists_every_dataset_and_analysis() -> None:
    from cyberlab_orchestrator.agents.writing import study_scope

    analysis = {
        "models": {
            "xgboost": {"permutation_importance": {"A": 0.1}, "shap_importance": {"A": 0.2}}
        },
        "benchmark": {"datasets": ["nf_unsw_nb15_v2", "nf_ton_iot_v2"]},
        "transfer": {"datasets": ["nf_unsw_nb15_v2", "nf_ton_iot_v2"]},
        "hypotheses": [{"id": "H1"}],
    }
    scope = study_scope(analysis)
    assert len(scope["datasets"]) == 2
    text = " ".join(scope["analyses_run"])
    assert "2 datasets" in text and "SHAP" in text and "generalization" in text
    assert scope["analyses_not_run"] == ["ablation"]


def test_evidence_lock_adds_only_the_missing_hypotheses() -> None:
    from cyberlab_manuscript.evidence_text import missing_findings

    analysis = {
        "models": {"xgboost": {"aggregate": {"macro_f1": {"mean": 0.7655, "sd": 0.0115}}}},
        "hypotheses": [
            {"id": "H1", "a": "xgboost", "b": "rf", "result": "supported", "p_holm": 0.004},
            {"id": "H2", "a": "lightgbm", "b": "mlp", "result": "supported", "p_holm": 0.004},
        ],
    }
    add = missing_findings("XGBoost reached 0.7655 ± 0.0115; H1 (supported).", analysis)
    assert add.startswith("H2") and "H1" not in add and "highest mean" not in add
    assert missing_findings("H1 (supported) and H2 (supported) at 0.7655.", analysis) == ""


def test_an_ablation_variant_that_leads_a_dataset_is_reported() -> None:
    from cyberlab_manuscript.evidence_text import benchmark_discussion_text

    analysis = {
        "models": {
            "xgboost": {"template": "xgboost", "role": "candidate"},
            "xgboost_no_ttl": {"template": "xgboost", "role": "ablation"},
        },
        "benchmark": {
            "datasets": ["nf_unsw_nb15_v2", "nf_ton_iot_v2"],
            "scores": {
                "nf_unsw_nb15_v2": {"xgboost": 0.77, "xgboost_no_ttl": 0.73},
                "nf_ton_iot_v2": {"xgboost": 0.60, "xgboost_no_ttl": 0.65},
            },
            "per_dataset": {},
        },
    }
    text = benchmark_discussion_text(analysis)
    assert "help on some datasets but not on these" in text


def test_verdict_lists_without_a_verb_read_as_sentences() -> None:
    from cyberlab_manuscript.builder import tidy_prose

    assert (
        tidy_prose("On that dataset H1 (supported) and H2 (supported); neither held elsewhere.")
        == "On that dataset H1 and H2 were supported; neither held elsewhere."
    )
    assert (
        tidy_prose("lowered macro-F1 (H3 (supported), H4 (supported)), but")
        == "lowered macro-F1 (H3 and H4 supported), but"
    )
    assert tidy_prose("(H1 (supported); H2 (not supported))") == "(H1 supported, H2 not supported)"


def test_ablation_numbers_match_the_hypothesis_testing_the_same_pair() -> None:
    from cyberlab_manuscript.evidence_text import ablation_view

    analysis = {
        "ablations": [
            {
                "model": "xgb_no_ttl",
                "base": "xgb",
                "effect": {"point": 0.02, "low": -0.0004, "high": 0.037},
                "p_holm": 0.046,
                "significant": True,
            },
        ],
        "hypotheses": [
            {
                "id": "H3",
                "a": "xgb",
                "b": "xgb_no_ttl",
                "p_holm": 0.046,
                "result": "supported",
                "effect": {"point": 0.0184, "low": -0.0019, "high": 0.0373},
            },
        ],
    }
    x = ablation_view(analysis)[0]
    assert x["effect"]["low"] == -0.0019 and x["significant"]

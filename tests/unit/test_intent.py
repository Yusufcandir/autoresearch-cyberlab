"""The protocol tests the researcher's own question; literature stays on topic."""

from __future__ import annotations

from cyberlab_literature import Paper
from cyberlab_orchestrator.agents.literature import relevance
from cyberlab_orchestrator.agents.methodology import _enforce_intent
from cyberlab_protocol import default_protocol
from cyberlab_protocol.intent import research_intent

GOAL = (
    "Investigate how well logistic regression, random forest, XGBoost and an MLP detect the "
    "rarest attack classes. Use balanced accuracy as the primary metric and report per-class "
    "recall. Test whether random forest achieves higher balanced accuracy than logistic "
    "regression, and whether XGBoost achieves higher balanced accuracy than the MLP."
)


def test_stated_hypotheses_and_primary_metric_are_read_from_the_goal() -> None:
    intent = research_intent(GOAL, [])
    assert intent["primary_metric"] == "balanced_accuracy"
    assert intent["hypotheses"] == [
        ("random_forest", "logistic_regression", "balanced_accuracy"),
        ("xgboost", "mlp", "balanced_accuracy"),
    ]
    assert (
        research_intent("Compare four models on CIC-IDS2017 in general terms.", [])["hypotheses"]
        == []
    )


def test_protocol_is_forced_to_test_the_goal_and_drops_untestable_questions() -> None:
    base = default_protocol("p", "cicids2017-mlcsv-v1")
    base = base.model_copy(
        update={
            "research_questions": [
                *base.research_questions,
                "What is the real-time performance and scalability of these models?",
            ]
        }
    )
    proto, notes = _enforce_intent(base, research_intent(GOAL, []), GOAL)
    assert [(h.comparison, h.primary_metric) for h in proto.hypotheses] == [
        ("random_forest > logistic_regression", "balanced_accuracy"),
        ("xgboost > mlp", "balanced_accuracy"),
    ]
    assert proto.hypotheses[0].statement == (
        "Random forest achieves higher balanced accuracy than logistic regression."
    )
    assert not any("real-time" in q for q in proto.research_questions)
    assert proto.research_questions[0].startswith(
        "Does random forest achieve higher balanced accuracy"
    )
    assert any("removed" in n for n in notes)


def test_metric_only_goal_updates_the_default_hypotheses() -> None:
    base = default_protocol("p", "cicids2017-mlcsv-v1")
    goal = "Compare the four models. Primary metric: MCC."
    proto, _ = _enforce_intent(base, research_intent(goal, []), goal)
    assert {h.primary_metric for h in proto.hypotheses} == {"mcc"}


def test_off_topic_papers_score_zero() -> None:
    assert (
        relevance(
            Paper(title="Prediction of low birth weight using Random Forest", doi="x", year=2017)
        )
        == 0
    )
    assert (
        relevance(Paper(title="Stroke disease classification with XGBoost", doi="x", year=2025))
        == 0
    )
    assert (
        relevance(Paper(title="Network intrusion detection with deep learning", doi="x", year=2023))
        > 0
    )
    assert (
        relevance(
            Paper(
                title="A tabular benchmark", doi="x", year=2023, abstract="We detect DDoS attacks."
            )
        )
        > 0
    )


def test_model_settings_are_reviewed_defaults_unless_the_pi_asks() -> None:
    from cyberlab_orchestrator.agents.methodology import _fixed_params
    from cyberlab_tabular.templates import DEFAULT_PARAMS

    base = default_protocol("p", "cicids2017-mlcsv-v1")
    agent_choice = base.model_copy(
        update={
            "models": [
                m.model_copy(update={"params": {"max_depth": 5}})
                if m.template == "random_forest"
                else m
                for m in base.models
            ]
        }
    )
    proto, _ = _fixed_params(agent_choice, "")
    rf = next(m for m in proto.models if m.template == "random_forest")
    assert rf.params == DEFAULT_PARAMS["random_forest"]  # the agent's max_depth=5 is ignored
    proto, notes = _fixed_params(agent_choice, "use random_forest max_depth 20")
    rf = next(m for m in proto.models if m.template == "random_forest")
    assert rf.params["max_depth"] == 20 and any("PI-requested" in n for n in notes)


def test_ablation_variants_survive_the_goals_model_line_up() -> None:
    from cyberlab_schemas import Hypothesis, ModelSpec

    goal = (
        "Compare random forest, XGBoost, LightGBM, a ResNet-MLP and an FT-Transformer with "
        "macro-F1 as the primary metric. Test whether XGBoost beats the FT-Transformer and "
        "whether LightGBM beats the ResNet-MLP. Run an ablation study: XGBoost and LightGBM "
        "retrained without the TTL features (MIN_TTL, MAX_TTL)."
    )
    base = default_protocol("p", "cicids2017-mlcsv-v1")
    models = [
        ModelSpec(name=n, template=n, params={}, role="candidate")
        for n in ("random_forest", "xgboost", "lightgbm", "resnet_mlp", "ft_transformer")
    ] + [
        ModelSpec(
            name=f"{n}_no_ttl",
            template=n,
            params={"drop_features": ["MIN_TTL", "MAX_TTL"]},
            role="ablation",
        )
        for n in ("xgboost", "lightgbm")
    ]
    hyps = [
        Hypothesis(
            id="H1", statement="a", comparison="xgboost > ft_transformer", primary_metric="macro_f1"
        ),
        Hypothesis(
            id="H3", statement="b", comparison="xgboost > xgboost_no_ttl", primary_metric="macro_f1"
        ),
        Hypothesis(
            id="H4",
            statement="c",
            comparison="lightgbm > lightgbm_no_ttl",
            primary_metric="macro_f1",
        ),
    ]
    base = base.model_copy(update={"models": models[:3] + models[5:], "hypotheses": hyps})
    proto, _ = _enforce_intent(base, research_intent(goal, []), goal)
    names = {m.name for m in proto.models}
    assert {"xgboost_no_ttl", "lightgbm_no_ttl", "resnet_mlp", "ft_transformer"} <= names
    assert next(m for m in proto.models if m.name == "xgboost_no_ttl").params["drop_features"]
    comps = [h.comparison for h in proto.hypotheses]
    assert "xgboost > xgboost_no_ttl" in comps and "lightgbm > lightgbm_no_ttl" in comps
    assert [h.id for h in proto.hypotheses] == [f"H{i}" for i in range(1, len(comps) + 1)]


def test_every_ablation_variant_gets_a_hypothesis() -> None:
    from cyberlab_schemas import ModelSpec

    goal = (
        "Compare XGBoost and random forest on macro-F1, with an ablation without the TTL features."
    )
    base = default_protocol("p", "cicids2017-mlcsv-v1")
    models = [
        ModelSpec(name="random_forest", template="random_forest", params={}, role="baseline"),
        ModelSpec(name="xgboost", template="xgboost", params={}, role="candidate"),
        ModelSpec(
            name="xgboost_no_ttl",
            template="xgboost",
            params={"drop_features": ["MIN_TTL"]},
            role="ablation",
        ),
    ]
    base = base.model_copy(update={"models": models})
    proto, _ = _enforce_intent(base, research_intent(goal, []), goal)
    comps = [h.comparison for h in proto.hypotheses]
    assert comps.count("xgboost > xgboost_no_ttl") == 1
    assert [h.id for h in proto.hypotheses] == [f"H{i}" for i in range(1, len(comps) + 1)]

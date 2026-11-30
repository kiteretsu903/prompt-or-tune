from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bird_eval.ledger import LedgerRecord
from bird_eval.router import (
    DualGateSummary,
    PreRouteFeatures,
    SupervisedPreRouter,
    extract_pre_route_features,
    fit_supervised_pre_router,
    heuristic_complexity_score,
    predict_heuristic_pre_route,
    simulate_dual_gate_cascade,
    simulate_matched_random_dual_gate,
)
from bird_eval.schema_card import ColumnSchema, SchemaCard, TableSchema
from bird_eval.stats import simulate_execution_cascade


def feature(example_id="a", **changes):
    base = PreRouteFeatures(example_id, "db", 5, 1, False, 3, 1, 4, False, 0.5, False)
    return replace(base, **changes)


def record(example_id="a", **changes):
    values = dict(
        run_id="synthetic",
        arm="fast",
        model_id="offline",
        example_id=example_id,
        db_id="db",
        contract_valid=True,
        readonly_safe=True,
        exec_status="ok",
        ex_score=1,
        pred_empty=False,
        estimated_cost_usd=0.25,
    )
    values.update(changes)
    return LedgerRecord(**values)


def schema(table="orders", columns=("customer_id", "total")):
    return SchemaCard(
        db_id="db",
        tables=[
            TableSchema(
                name=table,
                ddl="secretddl",
                foreign_keys=[],
                samples={"total": ["secretsample"]},
                columns=[
                    ColumnSchema(name=c, type="TEXT", notnull=False, default=None, pk=0)
                    for c in columns
                ],
            )
        ],
    )


def extract(question, evidence=None, card=None):
    return extract_pre_route_features(
        {"example_id": "a", "db_id": "db", "question": question, "evidence": evidence},
        card if card is not None else schema(),
    )


def test_feature_counts_identifiers_and_frozen_dataclass():
    result = extract(
        "What total? Show orders!!",
        "  use\t annual\n totals  ",
        schema("order details", ("total", "customer\tid")),
    )
    assert result == PreRouteFeatures("a", "db", 4, 2, False, 3, 1, 2, True, 0.5, False)
    with pytest.raises(FrozenInstanceError):
        result.question_words = 99


@pytest.mark.parametrize("evidence", [None, "", " \t\n"])
def test_empty_evidence(evidence):
    result = extract("total", evidence)
    assert result.evidence_empty is True
    assert result.evidence_words == 0


def test_missing_evidence_and_multiple_tables():
    card = schema()
    card.tables += schema("other", ("one",)).tables
    result = extract_pre_route_features(
        {"example_id": "x", "db_id": "db", "question": "total"},
        card,
    )
    assert result.example_id == "x"
    assert result.evidence_empty is True
    assert (result.num_tables, result.num_columns) == (2, 3)


def test_feature_extraction_rejects_mismatched_database_identity():
    with pytest.raises(ValueError, match="Database identity"):
        extract_pre_route_features(
            {"example_id": "a", "db_id": "other", "question": "total"},
            schema(),
        )


@pytest.mark.parametrize(
    ("question", "words", "sentences"),
    [
        ("", 0, 0),
        (" \t\n", 0, 0),
        ("?!...", 0, 1),
        ("a_b 123 café 中文", 3, 1),
        ("One... Two?! Three.", 3, 3),
    ],
)
def test_question_token_and_sentence_edges(question, words, sentences):
    result = extract(question)
    assert (result.question_words, result.sentence_count) == (words, sentences)


@pytest.mark.parametrize(
    ("question", "overlap"),
    [
        ("List all orders with total", 1.0),
        ("orders orders mystery", 2 / 3),
        ("orders TOTAL mystery", 2 / 3),
        ("customer_id", 0.0),
        (
            "the a an of in to for is are was were what which who how many list all with "
            "that have has had by on from and or at as be their its give find show state name names",
            0.0,
        ),
        ("secretddl secretsample mystery", 0.0),
        ("id x 12", 0.0),
    ],
)
def test_lexical_overlap_uses_question_tokens_and_schema_names_only(question, overlap):
    assert extract(question).schema_lexical_overlap == pytest.approx(overlap)


def test_empty_schema_and_spaced_table_identifier():
    result = extract("orders", card=SchemaCard(db_id="db", tables=[]))
    assert (result.num_tables, result.num_columns, result.schema_lexical_overlap) == (0, 0, 0)
    assert result.has_spaced_identifiers is False
    assert extract("orders", card=schema("order details")).has_spaced_identifiers is True


@pytest.mark.parametrize(
    "cue",
    [
        "ratio",
        "percentage",
        "percent",
        "proportion",
        "rate",
        "exceed",
        "exceeds",
        "above the average",
        "more than the average",
        "less than the average",
        "consecutive",
        "tie",
        "ties",
        "difference",
        "subtract",
        "divide",
        "rank",
        "nth",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "between",
        "compared",
        "versus",
        "neither",
        "both",
        "except",
        "without",
        "never",
    ],
)
def test_analytical_cues_match_case_insensitively(cue):
    assert extract(f"Show {cue.upper()} values?").has_complex_analytical_cue is True


@pytest.mark.parametrize("question", ["prorated ratings", "rankings", "untied", "otherwise"])
def test_analytical_cues_require_word_boundaries(question):
    assert extract(question).has_complex_analytical_cue is False


def test_extraction_never_reads_gold_difficulty_or_outcomes():
    class OnlyPreExecutionFields(dict):
        def __getitem__(self, key):
            assert key in {"example_id", "db_id", "question", "evidence"}
            return super().__getitem__(key)

        def get(self, key, default=None):
            assert key in {"example_id", "db_id", "question", "evidence"}
            return self[key] if key in self else default

        def __iter__(self):
            raise AssertionError("Must not iterate over potentially sealed fields")

    item = OnlyPreExecutionFields(
        example_id="a",
        db_id="db",
        question="total",
        evidence="",
        SQL="never read",
        difficulty="never read",
        ex_score="never read",
    )
    before = {k: dict.__getitem__(item, k) for k in dict.keys(item)}
    assert extract_pre_route_features(item, schema()) == extract("total", "")
    assert {k: dict.__getitem__(item, k) for k in dict.keys(item)} == before


@pytest.mark.parametrize(
    ("changes", "score"),
    [
        ({}, 0),
        ({"question_words": 24}, 0),
        ({"question_words": 25}, 2),
        ({"sentence_count": 2}, 2),
        ({"question_words": 30, "sentence_count": 3}, 2),
        ({"evidence_empty": True}, 1),
        ({"has_complex_analytical_cue": True}, 1),
        ({"schema_lexical_overlap": 0.149}, 1),
        ({"schema_lexical_overlap": 0.15}, 0),
        ({"num_columns": 99}, 0),
        ({"num_columns": 100}, 1),
        ({"has_spaced_identifiers": True}, 0),
    ],
)
def test_heuristic_addends_and_boundaries(changes, score):
    assert heuristic_complexity_score(feature(**changes)) == score


def test_heuristic_threshold_and_optional_spaced_guard():
    risky = feature(
        question_words=25,
        sentence_count=2,
        evidence_empty=True,
        has_complex_analytical_cue=True,
        schema_lexical_overlap=0,
        num_columns=100,
        has_spaced_identifiers=True,
    )
    assert heuristic_complexity_score(risky) == 6
    assert heuristic_complexity_score(risky, include_spaced_guard=True) == 7
    spaced = feature(has_spaced_identifiers=True, evidence_empty=True)
    assert predict_heuristic_pre_route([spaced]) == {"a": False}
    assert predict_heuristic_pre_route([spaced], include_spaced_guard=True) == {"a": True}
    assert predict_heuristic_pre_route([risky], threshold=6) == {"a": True}
    assert predict_heuristic_pre_route([risky], threshold=7) == {"a": False}
    assert predict_heuristic_pre_route([feature()], threshold=0) == {"a": True}


@pytest.mark.parametrize("features", [[], [feature(), feature()]])
def test_heuristic_rejects_empty_or_duplicate_ids(features):
    with pytest.raises(ValueError):
        predict_heuristic_pre_route(features)


def gate_records():
    fast = [
        record("correct"),
        record("silent", ex_score=0),
        record("contract", contract_valid=False),
        record("unsafe", readonly_safe=False),
        record("timeout", exec_status="timeout"),
        record("empty", pred_empty=True, ex_score=0),
        record("truncated", finish_reason="length"),
        record("error", error="provider failed"),
        record("incomplete", incomplete_details={"reason": "max_output_tokens"}),
    ]
    fallback = [record(r.example_id, estimated_cost_usd=1.0) for r in fast]
    return fast, fallback


def test_default_all_false_matches_existing_execution_cascade():
    fast, fallback = gate_records()
    baseline = simulate_execution_cascade(fast, fallback)
    result = simulate_dual_gate_cascade(fast, fallback, {r.example_id: False for r in fast})
    assert result.final_ex == baseline.final_ex
    assert result.post_escalation_rate == result.total_frontier_rate == baseline.escalation_rate
    assert result.post_rescued == baseline.recovered_error_count
    assert result.residual_silent_semantic_errors == baseline.residual_silent_semantic_errors
    assert result.total_cost_usd == baseline.total_cost_usd


def test_default_matched_random_keeps_empty_output_without_pre_routing():
    fast = [record(ex_score=0, pred_empty=True)]
    fallback = [record(estimated_cost_usd=1.0)]
    result = simulate_matched_random_dual_gate(fast, fallback, 0.0, n_trials=1)
    assert result["mean_final_ex"] == 0
    assert result["mean_total_frontier_rate"] == 0
    assert result["mean_total_cost_usd"] == 0.25


@pytest.mark.parametrize("escalate_on_empty", [False, True])
@pytest.mark.parametrize("unknown_cost", [False, True])
def test_all_false_is_exactly_existing_execution_cascade(escalate_on_empty, unknown_cost):
    fast, fallback = gate_records()
    if unknown_cost:
        fast[0] = fast[0].model_copy(update={"estimated_cost_usd": None})
    baseline = simulate_execution_cascade(fast, fallback, escalate_on_empty)
    result = simulate_dual_gate_cascade(
        fast,
        fallback[::-1],
        {r.example_id: False for r in fast},
        escalate_on_empty=escalate_on_empty,
    )
    assert isinstance(result, DualGateSummary)
    assert result.final_ex == baseline.final_ex
    assert result.total_frontier_rate == result.post_escalation_rate == baseline.escalation_rate
    assert result.post_rescued == baseline.recovered_error_count
    assert result.residual_silent_semantic_errors == baseline.residual_silent_semantic_errors
    assert result.total_cost_usd == baseline.total_cost_usd
    assert (
        result.pre_route_count == result.pre_route_rescued == result.pre_route_silent_rescued == 0
    )
    assert result.pre_route_rate == 0
    assert result.pre_route_precision_on_frontier_wins is None


def test_three_billing_paths_and_no_record_mutation():
    fast = [
        record("pre", ex_score=0, estimated_cost_usd=100),
        record("post", exec_status="timeout", estimated_cost_usd=2),
        record("keep", estimated_cost_usd=3),
    ]
    fallback = [
        record("pre", estimated_cost_usd=5),
        record("post", estimated_cost_usd=7),
        record("keep", estimated_cost_usd=1000),
    ]
    before = [r.model_dump() for r in fast + fallback]
    result = simulate_dual_gate_cascade(fast, fallback, {"pre": True, "post": False, "keep": False})
    assert result.n == 3 and result.final_ex == 1
    assert result.total_cost_usd == 17  # 5 + (2 + 7) + 3
    assert result.cost_per_1k_usd == pytest.approx(17000 / 3)
    assert result.pre_route_count == result.post_escalation_count == 1
    assert result.pre_route_rate == result.post_escalation_rate == 1 / 3
    assert result.total_frontier_rate == 2 / 3
    assert result.pre_route_rescued == result.pre_route_silent_rescued == result.post_rescued == 1
    assert [r.model_dump() for r in fast + fallback] == before
    with pytest.raises(FrozenInstanceError):
        result.n = 0


@pytest.mark.parametrize(
    ("pre", "post", "missing_arm", "unknown"),
    [
        (True, False, "fast", False),
        (True, False, "fallback", True),
        (False, True, "fast", True),
        (False, True, "fallback", True),
        (False, False, "fast", True),
        (False, False, "fallback", False),
    ],
)
def test_only_billed_unknown_costs_propagate(pre, post, missing_arm, unknown):
    fast = record(
        exec_status="timeout" if post else "ok",
        estimated_cost_usd=None if missing_arm == "fast" else 2,
    )
    fallback = record(estimated_cost_usd=None if missing_arm == "fallback" else 5)
    result = simulate_dual_gate_cascade([fast], [fallback], {"a": pre})
    assert (result.total_cost_usd is None) is unknown
    assert (result.cost_per_1k_usd is None) is unknown
    if not unknown:
        assert result.total_cost_usd == (5 if pre else 2)


def test_zero_cost_and_failed_fallback_are_preserved():
    result = simulate_dual_gate_cascade(
        [record(estimated_cost_usd=None)],
        [record(estimated_cost_usd=0, error="failed", raw_output="retained", ex_score=1)],
        {"a": True},
    )
    assert result.final_ex == 0
    assert result.total_cost_usd == result.cost_per_1k_usd == 0
    assert result.pre_route_rescued == 0


@pytest.mark.parametrize("escalate_on_empty", [False, True])
def test_precision_and_recall_count_all_eligible_silent_wins(escalate_on_empty):
    fast = [
        record("hit", ex_score=0),
        record("miss", ex_score=0),
        record("waste"),
        record("post", exec_status="timeout"),
        record("empty", ex_score=0, pred_empty=True),
    ]
    fallback = [record(r.example_id) for r in fast]
    result = simulate_dual_gate_cascade(
        fast,
        fallback,
        {"hit": True, "miss": False, "waste": True, "post": True, "empty": True},
        escalate_on_empty=escalate_on_empty,
    )
    assert result.pre_route_rescued == 3
    assert result.pre_route_precision_on_frontier_wins == 3 / 4
    assert result.pre_route_silent_rescued == (1 if escalate_on_empty else 2)
    assert result.pre_route_recall_on_silent_wins == (1 / 2 if escalate_on_empty else 2 / 3)
    assert result.residual_silent_semantic_errors == 1


def test_no_silent_wins_has_undefined_recall():
    result = simulate_dual_gate_cascade([record()], [record()], {"a": False})
    assert result.pre_route_recall_on_silent_wins is None


@pytest.mark.parametrize("escalate_on_empty", [False, True])
def test_pre_routing_skips_every_post_gate_and_counts_only_silent_eligible_rescues(
    escalate_on_empty,
):
    fast, fallback = gate_records()
    result = simulate_dual_gate_cascade(
        fast,
        fallback,
        {r.example_id: True for r in fast},
        escalate_on_empty=escalate_on_empty,
    )
    assert result.pre_route_count == 9 and result.post_escalation_count == 0
    assert result.final_ex == result.pre_route_rate == result.total_frontier_rate == 1
    assert result.pre_route_rescued == 8
    assert result.pre_route_silent_rescued == (4 if escalate_on_empty else 5)
    assert result.pre_route_precision_on_frontier_wins == 8 / 9
    assert result.pre_route_recall_on_silent_wins == 1
    assert result.post_rescued == result.residual_silent_semantic_errors == 0
    assert result.total_cost_usd == 9


@pytest.mark.parametrize(
    ("fast", "fallback", "flags"),
    [
        ([], [], {}),
        ([record()], [], {"a": False}),
        ([], [record()], {"a": False}),
        ([record(), record()], [record()], {"a": False}),
        ([record()], [record(), record()], {"a": False}),
        ([record()], [record("b")], {"a": False}),
        ([record()], [record(db_id="other")], {"a": False}),
        ([record()], [record()], {}),
        ([record()], [record()], {"b": False}),
        ([record()], [record()], {"a": False, "extra": True}),
    ],
)
def test_cascade_rejects_alignment_and_flag_key_mismatches(fast, fallback, flags):
    with pytest.raises(ValueError):
        simulate_dual_gate_cascade(fast, fallback, flags)


@pytest.fixture
def training():
    features = [
        PreRouteFeatures("0", "db", 5, 1, False, 3, 1, 4, False, 0.5, False),
        PreRouteFeatures("1", "db", 10, 2, True, 0, 2, 40, True, 0.05, True),
        PreRouteFeatures("2", "db", 15, 3, False, 7, 3, 80, False, 0.25, True),
        PreRouteFeatures("3", "db", 20, 1, True, 0, 4, 120, True, 0.75, False),
        PreRouteFeatures("4", "db", 25, 2, False, 11, 5, 160, False, 0.9, False),
        PreRouteFeatures("5", "db", 30, 3, True, 0, 6, 200, True, 0.0, True),
        PreRouteFeatures("6", "db", 35, 1, False, 13, 7, 240, False, 1.0, True),
    ]
    fast = [
        record("0"),
        record("1", ex_score=0),
        record("2", exec_status="timeout"),
        record("3", ex_score=0, pred_empty=True),
        record("4", finish_reason="length"),
        record("5", ex_score=0),
        record("6", contract_valid=False),
    ]
    fallback = [record(str(i), error="failure" if i == 5 else None) for i in range(7)]
    return features, fast, fallback


@pytest.mark.parametrize(
    ("mode", "labels"),
    [
        ("frontier_only_win", [0, 1, 1, 1, 1, 0, 1]),
        ("silent_frontier_win", [0, 1, 0, 1, 1, 0, 0]),
    ],
)
def test_supervised_training_matches_specified_numeric_features_and_targets(training, mode, labels):
    features, fast, fallback = training
    router = fit_supervised_pre_router(
        features, fast[::-1], fallback[2:] + fallback[:2], target_mode=mode, seed=7
    )
    assert isinstance(router, SupervisedPreRouter)
    matrix = [
        [5, 1, 0, 3, 1, 4, 0, 0.5, 0],
        [10, 2, 1, 0, 2, 40, 1, 0.05, 1],
        [15, 3, 0, 7, 3, 80, 0, 0.25, 1],
        [20, 1, 1, 0, 4, 120, 1, 0.75, 0],
        [25, 2, 0, 11, 5, 160, 0, 0.9, 0],
        [30, 3, 1, 0, 6, 200, 1, 0.0, 1],
        [35, 1, 0, 13, 7, 240, 0, 1.0, 1],
    ]
    reference = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=7,
                    max_iter=500,
                ),
            ),
        ]
    ).fit(matrix, labels)
    probabilities = router.predict_proba(features)
    assert list(probabilities) == [f.example_id for f in features]
    assert list(probabilities.values()) == pytest.approx(reference.predict_proba(matrix)[:, 1])
    assert all(0 <= p <= 1 for p in probabilities.values())
    again = fit_supervised_pre_router(features[::-1], fast, fallback, target_mode=mode, seed=7)
    assert probabilities == pytest.approx(again.predict_proba(features), rel=1e-12, abs=1e-12)
    assert router.predict_proba(features[::-1]) == pytest.approx(probabilities, rel=1e-12, abs=1e-12)
    unseen_identity = replace(features[0], example_id="unseen", db_id="unseen-db")
    assert router.predict_proba([unseen_identity]) == pytest.approx(
        {"unseen": probabilities["0"]}, rel=1e-12, abs=1e-12
    )
    assert router.predict_pre_route(features) == {k: p >= 0.5 for k, p in probabilities.items()}
    boundary = probabilities["0"]
    assert router.predict_pre_route(features, threshold=boundary)["0"] is True
    assert all(router.predict_pre_route(features, threshold=0).values())
    assert not any(router.predict_pre_route(features, threshold=1).values())


@pytest.mark.parametrize("changes", [{"contract_valid": False}, {"readonly_safe": False}])
def test_silent_frontier_win_excludes_post_gate_failures_with_ok_execution(changes):
    with pytest.raises(ValueError, match="Training labels must contain both classes"):
        fit_supervised_pre_router(
            [feature("correct"), feature("invalid", question_words=25)],
            [record("correct"), record("invalid", ex_score=0, **changes)],
            [record("correct"), record("invalid")],
            target_mode="silent_frontier_win",
        )


@pytest.mark.parametrize("escalate_on_empty", [False, True])
def test_silent_frontier_win_empty_output_label_follows_post_gate(escalate_on_empty):
    features = [feature("correct"), feature("empty", question_words=25)]
    fast = [record("correct"), record("empty", ex_score=0, pred_empty=True)]
    fallback = [record("correct"), record("empty")]
    if escalate_on_empty:
        with pytest.raises(ValueError, match="Training labels must contain both classes"):
            fit_supervised_pre_router(
                features,
                fast,
                fallback,
                target_mode="silent_frontier_win",
                escalate_on_empty=True,
            )
    else:
        router = fit_supervised_pre_router(
            features,
            fast,
            fallback,
            target_mode="silent_frontier_win",
            escalate_on_empty=False,
        )
        probabilities = router.predict_proba(features)
        assert probabilities["empty"] > probabilities["correct"]


@pytest.mark.parametrize("mode", ["frontier_only_win", "silent_frontier_win"])
@pytest.mark.parametrize("positive", [False, True])
def test_supervised_rejects_single_class_labels(mode, positive):
    with pytest.raises(ValueError):
        fit_supervised_pre_router(
            [feature()], [record(ex_score=0 if positive else 1)], [record()], target_mode=mode
        )


def test_supervised_rejects_invalid_mode(training):
    with pytest.raises(ValueError):
        fit_supervised_pre_router(*training, target_mode="oracle")


@pytest.mark.parametrize("part", [0, 1, 2])
@pytest.mark.parametrize("problem", ["empty", "duplicate", "missing", "extra", "id", "db"])
def test_training_requires_strict_three_way_alignment(training, part, problem):
    inputs = [list(rows) for rows in training]
    rows = inputs[part]
    if problem == "empty":
        inputs[part] = []
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    else:
        update = {"example_id": "extra"} if problem in {"extra", "id"} else {"db_id": "other"}
        changed = replace(rows[0], **update) if part == 0 else rows[0].model_copy(update=update)
        if problem == "extra":
            rows.append(changed)
        else:
            rows[0] = changed
    with pytest.raises(ValueError):
        fit_supervised_pre_router(*inputs)


@pytest.mark.parametrize("features", [[], [feature(), feature()]])
def test_supervised_prediction_rejects_empty_and_duplicate_ids(training, features):
    router = fit_supervised_pre_router(*training)
    with pytest.raises(ValueError):
        router.predict_proba(features)
    with pytest.raises(ValueError):
        router.predict_pre_route(features)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan")])
def test_supervised_rejects_invalid_threshold(training, threshold):
    router = fit_supervised_pre_router(*training)
    with pytest.raises(ValueError):
        router.predict_pre_route([feature()], threshold=threshold)


def oracle_records():
    fast = [record(f"item-{i:02}", ex_score=int(i >= 10)) for i in range(20)]
    fallback = [record(r.example_id, estimated_cost_usd=1) for r in fast]
    return fast, fallback


def test_matched_random_is_deterministic_and_oracle_beats_random():
    fast, fallback = oracle_records()
    result = simulate_matched_random_dual_gate(fast, fallback, 0.5, n_trials=200, seed=42)
    assert result == simulate_matched_random_dual_gate(
        fast[::-1], fallback[::-1], 0.5, n_trials=200, seed=42
    )
    assert set(result) == {
        "pre_route_rate",
        "k_per_trial",
        "n_trials",
        "mean_final_ex",
        "std_final_ex",
        "mean_total_frontier_rate",
        "mean_total_cost_usd",
        "mean_cost_per_1k_usd",
    }
    assert result["pre_route_rate"] == 0.5 and result["k_per_trial"] == 10
    assert result["n_trials"] == 200 and result["std_final_ex"] > 0
    assert result["mean_final_ex"] == pytest.approx(0.75, abs=0.03)
    assert result["mean_total_frontier_rate"] == 0.5
    assert result["mean_total_cost_usd"] == 12.5
    assert result["mean_cost_per_1k_usd"] == 625
    oracle = simulate_dual_gate_cascade(
        fast, fallback, {r.example_id: i < 10 for i, r in enumerate(fast)}
    )
    assert oracle.final_ex == 1 and oracle.final_ex > result["mean_final_ex"]
    assert oracle.total_frontier_rate == result["mean_total_frontier_rate"]


@pytest.mark.parametrize("rate", [0.0, 1.0])
@pytest.mark.parametrize("escalate_on_empty", [False, True])
def test_random_boundary_rates_match_direct_cascade(rate, escalate_on_empty):
    fast, fallback = gate_records()
    expected = simulate_dual_gate_cascade(
        fast,
        fallback,
        {r.example_id: bool(rate) for r in fast},
        escalate_on_empty=escalate_on_empty,
    )
    result = simulate_matched_random_dual_gate(
        fast, fallback, rate, n_trials=1, escalate_on_empty=escalate_on_empty
    )
    assert result["k_per_trial"] == (len(fast) if rate else 0)
    assert result["mean_final_ex"] == expected.final_ex
    assert result["std_final_ex"] == 0
    assert result["mean_total_frontier_rate"] == expected.total_frontier_rate
    assert result["mean_total_cost_usd"] == expected.total_cost_usd
    assert result["mean_cost_per_1k_usd"] == expected.cost_per_1k_usd


def test_random_uses_rounded_budget_and_numpy_seed():
    fast = [record(str(i), ex_score=0) for i in range(5)]
    fallback = [record(str(i), ex_score=int(i == 2)) for i in range(5)]
    # default_rng(42).choice(5, size=2, replace=False) selects indices 0 and 3.
    result = simulate_matched_random_dual_gate(fast, fallback, 0.5, n_trials=1, seed=42)
    assert result["k_per_trial"] == 2
    assert result["mean_final_ex"] == 0
    # A population standard deviation over a single trial is zero.
    assert result["std_final_ex"] == 0


def test_random_unknown_cost_in_any_trial_propagates():
    fast, fallback = oracle_records()
    fallback[0] = fallback[0].model_copy(update={"estimated_cost_usd": None})
    result = simulate_matched_random_dual_gate(fast, fallback, 0.5)
    assert result["mean_total_cost_usd"] is None
    assert result["mean_cost_per_1k_usd"] is None


@pytest.mark.parametrize(
    ("rate", "trials"), [(-0.1, 1), (1.1, 1), (np.nan, 1), (0.5, 0), (0.5, -1)]
)
def test_random_rejects_invalid_rate_or_trial_count(rate, trials):
    with pytest.raises(ValueError):
        simulate_matched_random_dual_gate([record()], [record()], rate, n_trials=trials)


def test_random_rejects_invalid_alignment():
    with pytest.raises(ValueError):
        simulate_matched_random_dual_gate([], [], 0.5)
    with pytest.raises(ValueError):
        simulate_matched_random_dual_gate([record()], [record(db_id="other")], 0.5)

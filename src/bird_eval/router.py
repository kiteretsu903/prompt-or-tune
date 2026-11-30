"""Offline dual-gate routing; pre-execution features never inspect gold or outcomes."""

import re
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bird_eval.ledger import LedgerRecord, effective_score
from bird_eval.schema_card import SchemaCard

_QUESTION_WORDS = re.compile(r"[A-Za-z0-9_]+")
_SCHEMA_WORDS = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "the a an of in to for is are was were what which who how many list all with that "
    "have has had by on from and or at as be their its give find show state name names".split()
)
_ANALYTICAL_CUE = re.compile(
    r"\b(ratio|percentage|percent|proportion|rate|exceed|exceeds|above the average|"
    r"more than the average|less than the average|consecutive|tie|ties|difference|"
    r"subtract|divide|rank|nth|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|between|compared|versus|neither|both|except|without|never)\b"
)


@dataclass(frozen=True)
class PreRouteFeatures:
    example_id: str
    db_id: str
    question_words: int
    sentence_count: int
    evidence_empty: bool
    evidence_words: int
    num_tables: int
    num_columns: int
    has_spaced_identifiers: bool
    schema_lexical_overlap: float
    has_complex_analytical_cue: bool


def extract_pre_route_features(item: dict, card: SchemaCard) -> PreRouteFeatures:
    """Read only identities, question, evidence, and schema identifier names."""
    if item["db_id"] != card.db_id:
        raise ValueError("Database identity differs between item and schema card")
    question = item["question"]
    words = _QUESTION_WORDS.findall(question)
    content = [word.lower() for word in words if len(word) > 2 and word.lower() not in _STOPWORDS]
    evidence = (item.get("evidence") or "").strip()
    names = [
        name for table in card.tables for name in [table.name, *(c.name for c in table.columns)]
    ]
    schema_words = {word for name in names for word in _SCHEMA_WORDS.findall(name.lower())}
    segments = sum(bool(segment.strip()) for segment in re.split(r"[.?!]+", question))
    return PreRouteFeatures(
        example_id=item["example_id"],
        db_id=item["db_id"],
        question_words=len(words),
        sentence_count=max(segments, int(bool(question.strip()))),
        evidence_empty=not evidence,
        evidence_words=len(evidence.split()),
        num_tables=len(card.tables),
        num_columns=sum(len(table.columns) for table in card.tables),
        has_spaced_identifiers=any(re.search(r"\s", name) is not None for name in names),
        schema_lexical_overlap=(
            sum(word in schema_words for word in content) / len(content) if content else 0.0
        ),
        has_complex_analytical_cue=_ANALYTICAL_CUE.search(question.lower()) is not None,
    )


def heuristic_complexity_score(
    features: PreRouteFeatures, *, include_spaced_guard: bool = False
) -> int:
    return (
        2 * int(features.question_words >= 25 or features.sentence_count >= 2)
        + int(features.evidence_empty)
        + int(features.has_complex_analytical_cue)
        + int(features.schema_lexical_overlap < 0.15)
        + int(features.num_columns >= 100)
        + int(include_spaced_guard and features.has_spaced_identifiers)
    )


def _index_by_id(rows):
    indexed = {row.example_id: row for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError("Expected non-empty rows with unique example_ids")
    return indexed


def _align_records(fast_records, fallback_records):
    fast = _index_by_id(fast_records)
    fallback = _index_by_id(fallback_records)
    if fast.keys() != fallback.keys():
        raise ValueError("Expected strict non-empty 1:1 example_id alignment")
    if any(fast[key].db_id != fallback[key].db_id for key in fast):
        raise ValueError("Database identity differs for aligned examples")
    return [(fast[key], fallback[key]) for key in sorted(fast)]


def predict_heuristic_pre_route(
    features_list: list[PreRouteFeatures], *, threshold: int = 2, include_spaced_guard: bool = False
) -> dict[str, bool]:
    _index_by_id(features_list)
    return {
        f.example_id: heuristic_complexity_score(f, include_spaced_guard=include_spaced_guard)
        >= threshold
        for f in features_list
    }


def _feature_matrix(features_list: list[PreRouteFeatures]) -> list[list[float]]:
    return [
        [
            f.question_words,
            f.sentence_count,
            int(f.evidence_empty),
            f.evidence_words,
            f.num_tables,
            f.num_columns,
            int(f.has_spaced_identifiers),
            f.schema_lexical_overlap,
            int(f.has_complex_analytical_cue),
        ]
        for f in features_list
    ]


@dataclass
class SupervisedPreRouter:
    pipeline: Pipeline

    def predict_proba(self, features_list: list[PreRouteFeatures]) -> dict[str, float]:
        _index_by_id(features_list)
        probabilities = self.pipeline.predict_proba(_feature_matrix(features_list))[:, 1]
        return {f.example_id: float(p) for f, p in zip(features_list, probabilities, strict=True)}

    def predict_pre_route(
        self, features_list: list[PreRouteFeatures], *, threshold: float = 0.5
    ) -> dict[str, bool]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        return {
            key: probability >= threshold
            for key, probability in self.predict_proba(features_list).items()
        }


def fit_supervised_pre_router(
    train_features: list[PreRouteFeatures],
    train_fast: list[LedgerRecord],
    train_fallback: list[LedgerRecord],
    *,
    target_mode: str = "frontier_only_win",
    escalate_on_empty: bool = False,
    seed: int = 42,
) -> SupervisedPreRouter:
    """Fit on caller-supplied training outcomes; inference consumes features only."""
    if target_mode not in {"frontier_only_win", "silent_frontier_win"}:
        raise ValueError("Unknown target_mode")
    features = _index_by_id(train_features)
    pairs = _align_records(train_fast, train_fallback)
    if features.keys() != {fast.example_id for fast, _ in pairs}:
        raise ValueError("Expected strict non-empty 1:1 example_id alignment")
    if any(features[fast.example_id].db_id != fast.db_id for fast, _ in pairs):
        raise ValueError("Database identity differs for aligned training features")
    labels = [
        int(
            effective_score(fast) == 0
            and effective_score(fallback) == 1
            and (
                target_mode == "frontier_only_win"
                or (not _post_escalates(fast, escalate_on_empty) and fast.exec_status == "ok")
            )
        )
        for fast, fallback in pairs
    ]
    if set(labels) != {0, 1}:
        raise ValueError("Training labels must contain both classes 0 and 1")
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", random_state=seed, max_iter=500),
            ),
        ]
    )
    pipeline.fit(_feature_matrix([features[fast.example_id] for fast, _ in pairs]), labels)
    return SupervisedPreRouter(pipeline)


@dataclass(frozen=True)
class DualGateSummary:
    n: int
    final_ex: float
    pre_route_rate: float
    post_escalation_rate: float
    total_frontier_rate: float
    pre_route_count: int
    post_escalation_count: int
    pre_route_rescued: int
    pre_route_silent_rescued: int
    post_rescued: int
    residual_silent_semantic_errors: int
    total_cost_usd: float | None
    cost_per_1k_usd: float | None
    pre_route_precision_on_frontier_wins: float | None
    pre_route_recall_on_silent_wins: float | None


def _post_escalates(fast: LedgerRecord, escalate_on_empty: bool) -> bool:
    return (
        not fast.contract_valid
        or not fast.readonly_safe
        or fast.exec_status != "ok"
        or (escalate_on_empty and fast.pred_empty is True)
    )


def simulate_dual_gate_cascade(
    fast_records: list[LedgerRecord],
    fallback_records: list[LedgerRecord],
    pre_route_flags: dict[str, bool],
    *,
    escalate_on_empty: bool = False,
) -> DualGateSummary:
    """Score paired offline outcomes, charging only the models each path runs."""
    pairs = _align_records(fast_records, fallback_records)
    if pre_route_flags.keys() != {fast.example_id for fast, _ in pairs}:
        raise ValueError("Pre-route flags must match the aligned example_ids exactly")
    pre_count = post_count = pre_rescued = pre_silent_rescued = post_rescued = 0
    silent_wins = residual_silent = correct = 0
    costs = []
    for fast, fallback in pairs:
        post_escalate = _post_escalates(fast, escalate_on_empty)
        frontier_win = effective_score(fast) == 0 and effective_score(fallback) == 1
        silent_win = not post_escalate and fast.exec_status == "ok" and frontier_win
        silent_wins += int(silent_win)
        if pre_route_flags[fast.example_id]:
            pre_count += 1
            chosen = fallback
            required = [fallback]
            pre_rescued += int(frontier_win)
            pre_silent_rescued += int(silent_win)
        elif post_escalate:
            post_count += 1
            chosen = fallback
            required = [fast, fallback]
            post_rescued += int(frontier_win)
        else:
            chosen = fast
            required = [fast]
            residual_silent += int(fast.exec_status == "ok" and effective_score(fast) == 0)
        correct += effective_score(chosen)
        costs.extend(record.estimated_cost_usd for record in required)
    n = len(pairs)
    total_cost = None if any(cost is None for cost in costs) else sum(costs)
    return DualGateSummary(
        n=n,
        final_ex=correct / n,
        pre_route_rate=pre_count / n,
        post_escalation_rate=post_count / n,
        total_frontier_rate=(pre_count + post_count) / n,
        pre_route_count=pre_count,
        post_escalation_count=post_count,
        pre_route_rescued=pre_rescued,
        pre_route_silent_rescued=pre_silent_rescued,
        post_rescued=post_rescued,
        residual_silent_semantic_errors=residual_silent,
        total_cost_usd=total_cost,
        cost_per_1k_usd=None if total_cost is None else total_cost * 1000.0 / n,
        pre_route_precision_on_frontier_wins=pre_rescued / pre_count if pre_count else None,
        pre_route_recall_on_silent_wins=(pre_silent_rescued / silent_wins if silent_wins else None),
    )


def simulate_matched_random_dual_gate(
    fast_records: list[LedgerRecord],
    fallback_records: list[LedgerRecord],
    pre_route_rate: float,
    *,
    escalate_on_empty: bool = False,
    n_trials: int = 200,
    seed: int = 42,
) -> dict:
    if not 0.0 <= pre_route_rate <= 1.0:
        raise ValueError("pre_route_rate must be between 0.0 and 1.0")
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    pairs = _align_records(fast_records, fallback_records)
    ids = [fast.example_id for fast, _ in pairs]
    k = int(round(pre_route_rate * len(ids)))
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n_trials):
        selected = set(rng.choice(ids, size=k, replace=False))
        trials.append(
            simulate_dual_gate_cascade(
                fast_records,
                fallback_records,
                {key: key in selected for key in ids},
                escalate_on_empty=escalate_on_empty,
            )
        )
    known_costs = all(trial.total_cost_usd is not None for trial in trials)
    return {
        "pre_route_rate": pre_route_rate,
        "k_per_trial": k,
        "n_trials": n_trials,
        "mean_final_ex": float(np.mean([trial.final_ex for trial in trials])),
        "std_final_ex": float(np.std([trial.final_ex for trial in trials])),
        "mean_total_frontier_rate": float(np.mean([trial.total_frontier_rate for trial in trials])),
        "mean_total_cost_usd": (
            float(np.mean([trial.total_cost_usd for trial in trials])) if known_costs else None
        ),
        "mean_cost_per_1k_usd": (
            float(np.mean([trial.cost_per_1k_usd for trial in trials])) if known_costs else None
        ),
    }

"""Paired uncertainty and deterministic execution-gated cascade analysis."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

from bird_eval.ledger import LedgerRecord, effective_score, summarize_ledger


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class McNemarResult:
    a_right_b_wrong: int
    a_wrong_b_right: int
    p_value: float
    delta_ex: float


@dataclass(frozen=True)
class CascadeSummary:
    n: int
    final_ex: float
    escalation_rate: float
    recovered_error_count: int
    residual_silent_semantic_errors: int
    total_api_latency_ms: float | None
    total_cost_usd: float | None
    p50_api_latency_ms: float | None
    p95_api_latency_ms: float | None
    total_e2e_latency_ms: float | None
    p50_e2e_latency_ms: float | None
    p95_e2e_latency_ms: float | None
    p50_sandbox_e2e_latency_ms: float | None
    p95_sandbox_e2e_latency_ms: float | None


def _ci(records, n_boot, seed, cluster):
    if not records or n_boot < 1:
        raise ValueError("Need records and a positive bootstrap count")
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[record.db_id if cluster else i].append(effective_score(record))
    arrays = list(groups.values())
    sums = np.array([sum(a) for a in arrays])
    sizes = np.array([len(a) for a in arrays])
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        indices = rng.integers(len(arrays), size=len(arrays))
        samples.append(float(sums[indices].sum() / sizes[indices].sum()))
    low, high = np.percentile(samples, [2.5, 97.5])
    return BootstrapCI(sum(map(effective_score, records)) / len(records), float(low), float(high))


def db_cluster_bootstrap_ci(records, n_boot=2000, seed=42) -> BootstrapCI:
    return _ci(records, n_boot, seed, True)


def item_bootstrap_ci(records, n_boot=2000, seed=42) -> BootstrapCI:
    return _ci(records, n_boot, seed, False)


def _align(a, b):
    left = {r.example_id: r for r in a}
    right = {r.example_id: r for r in b}
    if len(left) != len(a) or len(right) != len(b) or left.keys() != right.keys() or not left:
        raise ValueError("Expected strict non-empty 1:1 example_id alignment")
    if any(left[k].db_id != right[k].db_id for k in left):
        raise ValueError("Database identity differs for aligned examples")
    return [(left[k], right[k]) for k in sorted(left)]


def paired_mcnemar_test(records_a, records_b) -> McNemarResult:
    pairs = _align(records_a, records_b)
    ab = sum(effective_score(a) == 1 and effective_score(b) == 0 for a, b in pairs)
    ba = sum(effective_score(a) == 0 and effective_score(b) == 1 for a, b in pairs)
    p = float(binomtest(ab, ab + ba, 0.5).pvalue) if ab + ba else 1.0
    return McNemarResult(ab, ba, p, (ba - ab) / len(pairs))


def stratified_breakdown(records) -> dict:
    result = {}
    for field in ["difficulty", "db_id"]:
        groups = defaultdict(list)
        for record in records:
            groups[getattr(record, field)].append(record)
        result[f"by_{field}"] = {
            key: summarize_ledger(rows) for key, rows in sorted(groups.items())
        }
    return result


def simulate_execution_cascade(
    fast_records, fallback_records, escalate_on_empty=False
) -> CascadeSummary:
    pairs = _align(fast_records, fallback_records)
    escalations = recovered = silent = correct = 0
    latencies = []
    e2e_latencies = []
    sandbox_e2e_latencies = []
    costs = []
    for fast, fallback in pairs:
        escalate = (
            not fast.contract_valid
            or not fast.readonly_safe
            or fast.exec_status != "ok"
            or (escalate_on_empty and fast.pred_empty is True)
        )
        chosen: LedgerRecord = fallback if escalate else fast
        escalations += int(escalate)
        correct += effective_score(chosen)
        recovered += int(escalate and not effective_score(fast) and effective_score(fallback))
        silent += int(not escalate and fast.exec_status == "ok" and not effective_score(fast))
        required = [fast, fallback] if escalate else [fast]
        costs.extend(r.estimated_cost_usd for r in required)
        api = (
            None
            if any(r.api_latency_ms is None for r in required)
            else sum(r.api_latency_ms for r in required)
        )
        latencies.append(api)
        e2e_latencies.append(None if api is None else api + sum(r.sql_exec_ms for r in required))
        sandbox_e2e_latencies.append(
            None if api is None else api + sum(r.gate_wall_ms for r in required)
        )

    def latency_summary(values):
        if any(v is None for v in values):
            return None, None, None
        return sum(values), float(np.percentile(values, 50)), float(np.percentile(values, 95))

    api_total, api_p50, api_p95 = latency_summary(latencies)
    e2e_total, e2e_p50, e2e_p95 = latency_summary(e2e_latencies)
    _, sandbox_e2e_p50, sandbox_e2e_p95 = latency_summary(sandbox_e2e_latencies)
    n = len(pairs)
    return CascadeSummary(
        n,
        correct / n,
        escalations / n,
        recovered,
        silent,
        api_total,
        None if any(c is None for c in costs) else sum(costs),
        api_p50,
        api_p95,
        e2e_total,
        e2e_p50,
        e2e_p95,
        sandbox_e2e_p50,
        sandbox_e2e_p95,
    )

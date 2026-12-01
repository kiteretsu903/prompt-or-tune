![Soft lavender and rose abstract header](docs/assets/header.png)

# Prompt or Tune: Enterprise Text-to-SQL Deployment Study

I built this study to answer a practical single-call deployment question: when should a team ship a non-LLM baseline, better schema context, prompt optimization, small-model LoRA fine-tuning, a frontier reasoning API, or a cascade?

First, check whether the task needs an LLM at all. In my earlier **BANKING77** classification work (77 fixed intents, 770-query selection panel trained on the same labeled set), a small `MiniLM` encoder reached `92.6%` accuracy in `~3 ms` on CPU, ahead of `Qwen3-4B` LoRA at `87.9%`. Closed-label intent routing belongs on a small encoder. Moving to unseen-schema Text-to-SQL (**BIRD-SQL**), non-LLM TF-IDF retrieval drops to `0.00%` execution accuracy (EX), where an LLM is required.

To keep each engineering lever separate, the benchmark compares `Qwen/Qwen3-4B-Instruct-2507` (`bf16` on Modal `H100` and `L4`) against `gpt-6.1-sol` (`reasoning.effort = medium`) using deterministic Execution Accuracy (EX) inside an isolated read-only SQLite sandbox. Every run uses a 30s SQLite timeout, no LLM-as-a-Judge, no frontier distillation, and no silent drops:
- `sealed_test` (`n = 1,534`, 11 unseen BIRD `dev_20240627` DBs): single-shot frozen confirmation (`configs/sealed_test_freeze.json`).
- `sealed_minidev` (`n = 500`, 92% `challenging`, conversational queries, 27% empty `evidence`): hard-mode regime stress test.
- `local_dev` (`n = 486`, 6 unseen DBs) and `counterfactual_dev` (`n = 36`): prompt and checkpoint selection, error analysis, non-memorization testing, and a 3-generation frontier check.

## Design and methods

```mermaid
flowchart LR
    Q["Question + Evidence + Schema Card (DDL + 3 Samples)"] --> G1{"Optional Pre-Route Gate (Arm 5b only, <1 ms)"}
    G1 -. "Complex / Sparse" .-> F["Frontier API (gpt-6.1-sol med)"]
    G1 -- "Standard BI (all queries in Arm 5)" --> S["Fast Tier: Qwen3-4B (Prompt or LoRA)"]
    S --> G2{"Read-Only SQLite Gate (Arm 5, ~2 ms)"}
    G2 -- "Error / Timeout / Empty (9.6%-12.5%)" --> F
    G2 -- "Valid Non-Empty Result" --> O["Verified SQL Output"]
    F --> O
```

- `Arm 0` to `Arm 1` (context scaffolding) replaces raw SQLite DDL with a canonical Schema Card containing exact `CREATE TABLE` DDL, primary and foreign keys, and up to 3 deterministic non-null sample values per column, keeping input format identical across train, dev, and test.
- `Arm 1` to `Arm 2 v3` (prompt optimization) adds explicit SQLite rules, 4 descriptive-alias few-shot examples (removing the `T1/T2` alias poisoning observed on `local_dev`), and a brief `analysis` field.
- `Arm 3a` and `Arm 3b` (LoRA SFT) train `Qwen3-4B` (`bf16`, `r = 32`, `alpha = 64`) on `5,572` DB-disjoint rows on Modal `H100` (`$5.82` for `Arm 3a`, `$2.91` for `Arm 3b`). `Arm 3a` shares the exact per-item `prompt_hash` of `Arm 2 v3` across all `1,534/1,534` `sealed_test` items to isolate pure weight gain; `Arm 3b` drops few-shots and `analysis` to cut serving tokens by `24%` input and `42%` output.
- `Arm 4 v3` (stronger model) uses a concise prompt tuned for `gpt-6.1-sol` (`medium`). A `local_dev` parity check confirmed that giving the frontier model the 4-shot small-model prompt performed worse on EX (`-1.03pp`) and latency (`+24%` p50).
- `Arm 5` (post-execution cascade) sends every query to the 4B model first, runs the SQL in the read-only SQLite sandbox, and escalates to Frontier only on invalid JSON, SQL error, timeout, or an empty result (`exec_fail_or_empty`).
- `Arm 5b` (retrospective dual-gate router) adds a `<1 ms` zero-leakage complexity score over `(question, evidence, SchemaCard)` before 4B generation to route hard analytical queries directly to Frontier when silent semantic errors slip past post-execution checks.

## Results vs. stronger model

### Frozen confirmation (`sealed_test`, `n = 1,534`, 11 unseen DBs)

| Method | Accuracy (EX) | % Frontier | DB safety (Exec / 30s TO) | Warm latency (p50 / p95) | Unit cost / 1k | Notes |
|---|---:|---:|---|---|---:|---|
| Baseline 0 (TF-IDF, CPU) | `0.00%` | `0.0%` | `0.0%` (`0` TO) | `1.7 / 2.6 ms` | `$0.00` | Retrieval fails on unseen schemas |
| Arm 0 (`Qwen3-4B`, raw DDL) | `49.67%` | `74.7%` | `90.9%` | n/a | `$0.08` *(batch)* | Minimal base-model floor |
| Arm 1 (+Schema Card) | `53.91%` | `81.1%` | `91.9%` (`5` TO) | `1,830 / 3,165 ms` *(L4)* | `$0.10` *(batch)* | `+4.24pp` from context (`p = 8.16e-6`) |
| Arm 2 `v3` (+prompt opt) | `56.91%` | `85.6%` | `92.6%` (`0` TO) | `424 / 692 ms` *(H100)* | `$0.11` *(batch)* | `+7.24pp` cumulative with base weights |
| Arm 3b (compact LoRA, `s42`/`s123`) | `58.60%` / `57.50%` | `88.1%` | `93.7%` (`0` TO) | **`387 / 647 ms`** *(H100)* | `$0.12` *(batch)* | `+4.69pp` over `Arm 1` (`-24%/-42%` tok) |
| Arm 3a (matched LoRA, `s42`) | `60.89%` | `91.6%` | `95.2%` (**`0` TO**) | `500 / 764 ms` *(H100)* | `$0.12` *(batch)* | `+3.98pp` causal lift (`p = 0.00036`); `0.58x` gold SQL time (`EX = 1`) |
| Arm 5 (zero-SFT: `Arm 2 -> 6.1`) | `63.75%` | `95.9%` | `99.5%` (`7` TO) | `~0.42s / ~5.7s` | **`$1.00`** *(6.5x off)* | Post-exec only (`12.5%` esc); no training or labeling |
| Arm 5 (SFT: `Arm 3a -> 6.1`) | **`66.36%`** | **`99.8%`** | **`99.8%` (`3` TO)** | `~0.50s / ~5.8s` | **`$0.81`** *(8.1x off)* | Post-exec only (`9.6%` esc); within `0.13pp` of Frontier, `-94%` TO |
| Arm 4 `v3` (`gpt-6.1-sol med`) | **`66.49%`** | `100.0%` | `96.7%` (**`51` TO**) | `2,722 / 5,270 ms` | `$6.56` | Highest single model; `3.3%` DB timeouts and `0%` cache hit |
| *Arm 5b (`score >= 3`, retrospective)* | *`66.75%`* | *`100.4%`* | *`99.5%` (`7` TO)* | *`~0.50s / ~5.8s`* | *`$1.57`* *(4.2x off)* | *Dual-gate (`19.7%` Frontier); `Arm 5` (`$0.81`) wins on pure BI* |

All adjacent pre-registered steps on `sealed_test` are statistically significant (exact paired McNemar `p <= 0.0088`). On `counterfactual_dev` (`n = 36`), `Arm 3a` matches `gpt-5.4 low` (`61.1%`) with `0/36` old-SQL parroting. Batch costs reflect offline Modal `H100` throughput; online single-concurrency mean serverless active compute is `$0.45` to `$0.60` per 1k requests.

> **Why single-call accuracy levels off near `66%` to `70%`:** Independent audits found `15%` to `49%` annotation noise on BIRD dev (Wretblad et al., ACL 2024, reaching `49%` on `financial` and `40%` on `thrombosis_prediction`). On `local_dev`, three evaluated OpenAI frontier configurations (`gpt-5.4 low`, `gpt-5.6-sol med`, and `gpt-6.1-sol med`) scored between `69.55%` and `70.37%` (`p = 1.00` between `5.4` and `6.1-sol`, 3-run union `74.9%`). In a 21-item sample of shared triple-misses, `20/21` (`95%`) came from typos, trailing whitespace (`'Sundial '`), or evidence contradictions. On the cleaned `sealed_minidev` gold SQL, `gpt-6.1-sol` rises to `81.60%`.

![Sealed test execution accuracy vs unit cost Pareto frontier](docs/assets/pareto_accuracy_cost.png)

![Modal L4 vs H100 vs OpenAI warm online latency and serverless compute cost](docs/assets/latency_l4_vs_h100.png)

### Hard-mode and mixed workloads (`Arm 3a -> gpt-6.1-sol med`)

On complex conversational queries (`sealed_minidev`, 92% challenging, 27% empty `evidence`), 4B models still produce executable SQL `79%` to `85%` of the time while returning wrong answers (`328` to `359` silent semantic errors). Post-execution checks alone miss those failures, so `Arm 5` drops sharply while `Arm 5b` recovers them:

| Routing policy | Hard `sealed_minidev` (`n=500`) | Mixed `75/25` (`n=2,034`) | Total Frontier calls (Mixed) | Mixed cost / 1k | Notes |
|---|---:|---:|---:|---:|---|
| Arm 3a (4B LoRA only) | `5.20%` | `47.20%` | `0.0%` | `$0.17` *(batch)* | Fails on multi-CTE sparse-evidence queries |
| Arm 5 (post-exec only) | `24.00%` | `55.95%` | `13.0%` | `$1.20` | Misses `359` silent semantic errors on hard queries |
| Arm 5b *(dual-gate `>= 2`, retrospective)* | **`80.60%`** | **`70.55%`** | **`50.6%`** | **`$4.04`** *(42% off)* | Ahead of pure Frontier (`+8.13pp` vs. matched-rate random at `52.9%` calls) |
| Arm 4 `v3` (pure `gpt-6.1-sol med`) | **`81.60%`** | `70.21%` | `100.0%` | `$6.91` | Full Frontier spend (`51` BI + `29` hard SQLite timeouts) |

![Mixed 75/25 dual-gate routing accuracy and monthly TCO break-even curves](docs/assets/routing_and_tco.png)

## What changed my interpretation

Raw BIRD training gold uses `438` MySQL backticks and only `21` SQLite double quotes (`0.3%`). Fine-tuning wiped out `Qwen3-4B`'s native SQLite double-quoting (`188 -> 0`), dropping accuracy on spaced-identifier `local_dev` databases (`n = 190`) by `20.00pp` (`68.95%` down to `48.95%`) even as clean-identifier databases (`n = 296`) climbed to `61.82%` (`97.3%` executable). Training SQL has to be normalized to the target DDL quoting and alias dialect before running SFT.

GPU memory bandwidth flipped both latency and serverless unit cost. Autoregressive decoding of `bf16` 4B weights (`~8 GB`) saturates bandwidth first. On Modal `L4` (`$0.80/hr`, `300 GB/s` GDDR6), `Arm 3a` ran at `3.08s` p50 (slower than OpenAI `gpt-6.1-sol` at `2.72s`) and `$0.744/1k` in mean active compute. On Modal `H100` (`$3.95/hr`, `3.35 TB/s` HBM3, 11x the bandwidth at 4.9x the hourly rate), `Arm 3a` dropped to `500 ms` p50 (`24` to `30 ms` TTFT) and `$0.600/1k` (`19.4%` cheaper per serverless request, and up to `39.6%` cheaper on `Arm 2 v3`). These runs kept `bf16` fixed to avoid confounding quantization with training gains; at low traffic, use serverless billing or FP8/AWQ INT4 quantization on smaller GPUs and avoid paying for an idle 24/7 `H100`.

Transparent rules beat an out-of-distribution classifier on Day 1, with clear limits. A logistic router fit on short `local_dev` queries under-triggered under regime shift (`62.14%` Mixed EX), while `Arm 5b` pre-routed `97.0%` of `sealed_minidev`. Most of that `+8.13pp` mixed lift comes from separating coarse query styles (`+0.88pp` within `sealed_test` alone). In production, cap surface pre-routing with a hard budget limit on Day 1, then move to language-agnostic `K = 2` fast-tier execution-disagreement gating (escalate when two sampled queries return different SQLite result sets) and shadow-calibrated routing.

SME curation costs drive SFT payback far more than GPU compute (`$5.82`). Under an expected-value symmetrical TCO model (mean serverless H100 compute, actual escalated Frontier subset spend of `$0.897/1k` for `Arm 2 v3` and `$0.684/1k` for `Arm 3a`, and symmetrical dedicated `1x H100` hosting at `$2,883.50/mo` for both cascades), amortizing `5,572` labeled rows over a 6-month schema-drift cycle puts SFT break-even against pure Frontier at `184 req/mo` with free organic logs (`$0/ex`, hitting `$9,720/mo` at `10M/mo` vs. `$11,849/mo` for dedicated zero-SFT), versus `880k` to `2.64M req/mo` with paid SME labeling (`$5` to `$15/ex`). Whenever labels cost `$5/ex` or more, zero-SFT `Arm 5` has lower monthly TCO from `10k` through `10M req/mo` (`+$2,514/mo` cheaper at `10M/mo` under `$5/ex`). On the API side, list token prices can also mislead: on `local_dev`, `gpt-6.1-sol` had a `20%` to `33%` lower list price than `gpt-5.4` but cost `18%` more in realized spend (`$6.59` vs. `$5.57/1k`) because automatic prompt-cache hits fell from `67%` to `1%`.

## Recommendations

- Start with **zero-SFT `Arm 5`** (`Arm 2 v3 -> Frontier`) on Day 1 or whenever SME labeling is paid. It reaches `95.9%` of frontier EX at `6.5x` lower batch unit cost (`$1.00/1k`) and beats paid-label SFT on monthly TCO through `10M req/mo`.
- Add **LoRA SFT (`Arm 3a` or `Arm 3b`)** when you already have verified SQL query logs (`$0/ex`), need VPC privacy, or require `<800 ms` p95 latency. Inside `Arm 5`, `Arm 3a` reaches `99.8%` of frontier EX at `8.1x` lower batch cost (`$0.81/1k`, `94%` fewer DB timeouts, payback at `184 req/mo`). Standalone on `H100` (or quantized on smaller GPUs), it runs at `387` to `500 ms` p50 with `0` DB timeouts and no external API calls.
- Add **dual-gate routing (`Arm 5b`)** if traffic mixes standard BI with hard analytical queries. Pair a budget-capped heuristic on Day 1 with a transition to `K = 2` execution-disagreement gating so silent semantic errors do not slip past the fast tier.
- Leave single-call Text-to-SQL when a workflow requires `>85%` accuracy. Clean dirty values, expose governed dbt or SQL semantic views, and add a multi-turn execution-feedback agent so the model can probe values and recover from schema ambiguity.

## Check the results locally

This repository ships the evaluation harness, Modal training and serving jobs, frozen split and test manifests (`configs/`), compact SHA-256 snapshots of all 44 ledgers (`results/`), the chart script (`scripts/render_charts.py`), and the offline test suite (`tests/`). Raw SQLite databases (`data/`) and the 52 MB per-item JSONL ledgers (`runs/`) stay out of Git, while every digest and summary metric remains verifiable offline with no API keys.

```bash
uv sync --locked
uv run pytest -q
uv run python -m bird_eval.verify_release
```

To regenerate the three charts from the archived snapshots:

```bash
uv run --no-sync --with matplotlib python scripts/render_charts.py --root . --out-dir docs/assets
```

[Engineering decisions](docs/decisions.md) · [Experiment plan](docs/experiment-plan.md) · [Data audit](docs/data-audit.md) · [Dev bake-off](docs/dev-bakeoff.md) · [SFT and ceiling](docs/sft-and-ceiling.md) · [Sealed test and routing](docs/sealed-results.md) · [TCO model and 8 SQL error cases](docs/tco-and-errors.md) · [Third-party licenses](THIRD_PARTY.md)

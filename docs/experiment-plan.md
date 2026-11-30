# BIRD-SQL Commercial Deployment Study: Experiment Plan & Evaluation Protocol

**Status**: Locked for Execution (Task: BIRD-SQL; Compute: Local M4 + Modal H100/L4 + OpenAI `gpt-5.4` `low`)  
**Target Scope**: Weekend sprint (~48 hours), single-call bounded enterprise inference unit  
**Audience**: Forward Deployed Engineer (FDE) technical & commercial decision-making

---

## 1. Executive Framing & Portfolio Continuity

### Core Commercial Question
For a bounded, single-call enterprise Text-to-SQL workload (an internal BI / analytics assistant translating natural-language business questions over **unseen relational schemas** with runtime business definitions into executable SQL), which deployment architecture delivers the best business trade-off across **Execution Accuracy (EX)**, **online p50/p95 latency**, **cost per 1,000 valid requests**, and **monthly Total Cost of Ownership (TCO)**?

Specifically, we evaluate five escalating engineering interventions on identical held-out queries:
1. **Context / Schema Engineering** (raw DDL vs. canonical Schema Card with column descriptions and deterministic sample values)
2. **Prompt Optimization** on a small model (`Qwen3-4B-Instruct-2507`)
3. **Small-Model SFT (LoRA)** — measured both as a **matched-prompt causal ablation** and as a **compact-prompt production Pareto arm**
4. **Frontier General Model** (`gpt-5.4` with `reasoning.effort = "low"`, fairly tuned and not distorted by small-model workarounds)
5. **Execution-Gated Cascade Routing** (deterministic SQLite failure escalation from 4B fast path to Frontier)

### Continuity with Case 0 (`BANKING77`)
* **Case 0 (`prompt-or-tune` v1 / `BANKING77`, frozen)** established **when NOT to use an LLM**: on closed 77-class intent classification, a local MiniLM encoder (`92.60%`, ~3 ms on M4 CPU) outperformed Qwen3-4B LoRA (`87.92%`, ~123 ms on B200) and hit a ~5% label-noise ceiling.
* **Case 1 (`BIRD-SQL`, this repository)** moves to a workload where non-LLM encoders structurally fail (open compositional relational query synthesis over unseen schemas), isolating the genuine LLM deployment decision: *context engineering vs. prompt engineering vs. small-model SFT vs. frontier API vs. deterministic routing*.

### Strict Scope Guardrails
* **Single model call only**: No multi-turn agent loops, iterative SQL self-debugging, or interactive database exploration during benchmark inference (covered in a separate Agent + RFT project).
* **Five final deliverables only**:
  1. Top-of-README 1-page **Commercial Deployment Decision Memo** (opening with a 3-sentence Case 0 recap)
  2. Controlled **4+1 Comparison Matrix** & Latency/Cost/Quality Pareto view
  3. **Auditable JSONL Evaluation Ledger** (raw outputs, errors, retries, latencies, token counts, hashes)
  4. **Concrete Error Analysis** (5–8 illustrative failures grouped into actionable engineering categories)
  5. **Honest Limitations, TCO Break-Even Curve & Rollout Plan**

---

## 2. Compute & Execution Stack (Fast, Transparent, Zero Black-Box)

To eliminate the black-box training regression seen in Case 0 (`Clean A`) while completing all runs inside a weekend sprint:

* **Local M4 Mac (CPU)**: Dataset download/hygiene, Schema Card extraction, read-only SQLite sandbox evaluation, statistical bootstrap/McNemar analysis, and OpenAI API orchestration.
* **Modal Serverless GPUs (`modal.Volume` weight & adapter caching)**:
  * **SFT Training**: Native `bf16` LoRA via transparent open-source stack (`transformers` + `peft` + `trl` / Unsloth) on **Modal `H100` (80 GB)**, billed per second. Arm 3a and Arm 3b (multi-seed) execute **in parallel across H100 containers** (~10–18 min wall clock total). Training and inference share the exact same `tokenizer.apply_chat_template` serialization and explicit prompt-token loss masking.
  * **Batch Accuracy Evaluation**: **vLLM** on **Modal `H100`** with automatic prefix caching enabled (`--enable-prefix-caching`, grouped by `db_id` to maximize Schema Card prefix hits) and dynamic LoRA loading (`--enable-lora`). Evaluates 1,534 `sealed_test` items in ~1 minute.
  * **Online Single-Request Latency Benchmark (Separated from Batch Throughput)**: Spin up a warm OpenAI-compatible vLLM server on **Modal `L4` (24 GB)** (and optionally `H100` for high-SLA reference) and issue 50–100 sequential / low-concurrency online requests per arm to measure true production **TTFT and E2E p50/p95 latency** without offline batching distortion.
* **Frontier Model API (Arm 4)**: OpenAI **`gpt-5.4`** with **`reasoning.effort = "low"`** via official OpenAI API (credentials migrated locally in gitignored `.env`).

---

## 3. Dataset, Anti-Leakage Splits & Counterfactual Stress Slice

### Source Dataset
* **BIRD-SQL** (NeurIPS 2023; annotations under `CC BY-SA 4.0`, underlying SQLite databases under upstream open licenses):
  * Official `train`: 69 databases, 9,428 questions (plus official cleaned release `birdsql/bird23-train-filtered`, ~6,601 questions — exact row/DB coverage verified in Phase 0).
  * Official `dev`: 11 unseen databases, 1,534 questions (`simple` / `moderate` / `challenging`), alongside the curated 500-question `birdsql/bird_mini_dev` subset across the same 11 databases.

### Strict Database-Level Splitting (Zero Schema Memorization)
Every split is strictly disjoint at the `db_id` level:

| Local Split | Source | Databases | Target Size | Allowed Usage |
|---|---|---:|---:|---|
| **`sft_train`** | Official `train` (`bird23-train-filtered` preferred after Phase-0 audit) | ~63–64 DBs | ~5,500–6,200 Qs | SFT training, few-shot example bank (max 3–5 examples) |
| **`local_dev`** | Held-out complete DBs from official `train` (stratified by domain & complexity) | 5–6 DBs | ~300–400 Qs | Schema scaffolding, prompt tuning, error taxonomy, checkpoint selection, router rule tuning, 6-point Pre-SFT Go/No-Go Gate |
| **`sealed_test`** | Official BIRD `dev` (all 11 unseen DBs) | 11 DBs | 1,534 Qs (nested 500-Q `Mini-Dev` slice reported alongside) | **Frozen until final protocol lock.** Single-shot evaluation only after all prompts, checkpoints, and router rules are locked on `local_dev`. |

**Phase-0 Split Integrity Gates**:
* Automated assertion: `db_id(sft_train) ∩ db_id(local_dev) ∩ db_id(sealed_test) = ∅`.
* Normalized question and SQL duplicate / near-duplicate overlap audit across splits.
* SHA-256 manifest committed for frozen split IDs and database files.

### Train / Eval Input Format Parity
To eliminate train/inference schema skew, one canonical offline extraction pipeline runs identically across all 80 databases (`sft_train` + `local_dev` + `sealed_test`):
1. Read each `.sqlite` database + `database_description/*.csv` to materialize a canonical **Schema Card JSON**:
   * Exact `CREATE TABLE` DDL (preserving column names with spaces/punctuation), primary keys, and foreign keys
   * Cleaned column descriptions (concise, deterministic truncation if verbose)
   * Up to **3 deterministic distinct non-null sample values** per column (fixed ordering, max 40 chars per value)
2. After Schema Card extraction, unused `sft_train` `.sqlite` binaries can be deleted locally to keep disk footprint lean (~2–4 GB for `local_dev` DBs + 11 `sealed_test` DBs).
3. Record Schema Card byte/token stats per database and verify identical rendering between SFT training records and inference prompts.

### Counterfactual Runtime-Evidence Stress Slice (30–50 Items)
To probe both 2023 BIRD pretraining contamination and SFT static-rule memorization:
* Select **30–50 `local_dev` questions** with explicit formula, enum, or threshold rules in `evidence`.
* Deterministically perturb the business rule in `evidence` (e.g., modify threshold, flip ratio terms, swap status code) and update the gold SQL accordingly (verified to execute non-empty and yield a **different result set** from the unperturbed gold SQL).
* Evaluate all final arms on both original and perturbed pairs to report **Counterfactual Following Accuracy**.

---

## 4. Single-Call Inference Contract

### Input Packet (Identical Data Budget per Arm)
Each request passes a single prompt containing:
1. System/task instructions (arm-specific)
2. Database schema representation (raw DDL for Arm 0; canonical Schema Card for Arms 1–5)
3. `question` (natural language user query)
4. `evidence` (runtime business definition; explicit `None` if absent)

### Output Contract
* **Compact / Basic Arms (Arm 0, Arm 1, Arm 3b)**: Strict JSON object with a single required key:
  ```json
  {"sql": "SELECT ..."}
  ```
* **Reasoning-Enabled Prompt Arms (Arm 2, Arm 3a, Arm 4)**: Strict JSON object with concise pre-SQL grounding before the query:
  ```json
  {
    "analysis": "Brief mapping of tables, columns, joins, and evidence formula.",
    "sql": "SELECT ..."
  }
  ```
* **Strict Parsing Policy**: Parse strictly as JSON (allowing at most stripping a single outer markdown code fence logged as `fence_stripped = true`; **no heuristic regex extraction from broken prose**). Any contract violation counts as a Tier-0 failure (`score = 0`).
* *Phase-2 Pre-Check*: Run a 20-item `local_dev` formatting check on `Qwen3-4B-Instruct-2507` to verify JSON quote-escaping stability before locking Arm 2 prompts.

### Deterministic Read-Only Safety Guard
Every parsed SQL query must pass static validation before execution:
* Single statement only (reject multi-statement `;` chains)
* Must begin with `SELECT` or `WITH` (after stripping comments/whitespace)
* Hard deny list for mutating/admin keywords outside string literals (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`)
* Executed against SQLite opened in strict read-only URI mode (`file:<path>?mode=ro`, `PRAGMA query_only = ON`) inside an isolated worker subprocess with a hard **30-second timeout** (matching official BIRD timeout after Phase-0 blind audit showed 2/1,534 legitimate `sealed_test` gold queries exceed 5s).

---

## 5. Controlled 4+1 Experimental Matrix

Before LLM runs, include a **Day-1 Non-LLM Sanity Floor** (`Baseline 0`: TF-IDF nearest-neighbor SQL retrieval from `sft_train` on unseen `local_dev` DBs, expected ~0% EX) to document empirically why retrieval/template baselines cannot generalize to unseen schemas—forming a sharp contrast with Case 0 (`BANKING77`).

| Arm | Model | Schema & Prompt Configuration | Causal Question Answered |
|---|---|---|---|
| **Arm 0: Naive 4B Floor** | `Qwen3-4B-Instruct-2507` | Raw `CREATE TABLE` DDL only + minimal 5-line instruction | Starting quality before context engineering or prompt design. |
| **Arm 1: Context Scaffolding** | `Qwen3-4B-Instruct-2507` | Canonical Schema Card (DDL + PK/FK + column descriptions + 3 sample values) + same minimal instruction | Pure **data/context engineering ROI** prior to prompt complexity or fine-tuning. |
| **Arm 2: Prompt-Optimized 4B** | `Qwen3-4B-Instruct-2507` | Schema Card + systematic SQLite prompt (explicit dialect rules: `CAST(... AS REAL)` integer division, backtick escaping for spaced identifiers, strict `evidence` adherence, `NULL`/`DISTINCT` discipline + 3–5 contrastive train-only few-shots + `analysis` field). Iterations & effort logged. | Net gain of **prompt engineering** over clean context. |
| **Arm 3a: SFT 4B — Matched Prompt** *(Causal Ablation)* | `Qwen3-4B-Instruct-2507` LoRA (`bf16`, Modal H100, 1 seed) | Identical Schema Card + Optimized Prompt as Arm 2 (trained on matched prompt distribution) | Holding prompt fixed, what is the pure **weight-update lift** on unseen databases? |
| **Arm 3b: SFT 4B — Compact Prompt** *(Production Pareto)* | `Qwen3-4B-Instruct-2507` LoRA (`bf16`, Modal H100, **2 seeds**) | Schema Card + minimal compact prompt + direct `{"sql": ...}` target (strips verbose instructions, few-shots, and CoT decode tokens). | Measures SFT's **production prompt-compression win** (latency + prefill/decode cost reduction + multi-seed stability). |
| **Arm 4: Frontier General Model** | `gpt-5.4` (`reasoning.effort = "low"`) | Schema Card + bounded, logged light prompt tuning suited fairly to frontier capabilities | Benchmarks the direct "buy the strongest API" option fairly. |
| **Arm 5: Execution-Gated Cascade** *(Production Extension)* | Fast path (Arm 2 or Arm 3b) -> Fallback (Arm 4) | Deterministic router: run 4B first; escalate single call to Arm 4 **only when** Tier-0 contract, safety guard, or SQLite execution fails (syntax/column/runtime error or timeout; optional empty-result trigger tuned on `local_dev`). | Measures free deterministic error-recovery routing — while explicitly quantifying residual **silent semantic errors** execution cannot catch. |

---

## 6. Evaluation Architecture & Audit Ledger

No LLM-as-a-Judge is used for primary scoring. All headline metrics are **100% deterministic**:

### Tier 0: Protocol, Safety & Operational Accounting
* Metrics: `contract_valid_rate`, `readonly_safe_rate`, `sql_executable_rate`, `sql_timeout_rate`, `retry_rate`, `unrecovered_api_error_rate`, `truncation_rate`.
* **No Silent Failure Dropping**: Any API error, timeout, truncation (`finish_reason == length`), JSON parse error, safety rejection, or SQLite execution error after the fixed transient retry policy (max 2 retries on HTTP 429/5xx/network timeout only; zero SQL-repair retries in single-call arms) is scored **`0` in headline EX**.
* Latency & Cost: Report **online single-request p50 and p95 latency** (measured via dedicated warm low-concurrency probe for 4B vLLM and live API calls for `gpt-5.4`, including retries), batch run wall time, total run cost, and **cost per 1,000 valid completed requests** (numerator includes failed/retried spend).

### Tier 1: Primary Substantive Quality (Governs Model Selection)
* **Execution Accuracy (EX)**: Official BIRD execution equivalence comparing predicted query rows vs. gold query rows on read-only SQLite.
* **Stratified Slices**: Overall EX + breakdown by `difficulty` (`simple`, `moderate`, `challenging`), per-`db_id` table, and nested 500-question `Mini-Dev` slice on `sealed_test`.
* **False-Positive Audit**: Explicitly report the fraction of EX-correct predictions where both predicted and gold SQL return `[]`.
* **Query Efficiency (Secondary)**: Relative execution time ratio (and/or official R-VES) on EX-correct queries to catch pathological slow queries.
* **Statistical Uncertainty**: **Database-cluster bootstrap 95% confidence intervals** (resampling at `db_id` level, reported alongside question-level bootstrap) plus **paired exact McNemar tests** on identical items.

### Tier 2: Structured Human Error Taxonomy (Replaces LLM Judge)
* On `local_dev` (pre-SFT): manually classify **50 errors** of Arm 2 into:
  1. **Context / Schema Gap** (missing value hint or description -> fix via engineering)
  2. **SFT-Amenable Pattern Error** (SQLite integer division, backtick escaping, ignoring `evidence`, wrong simple aggregation/column, contract drift)
  3. **Model Capacity / Frontier Gap** (complex 3–4 table joins, nested correlated subqueries, nuanced multi-step logic)
  4. **Benchmark Annotation Ambiguity / Noise** (unspecified `DISTINCT`, extra/missing output column ambiguity)
* On `sealed_test` (post-freeze): present **5–8 concrete side-by-side failure cases** in the final report.

### Append-Only Evaluation Ledger Schema
Every evaluated request writes one JSONL record containing:
`run_id`, `arm`, `model_id`, `seed`, `prompt_hash`, `schema_hash`, `question_id`, `db_id`, `difficulty`, `attempt_count`, `finish_reason`, `raw_output`, `parsed_sql`, `contract_valid`, `readonly_safe`, `exec_status`, `ex_score`, `gold_empty`, `pred_empty`, `input_tokens`, `output_tokens`, `cached_tokens`, `api_latency_ms`, `sql_exec_ms`, `estimated_cost_usd`, `error`.

---

## 7. Pre-SFT 6-Point Go / No-Go Gate (All Verified on `local_dev`)

Do **not** launch full multi-seed SFT runs until all six gates pass on `local_dev`:

1. **Data Hygiene & Noise Ceiling**: Zero `db_id` overlap across splits; 50-item manual audit of `local_dev` quantifies real annotation noise/ambiguity (expected ~5–12% on BIRD).
2. **Schema Token Budget Audit**: Measure exact p50/p95/max Schema Card tokens across all databases (inspecting schema metadata only on `sealed_test`, never questions). Verify whether any outlier DB requires deterministic column pruning before Arm 1.
3. **Solvable Headroom Confirmed**: Run Baseline 0 and Arms 0, 1, 2, and 4 on `local_dev` (~300–400 items).
   * *No-SFT Stop*: If Arm 2 already sits within ~4–5pp of Arm 4 **and** prompt compression alone cannot pay back SFT costs, stop and recommend Prompt + Scaffolding (or Cascade).
   * *Fix-Harness Stop*: If Arm 4 (`gpt-5.4` `low`) scores unexpectedly low (<60–65% EX on `local_dev`), audit schema extraction and SQLite evaluation logic before blaming models.
   * *Go*: Arm 4 proves clear solvability and leads Arm 2 by a meaningful margin (target `>= 8–12pp` EX) — or Arm 2 incurs heavy prompt token/latency overhead that Compact SFT can materially compress.
4. **SFT-Amenable Error Share**: In the 50-error audit of Arm 2, at least ~50% of the gap to Arm 4 falls into SFT-amenable categories rather than benchmark noise or broken context.
5. **Transparent Trainer Lock & 100-Item Smoke Pilot**: Lock one explicit `bf16` LoRA configuration on Modal H100 (`rank`, `alpha`, `target_modules`, `lr`, cosine schedule, `epochs`, effective `batch_size`, explicit assistant-only loss masking, fixed seed, shared `apply_chat_template`). Run a **100-example, 1-epoch smoke pilot** (~2 min, <`$0.20`) verifying loss drop, LoRA adapter reload into vLLM, and zero chat-template drift.
6. **Pre-Training TCO Sanity Check**: Using measured `local_dev` token counts, online latency probes, and pricing, confirm there exists a realistic monthly request volume or p95 latency SLA where SFT beats both Prompt-Optimized 4B and Frontier on TCO.

---

## 8. Commercial TCO & Monthly Break-Even Model

The Decision Memo models **Monthly Total Cost of Ownership** across volume tiers (`10k`, `100k`, `1M`, `10M` valid requests/month):

* **Variable Inference Cost**: Measured average input/output tokens per arm × published API rates (OpenAI `gpt-5.4` low; Fireworks/Together serverless LoRA reference pricing) with prompt-caching sensitivity for repeated Schema Card prefixes.
* **Serving Topology Comparison**:
  * **Serverless LoRA API** (per-token billing, zero idle floor)
  * **Self-Hosted / Dedicated GPU** (Modal `L4` at `$0.80/hr` or `H100` at `$3.95/hr` based on measured vLLM single-stream latency & throughput, comparing scale-to-zero vs. always-on 24/7 floor)
* **Amortized Upfront & Drift Maintenance Cost** (6-month schema/policy refresh cycle):
  * Measured Modal GPU training compute cost (all seeds)
  * Three realistic **SME Data-Prep Scenarios**:
    * *Low (`$0/example`)*: Verified historical BI analyst SQL logs already exist in production
    * *Medium (`$5/example`)*: SME audits/cleans semi-automated query pairs
    * *High (`$15/example`)*: SME authors and verifies gold SQL from scratch
* **Decision Output**: Explicit monthly request volume break-even thresholds and p95 latency SLA cutoffs showing where each arm wins.

---

## 9. Weekend 48-Hour Execution Schedule & Verification Workflow

All harness, evaluation, and training code follows a three-step workflow:
* **Design and audit**: Protocol design, Phase-0 data audit, manual label and error audits, local verification, and final write-up.
* **Test-first implementation**: Scoped TDD implementation of `src/bird_eval/`, `modal_jobs/`, and `tests/`.
* **Independent code review**: Fresh-context review of the evaluation harness, SQLite sandbox evaluator, split generator, and training/inference template parity before paid evaluation or training runs.

| Phase | Target Window | Key Milestones |
|---|---|---|
| **Phase 0: Data Audit & Split Lock** | Fri Night | Configure `.env` (gitignored); download BIRD `dev` (11 DBs) + `train` + `bird23-train-filtered` + `bird_mini_dev`; inspect DB sizes & token budgets; lock DB-disjoint `sft_train` / `local_dev` / `sealed_test` manifests; 50-item `local_dev` noise audit. |
| **Phase 1: Core Eval Harness & Modal Jobs** | Fri Night – Sat AM | Test-first implementation (Schema Card extractor, read-only SQLite sandbox evaluator, strict JSON contract parser, OpenAI `gpt-5.4` `low` client, Modal vLLM batch + latency probe, JSONL ledger, cluster bootstrap) plus independent code review. |
| **Phase 2: Non-SFT Dev Bake-Off & Gate** | Sat Midday | Run Baseline 0 + Arms 0, 1, 2, and 4 on `local_dev` (~300–400 Qs); classify 50 Arm 2 errors; evaluate 6-point Go/No-Go Gate; construct 30–50 item Counterfactual Evidence slice. |
| **Phase 3: Smoke Pilot & Parallel H100 SFT** | Sat Evening | Run 100-item Modal H100 smoke pilot; verify loss & vLLM LoRA reload parity; launch Arm 3a (1 seed) + Arm 3b (2 seeds) **in parallel on Modal H100s** (~15 min wall clock); select final checkpoints and Arm 5 router rule on `local_dev`. |
| **Phase 4: Sealed Test Freeze Eval** | Sun AM | Lock all configs; run single-shot `sealed_test` (1,534 Qs + nested 500-Q Mini-Dev) and Counterfactual Evidence slice; run dedicated warm vLLM `L4`/`H100` online latency probes. |
| **Phase 5: TCO Model & 5 Deliverables** | Sun PM | Compute DB-cluster bootstrap CIs, McNemar tests, and TCO break-even tables; author 5–8 failure Error Analysis + top-of-README 1-page English Commercial Decision Memo; final reproducibility audit. |

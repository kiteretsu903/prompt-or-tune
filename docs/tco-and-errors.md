# Monthly TCO Break-Even Model & Concrete Error Analysis

**Date**: 2026-11-28  
**Sources**: All latency, escalation, token, and GPU training inputs come directly from auditable ledgers in `runs/local_dev/`, `runs/sealed_test/`, `runs/sealed_minidev/`, `runs/latency_probes/`, and `runs/sft_runs/`.

---

## Part 1: Monthly TCO Break-Even Model (`10k` to `10M` Requests / Month)

### 1.1 Measured Unit Cost & Serving Assumptions

| Input Parameter | Measured Value | Provenance / Notes |
|---|---|---|
| **Frontier `Arm 4` (`gpt-6.1-sol medium`, realized)** | **`$6.560 / 1k` req** | `runs/sealed_test/arm4_v3_frontier_gpt61_sol_medium.jsonl` (`$10.063 / 1,534`; `2,680` in / `120` out @ `$2 / $10` per 1M, `0%` auto-cache hit) |
| **Frontier `Arm 4` (67% prompt-cache sensitivity)** | `$3.148 / 1k` req | Sensitivity assuming explicit `prompt_cache_key` matches `gpt-5.4`'s `67%` cache hit (`$0.10/1M` cached input) |
| **Modal `H100` Serverless Online (conc = 1, expected mean)** | `Arm 2`: **`$0.498/1k`** · `Arm 3a`: **`$0.600/1k`** · `Arm 3b`: **`$0.454/1k`** | Measured completed warm HTTP streaming **mean** E2E (`454 / 547 / 414 ms`) × `$3.95 / 3,600` (zero continuous-batching credit; offline H100 batch lower bound is `$0.11–$0.12/1k`). Mean exceeds p50 (`424 / 500 / 387 ms`) because output latency is right-skewed. |
| **Modal `L4` Serverless Online (conc = 1, expected mean)** | `Arm 2`: `$0.825/1k` · `Arm 3a`: `$0.744/1k` · `Arm 3b`: `$0.555/1k` | Measured completed warm HTTP streaming **mean** E2E (`3,713 / 3,350 / 2,497 ms`) × `$0.80 / 3,600` on `300 GB/s` GDDR6; `H100` (`3.35 TB/s` HBM3) is **18%–40% cheaper** in mean serverless compute despite a 4.9x higher hourly rate. |
| **Dedicated `1× H100` (24/7, 730 hr/mo, symmetrical)** | **`$2,883.50 / mo`** | `$3.95/hr × 730 hr`; applied **symmetrically** to both Zero-SFT `Arm 5` and SFT `Arm 5` under the architectural assumption that 1× H100 sustains `10M req/mo` via vLLM continuous batching (`~3.8 req/s` average; not load-tested at peak concurrency). |
| **Dedicated `1× L4` (24/7, 730 hr/mo)** | **`$584 / mo`** | `$0.80/hr × 730 hr`; `2.4s–3.1s` p50; scaled to `4× L4` (`$2,336/mo`) at `10M req/mo` |
| **`Arm 5` Escalated Frontier Spend (actual subset)** | `Arm 2 v3`: **`$0.897/1k`** (`192` esc, `12.52%`) · `Arm 3a e2`: **`$0.684/1k`** (`148` esc, `9.65%`) | Exact realized `gpt-6.1-sol` charges on the escalated `sealed_test` subsets divided by `1,534` original queries (`$1.375 / 1,534` and `$1.049 / 1,534`). Exceeds naive `rate × $6.56` (`$0.821` / `$0.633`) by `8%–9%` because escalated queries carry wider schemas and longer reasoning chains (selection bias). |
| **Measured H100 LoRA SFT GPU Cost** | `Arm 3a`: **`$5.82`** · `Arm 3b`: **`$2.91`** | Actual Modal `H100` 2-epoch training bill (`results/sft_runs/*v2*.json`); amortized over a **6-month schema-drift retraining cycle** (`$0.97/mo` / `$0.49/mo`) |
| **SME Data-Prep & Verification Scenarios (`5,572` rows)** | `$0/ex` (`$0`) · `$5/ex` (`$27,860`) · `$15/ex` (`$83,580`) | Parametric sensitivity brackets amortized over a 6-month schema-drift refresh cycle (including `$0.97/mo` GPU): `$0.97/mo`, `$4,644.30/mo`, `$13,930.97/mo`. Grounded in Yu et al. (*Spider*, EMNLP 2018: `1,000` person-hours for `10,181` questions = `~5.9 min/question`, `5,693` unique SQL queries = `~10.5 min/unique SQL`) × U.S. BLS OEWS median hourly wages (Data Scientists SOC 15-2051 `$52–$58/hr` base → `~$5.1–$5.7/ex`; Database Architects SOC 15-1243 `$65–$67/hr` base, `~$85–$90/hr` fully loaded → `~$15.0–$15.8/ex`). |

> **Sensitivity Note (Measured vs. Parametric Inputs)**: All inference, escalation, and GPU training unit costs above are directly measured from our evaluation ledgers and Modal/OpenAI list rates. The SME curation rates (`$0 / $5 / $15 per example`) and 6-month refresh cadence are parametric sensitivity brackets grounded in the *Spider* annotation effort and U.S. BLS OEWS wage data above. The core commercial conclusion is structurally insensitive to the exact per-example price: because SFT saves `$0.213/1k` in escalated Frontier spend over dedicated Zero-SFT `Arm 5`, even an aggressive `$1/ex` hybrid-labeling bracket (`$930/mo` over 6 months) requires `~176k req/mo` to beat pure Frontier and `~4.36M req/mo` to beat dedicated Zero-SFT `Arm 5`.

---

### 1.2 Scenario A — Organic Verified Logs (`$0 / example` SME Data Prep)

*Applies when the enterprise already possesses clean, execution-verified SQL query logs (e.g., dbt / BI analyst audit trails). Both Zero-SFT and SFT cascades use expected mean serverless H100 compute, actual escalated Frontier subset spend, and symmetrical dedicated `1× H100` availability.*

| Deployment Architecture | `sealed_test` EX | Online p50 / p95 (`H100` or API) | `10k / mo` | `100k / mo` | `1M / mo` | `10M / mo` |
|---|---:|---|---:|---:|---:|---:|
| **Arm 4**: Pure `gpt-6.1-sol (medium)` *(realized)* | 66.5% | `2.72s / 5.27s` | `$65.6` | `$656` | `$6,560` | `$65,598` |
| **Arm 4**: Pure `gpt-6.1-sol` *(67% cache sensitivity)* | 66.5% | `2.72s / 5.27s` | `$31.5` | `$315` | `$3,148` | `$31,484` |
| **Arm 5 (Locked, Zero-SFT)**: Serverless `Arm 2 v3 -> gpt-6.1-sol` | 63.8% | `0.42s / ~5.7s` | `$13.9` | `$139` | `$1,395` | `$13,949` |
| **Arm 5 (Locked, Zero-SFT)**: Dedicated `1× H100` `Arm 2 v3 -> gpt-6.1-sol` | 63.8% | `0.42s / ~5.7s` | `$2,892` | `$2,973` | `$3,780` | `$11,849` |
| **Arm 5 (SFT)**: Serverless `Arm 3a -> gpt-6.1-sol` | **66.4%** | `0.50s / ~5.8s` | **`$13.8`** | **`$129`** | **`$1,285`** | `$12,836` |
| **Arm 5 (SFT)**: Dedicated `1× H100` `Arm 3a -> gpt-6.1-sol` | **66.4%** | `0.50s / ~5.8s` | `$2,891` | `$2,953` | `$3,568` | **`$9,720`** |
| **Arm 3a (SFT Only, VPC)**: Serverless `H100` | 60.9% | **`0.50s / 0.76s`** | `$7.0` | `$61.0` | `$601` | `$6,001` |
| **Arm 3a (SFT Only, VPC)**: Dedicated `1× H100` | 60.9% | **`0.50s / 0.76s`** | `$2,884` | `$2,884` | `$2,884` | **`$2,884`** |
| **Arm 3b (Compact SFT, VPC)**: Dedicated `L4` (`4× L4` @ `10M`) | 58.6% | `2.42s / 3.91s` | `$584` | `$584` | `$584` | `$2,336` |

**Takeaways (`$0/ex` Data Prep)**:
- Serverless `Arm 5 (Arm 3a -> gpt-6.1-sol)` (`$1.284/1k + $0.97/mo`) reaches **`99.8%` of frontier EX (`66.36%` vs `66.49%`)**, breaks even against pure frontier at **`184 req/mo`**, and beats serverless zero-SFT `Arm 5 (Arm 2 -> gpt-6.1-sol)` (`$1.395/1k`) on both accuracy (`+2.61pp`) and cost above **`8,711 req/mo`**.
- Dedicated `1× H100` (`$2,883.50/mo`) beats Serverless H100 starting at **`4.81M req/mo`** for SFT `Arm 3a` (`$0.600/1k`) and **`5.79M req/mo`** for Zero-SFT `Arm 2 v3` (`$0.498/1k`).

---

### 1.3 Scenario B & C — Paid SME Data Curation (`$5/ex` and `$15/ex`, 6-Month Schema-Drift Cycle)

*Because H100 GPU training costs only `$5.82`, SME labeling (`5,572 × $5 = $27,860` or `× $15 = $83,580`) completely dominates SFT economics. With symmetrical dedicated H100 availability for both cascades, paid SME labeling widens Zero-SFT's TCO lead even further at `10M/mo`:*

| SME Data Cost (Amortized / mo) | Volume | Pure `Arm 4` (`gpt-6.1-sol`) | Zero-SFT `Arm 5` (SL) | Zero-SFT `Arm 5` (Ded H100) | SFT `Arm 5` (SL) | SFT `Arm 5` (Ded H100) | Lowest-TCO Winner |
|---|---|---:|---:|---:|---:|---:|---|
| **`$5 / ex`** (`$4,644.30 / mo`) | `10k / mo` | `$65.6` | **`$13.9`** | `$2,892` | `$4,657` | `$7,535` | **Zero-SFT `Arm 5` (SL)** |
| **`$5 / ex`** (`$4,644.30 / mo`) | `100k / mo` | `$656` | **`$139`** | `$2,973` | `$4,773` | `$7,596` | **Zero-SFT `Arm 5` (SL)** |
| **`$5 / ex`** (`$4,644.30 / mo`) | `1M / mo` | `$6,560` | **`$1,395`** | `$3,780` | `$5,928` | `$8,211` | **Zero-SFT `Arm 5` (SL)** *(SFT beats Pure A4 > `880k/mo`)* |
| **`$5 / ex`** (`$4,644.30 / mo`) | `10M / mo` | `$65,598` | `$13,949` | **`$11,849`** | `$17,480` | `$14,363` | **Zero-SFT `Arm 5` (Ded)** *(Ded SFT is `+$2,514/mo` for `+2.61pp` EX; break-even > `21.8M/mo`)* |
| **`$15 / ex`** (`$13,930.97 / mo`) | `10k / mo` | `$65.6` | **`$13.9`** | `$2,892` | `$13,944` | `$16,821` | **Zero-SFT `Arm 5` (SL)** |
| **`$15 / ex`** (`$13,930.97 / mo`) | `100k / mo` | `$656` | **`$139`** | `$2,973` | `$14,059` | `$16,883` | **Zero-SFT `Arm 5` (SL)** |
| **`$15 / ex`** (`$13,930.97 / mo`) | `1M / mo` | `$6,560` | **`$1,395`** | `$3,780` | `$15,215` | `$17,498` | **Zero-SFT `Arm 5` (SL)** |
| **`$15 / ex`** (`$13,930.97 / mo`) | `10M / mo` | `$65,598` | `$13,949` | **`$11,849`** | `$26,766` | `$23,650` | **Zero-SFT `Arm 5` (Ded)** *(SFT beats Pure A4 > `2.64M/mo`)* |

**Executive TCO Rule**:
1. **GPU training cost is negligible (`$3–$6`); SME curation is the gate.** Without organic verified logs (`$0/ex`), never fine-tune below `~1M–3M req/mo` solely for cost savings—ship **Zero-SFT `Arm 5` (`Arm 2 v3 -> Frontier`)** on day one (`4.7x–5.5x` cheaper than pure frontier in online serving, and `6.5x` in offline batch, beating paid-label SFT across the entire `10k–10M/mo` range).
2. **Pay for SFT when** (a) you already have clean production query logs (`$0/ex`, breaking even against Zero-SFT at `8,711 req/mo` and reaching `$9,720/mo` at `10M/mo`), (b) you require **100% VPC / air-gapped** serving or sub-second p95 (`387–764 ms` on H100 vs `5.27s` API tail), or (c) high-volume workloads value `+2.61pp` EX and a 94% reduction in SQL timeouts (`51 -> 3` in cascade; `0` standalone) enough to justify `+$2,514/mo` over dedicated Zero-SFT at `10M/mo` (`$5/ex`).

---

## Part 2: Concrete Error Analysis (8 Illustrative Cases Grouped by Engineering Fix)

### Case 1 — What Context Scaffolding Fixes (`Arm 0 -> Arm 1`): Opaque Database Codes
- **Example**: `bird_dev_00105` (`sealed_test`, `financial`, `simple`) — *"There was a loan approved in 1994/8/25, where was that account opened, give the district Id of the branch."*
- **Arm 0 (Raw DDL, `EX = 0`, empty)**: `SELECT a.district_id FROM account a JOIN loan l ON a.account_id = l.account_id WHERE l.date = '1994-08-25' AND l.status = 'approved'` — hallucinated English word `'approved'` because raw DDL only declares `status TEXT`.
- **Arm 1 (Schema Card, `EX = 1`)**: Saw deterministic sample values `status: ['A', 'B', 'C', 'D']` in the Schema Card and emitted `WHERE l.date = '1994-08-25' AND l.status = 'A'`.
- **Actionable Fix**: Inject 3 distinct non-null sample values per column into every DDL schema card (`+4.24pp` on `sealed_test`, `p = 8.16e-6`; `+8.85pp` on `local_dev`, `p = 3.28e-6`).

### Case 2 — What Prompt Optimization Fixes (`Arm 1 -> Arm 2 v3`): Join Deduplication & Real Division
- **Example**: `bird_dev_00092` (`sealed_test`, `financial`, `simple`) — *"List out the no. of districts that have female average salary is more than 6000 but less than 10000?"*
- **Arm 1 (`EX = 0`)**: `SELECT COUNT(*) FROM district d JOIN client c ON d.district_id = c.district_id WHERE c.gender = 'F' AND d.A11 > 6000 AND d.A11 < 10000` — counted joined `client` rows instead of distinct districts!
- **Arm 2 `v3` (`EX = 1`)**: Guided by explicit SQLite aggregation rules + descriptive-alias 4-shot examples, emitted `SELECT COUNT(DISTINCT d.district_id) ...`.
- **Actionable Fix**: Explicit SQLite rules (`COUNT(DISTINCT ...)`, `CAST(... AS REAL)`) + descriptive-alias few-shots (`+3.00pp` on `sealed_test`, `p = 0.0088`).

### Case 3 — What LoRA SFT Fixes (`Arm 2 v3 -> Arm 3a / 3b`): Cross-Table Column Grounding & `ORDER BY ... LIMIT 1`
- **Example**: `bird_dev_00009` & `bird_dev_00010` (`sealed_test`, `california_schools`, `simple`) — *"Among the schools with the average score in Math over 560 in the SAT test, how many schools are directly charter-funded?"*
- **Arm 2 `v3` (`EX = 0`, `runtime_error`)**: Joined `frpm` instead of `schools` and queried `frpm.FundingType = 'Directly funded'` (`no such column: frpm.FundingType`). On `00010`, used `WHERE AvgScrRead = (SELECT MAX(AvgScrRead) FROM satscores)`, returning empty rows when the global max row was a district aggregate absent from `frpm`.
- **Arm 3a & Arm 3b (`EX = 1`)**: Both LoRA adapters grounded `schools.FundingType` cleanly and used `INNER JOIN ... ORDER BY T1.AvgScrRead DESC LIMIT 1`.
- **Actionable Fix**: Task-aligned LoRA SFT (`+3.98pp` pure causal lift on `sealed_test`, `p = 0.00036`; `+13.9pp` on `student_club`), slashing schema hallucinations and lifting `Arm 3a` executability to `95.2%` (`100%` valid JSON).

### Case 4 — Where Raw Benchmark SFT Breaks: Label Quoting Dialect Conflict ("Double-Quote Extinction")
- **Example**: `bird_train_00948` (`local_dev`, `superstore`) — *"List customer names from West region with Second Class ship mode..."*
- **Base `Arm 1` / `Arm 2 v3`**: Schema Card DDL uses standard ANSI SQLite double quotes (`"Customer Name"`, `"Ship Mode"`). Base `Qwen3-4B` naturally emitted `188` double-quoted identifiers and `0` unquoted-space crashes.
- **Raw SFT (`Arm 3a` / `Arm 3b`, `EX = 0`, `runtime_error`)**: Because BIRD `sft_train` gold SQL contained `438` MySQL backticks vs only `21` double quotes (`0.3%`), LoRA SFT extinguished double-quote generation (`188 -> 0` in `Arm 3a`, `188 -> 1–2` in `Arm 3b`) and emitted `SELECT T1.Customer Name FROM people AS T1 ...` (`no such column: T1.Customer`), accounting for `62%` (`18/29`) of `Arm 3a e2`'s errors and crashing `Arm 3b` by `-20.00pp` (`68.95% -> 48.95%`) on spaced-identifier `local_dev` DBs (`regional_sales` + `superstore`, `n = 190`).
- **Actionable Fix**: Before SFT on enterprise schemas with spaced identifiers, deterministically canonicalize training SQL quoting (`` `col` `` -> `"col"`) and aliases (`T1/T2` -> descriptive aliases) to match target DDL dialect.

### Case 5 — What Execution-Gated Cascade (`Arm 5`) Rescues: Loud Execution & Empty-Result Failures
- **Example**: `bird_dev_00001` (`sealed_test`, `california_schools`, `moderate`) — *"Please list the lowest three eligible free rates for students aged 5-17 in continuation schools."*
- **Arm 2 `v3` & Arm 3a (`EX = 0`, `pred_empty = True`)**: Filtered `WHERE "School Type" = 'Continuation School'` / `'Continuation Schools'` instead of `"Educational Option Type" = 'Continuation School'`, returning `0` rows in `2.3 ms`.
- **Arm 5 Gate -> `gpt-6.1-sol (medium)` (`EX = 1`)**: Our 1ms read-only SQLite sandbox flagged `pred_empty = True` and escalated to `gpt-6.1-sol`, which queried `"Educational Option Type" = 'Continuation School'` and returned the exact result. Across `sealed_test`, this deterministic gate rescued `105` (`Arm 2 -> 6.1`) and `84` (`Arm 3a -> 6.1`) queries at `12.5%` / `9.6%` escalation.
- **Actionable Fix**: Always put a read-only database execution gate (`exec_fail_or_empty` when legitimate empty results are rare, `exec_fail_only` otherwise) between small models and users.

### Case 6 — Production DB Efficiency Win of SFT Over Frontier: Preventing 30s Query Timeouts
- **Example**: `bird_dev_00268` (`sealed_test`, `toxicology`, `challenging`) — *"What are the elements for bond id TR001_10_11?"*
- **Arm 4 (`gpt-6.1-sol medium`, `EX = 0`, `timeout > 30,000 ms`)**: Emitted a correlated `WHERE EXISTS (SELECT 1 FROM connected AS c WHERE c.bond_id = 'TR001_10_11' AND (a.atom_id = c.atom_id OR a.atom_id = c.atom_id2))` — triggering an unindexed nested-loop scan that timed out at 30 seconds! Across `sealed_test`, `gpt-6.1-sol` hit `51` (`3.32%`) SQLite timeouts (`1.36x` median / `26.2x` p95 runtime vs gold).
- **Arm 3a & Arm 3b (`EX = 1`, `1.5 ms`)**: Emitted a flat indexed `SELECT T1.element FROM atom AS T1 INNER JOIN connected AS T2 ON T1.atom_id = T2.atom_id WHERE T2.bond_id = 'TR001_10_11'` completing in **`1.5 ms`** (`0` timeouts across all `1,534` queries, `0.58x` median / `1.42x` p95 runtime vs gold!).
- **Actionable Fix**: Track `sql_exec_ms` and enforce hard query timeouts in production; frontier models often over-engineer correlated subqueries/CTEs that degrade production DB CPU unless constrained by query-plan linting or fast-tier flat-join routing.

### Case 7 — Regime Boundary Failure: Silent Semantic Errors on Complex Analytical SQL (`sealed_minidev`)
- **Example**: `bird_minidev_00005` (`california_schools`, `challenging`) & `bird_minidev_00485` (`toxicology`, `challenging`).
- **All `Qwen3-4B` Arms (`EX = 0`, `exec = ok`, `pred_empty = False`)**: On `00005` (*"free-meal percentage below 0.18%"*), 4B compared the decimal column `< 0.18` (100x off!) instead of `< 0.0018`. On `00485`, 4B forgot `DISTINCT` and multi-hop neighbor deduplication. Because the SQL executed cleanly and returned non-empty wrong numbers, `328–359 / 500` errors slipped silently past the `Arm 5` execution gate (`24%–30%` cascade EX).
- **Arm 4 (`gpt-6.1-sol medium`, `EX = 1`)**: Inspected Schema Card decimal formatting (`< 0.0018`) and wrote clean multi-CTE deduplication, reaching **`81.60%` EX** (`+73.2pp` above 4B!).
- **Actionable Fix**: Execution-only gates cannot catch silent semantic errors on hard analytical workloads; deploy a **pre-execution complexity classifier** (e.g., query length, absence of explicit business metric definitions, multi-hop analytical phrasing) to route hard queries directly to Frontier, and codify metrics in a governed semantic layer (dbt / views).

### Case 8 — Irreducible Benchmark & Enterprise Data Noise (Three-Frontier Ceiling Proof)
- **Examples**: `bird_train_05304` (`Dirk Languish` in question vs `'Langosh'` in DB), `bird_train_05386` (`'Sundial'` vs `'Sundial '` trailing space), `bird_train_00596` (`evidence` specifies `'2011-09-01'` while gold uses `'2011-01-09'`), `bird_train_06024` (`superstore` DDL composite FK `(Product ID, Region)` obeyed by models while gold omitted `Region`).
- **Measured Impact**: Three evaluated OpenAI frontier configurations (`gpt-5.4 low`, `gpt-5.6-sol medium`, `gpt-6.1-sol medium`) clustered at `69.55%–70.37%` (`342/486`, `338/486`, `342/486`; McNemar `p = 1.00` between `5.4` and `6.1-sol`) on `local_dev`, missing the exact same `122/486` (`25.1%`) items; stratified manual audit of `21/122` confirmed **`20/21` (`95%`)** were benchmark/data-hygiene defects, consistent with Wretblad et al. (ACL Anthology, 2024: `15%–49%` BIRD noise) and Jin et al. (VLDB 2026: `52.8%` Mini-Dev annotation errors).
- **Actionable Fix**: Before blaming models for hitting a `~66%–70%` single-call ceiling, audit data hygiene (trim whitespace, normalize currency/date text, publish governed semantic views) and introduce interactive value-lookup / multi-turn execution-feedback agents when accuracy targets exceed `85%`.

---

## Part 3: Auditable Evaluation Ledger Summary

Every run writes append-only JSONL records with full metadata (`example_id`, `db_id`, `prompt_version`, `prompt_hash`, `schema_hash`, `adapter_digest`, `raw_output`, `parsed_sql`, `contract_valid`, `readonly_safe`, `exec_status`, `ex_score`, `input_tokens`, `cached_tokens`, `output_tokens`, `api_latency_ms`, `ttft_ms`, `sql_exec_ms`, `estimated_cost_usd`). Zero rows are dropped: JSON parse failures, truncations, SQL syntax/runtime errors, timeouts, and safety rejections are all scored `ex_score = 0` and retained in both EX and cost denominators.

| Directory | Split (`n` per ledger) | Ledgers Recorded | Role |
|---|---|---:|---|
| `runs/local_dev/` | `local_dev` (`486`) | 16 | Non-SFT bake-off, frontier prompt-parity ablation, 6 LoRA checkpoints, 3-generation frontier ceiling check |
| `runs/counterfactual_dev/` | `counterfactual_dev` (`36`) | 5 | Runtime-evidence perturbation stress test (`0/36` old-SQL parroting across base, SFT, frontier) |
| `runs/sealed_test/` | `sealed_test` (`1,534`) | 8 | Single-shot frozen primary confirmation across 11 unseen DBs |
| `runs/sealed_minidev/` | `sealed_minidev` (`500`) | 5 | Secondary hard-mode (92% challenging) regime boundary stress test |
| `runs/latency_probes/` | `latency_probe_55` (`55`) | 7 | Warm sequential `L4` & `H100` OpenAI-compatible vLLM HTTP streaming TTFT/E2E measurements |
| `runs/sft_runs/` | `sft_train` (`5,572` kept) | 5 | Smoke pilots + 3 parallel H100 LoRA training summaries with per-epoch SHA-256 `adapter_digest`s |

# Phase 2 Local Dev Bake-Off & Pre-SFT Go/No-Go Gate

**Date**: 2026-11-27  
**Split**: `local_dev` (`486` items across 6 unseen enterprise/public DBs; zero overlap with `sft_train` or `sealed_test`)  
**Counterfactual Stress Slice**: `counterfactual_dev` (`36` SQLite-verified perturbed items across all 6 `local_dev` DBs; manifest `configs/counterfactual_manifest.json`)

---

## 1. Non-SFT Scoreboard (`local_dev`, `n = 486`)

| Arm | Model & Prompt Configuration | EX (%) | Item 95% CI | DB-Cluster 95% CI | Contract Valid | SQL Exec | Empty Preds | Avg Tokens (In / Out) | Total Cost | Cost / 1k Valid |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline 0** | TF-IDF retrieval from `sft_train` (M4 CPU, p50 `1.04 ms`) | **0.00%** | `[0.0, 0.0]` | `[0.0, 0.0]` | 100.0% | 0.0% | 0 | — | `$0.000` | — |
| **Arm 0** | `Qwen3-4B` + raw DDL + 5-line minimal prompt | **52.88%** | `[48.4, 57.4]` | `[44.7, 58.7]` | 99.2% | 93.0% | 46 | `746 / 56` | `$0.141` | `$0.31` |
| **Arm 1** | `Qwen3-4B` + canonical Schema Card (+3 samples) + identical 5-line prompt | **61.73%** | `[57.2, 66.3]` | `[52.9, 71.4]` | 99.6% | 94.4% | 27 | `3,057 / 55` | `$0.120` | `$0.26` |
| **Arm 2 (`v2`)** *(logged iter 1)* | `Qwen3-4B` + SQLite rules + raw BIRD `T1/T2` few-shots + `analysis` | 60.91% | `[56.6, 65.2]` | `[49.5, 70.4]` | 100.0% | 91.6% | 27 | `3,871 / 105` | `$0.140` | `$0.31` |
| **Arm 2 (`v3`)** *(logged iter 2)* | `Qwen3-4B` + refined SQLite rules + descriptive-alias few-shots + `analysis` | **61.93%** | `[57.4, 66.3]` | `[50.3, 73.2]` | **100.0%** | 93.2% | 32 | `3,960 / 103` | `$0.140` | `$0.31` |
| **Arm 4 (`v2`)** *(logged iter 1)* | `gpt-5.4` (`low`) + Schema Card + concise prompt (p50 `2.76s` / p95 `4.65s`) | 64.40% | `[60.1, 68.7]` | `[55.8, 72.7]` | 100.0% | 100.0% | 20 | `2,622 / 195` | `$2.585` | `$5.32` |
| **Arm 4 (`v3`, locked)** *(logged iter 2)* | `gpt-5.4` (`low`) + Schema Card + fair BIRD output conventions (p50 `2.74s` / p95 `4.71s`) | **70.37%** | `[66.0, 74.5]` | `[60.2, 78.9]` | **100.0%** | **100.0%** | 18 | `2,684 / 192` | `$2.706` | `$5.57` |
| **Arm 4 (`arm2-v3` matched)** *(fairness ablation)* | `gpt-5.4` (`low`) + byte-identical `arm2-v3` 4-shot prompt (p50 `3.41s` / p95 `7.02s`) | 69.34% | `[65.2, 73.5]` | `[59.0, 77.2]` | 100.0% | 99.6% | 20 | `3,445 / 217` | `$2.775` | `$5.73` |

### Per-Database Breakdown (`local_dev`)

| Database (`n`) | Arm 0 (DDL) | Arm 1 (Card) | Arm 2 (`v3`) | Arm 4 (`gpt-5.4` `low` `v3`) |
|---|---:|---:|---:|---:|
| `book_publishing_company` (63) | 57.1% | 57.1% | 69.8% | **74.6%** |
| `college_completion` (45) | 28.9% | 40.0% | 37.8% | **44.4%** |
| `human_resources` (47) | 59.6% | 70.2% | 70.2% | **80.9%** |
| `regional_sales` (108) | 62.0% | 78.7% | 79.6% | **84.3%** |
| `superstore` (82) | 47.6% | 56.1% | 43.9% | **58.5%** |
| `synthea` (141) | 52.5% | 58.2% | 60.3% | **69.5%** |

### Paired Exact McNemar Tests
* **`Arm 0 -> Arm 1`** (pure context engineering): **`+8.85pp`** (`64` gained, `21` lost, **`p = 3.28e-6`**).
* **`Arm 1 -> Arm 2 v3`** (prompt optimization): **`+0.21pp`** (`51` gained, `50` lost, `p = 1.00`) — prompt engineering hits diminishing returns at ~62% on `Qwen3-4B` while adding `+903` input tokens and `+48` output tokens.
* **`Arm 2 v3 -> Arm 4 v3`** (frontier gap): **`+8.44pp`** (`67` frontier wins, `26` 4B wins, **`p = 2.53e-5`**).
* **`Arm 4 (arm2-v3 matched) -> Arm 4 v3 (zero-shot)`** (frontier prompt-parity check): **`+1.03pp`** (`18` zero-shot wins, `13` 4-shot wins, `p = 0.47`) — giving `gpt-5.4` `low` the identical 4-shot `arm2-v3` prompt was Pareto-dominated on EX (`69.34%` vs `70.37%`), executability (`99.6%` vs `100.0%`), latency (`p50 +24%`, `p95 +49%`), and cost (`$5.73` vs `$5.57/1k`), empirically validating zero-shot concise `Arm 4 v3` as the non-strawman frontier configuration.

### Arm 5 Deterministic Execution-Gated Cascade Preview (`local_dev`)
* **`Arm 2 v3 -> Arm 4 v3` (exec-fail only)**: `EX = 66.87%`, escalation rate `6.8%`, `24` recovered errors, `152` residual silent semantic errors, total cost `$0.314`.
* **`Arm 2 v3 -> Arm 4 v3` (exec-fail + empty-result trigger)**: **`EX = 69.34%`** (within `1.03pp` of pure `gpt-5.4` `low`), escalation rate `13.4%`, `36` recovered errors, `120` residual silent semantic errors, total cost **`$0.509`** (**5.3x cheaper** than `$2.706` pure frontier).

### Key Engineering Discoveries During Logged Dev Iteration
1. **Few-Shot Alias Poisoning (`Arm 2 v2` -> `v3`)**: Raw BIRD `sft_train` few-shots used generic `T1/T2/T3` aliases, inducing `Qwen3-4B` to adopt `T1/T2` on `336/486` queries (vs. `0/486` in Arm 1) and causing `28/41` (`68%`) of Arm 2 `v2`'s execution errors via table-alias swaps. Normalizing few-shot aliases to descriptive names cut `T1/T2` usage back to `0/486` and recovered `+1.03pp` EX and `+1.6pp` executability.
2. **Fair Frontier Specification (`Arm 4 v2` -> `v3`)**: `52/173` (`10.7pp`) of `gpt-5.4` `low` `v2`'s misses stemmed solely from two harmless output conventions (`first || ' ' || last` vs. two columns `first, last`, and tie-preserving `WHERE x = (SELECT MAX...)` vs. `ORDER BY ... LIMIT 1`). Adding two explicit sentences raised `gpt-5.4` `low` from `64.40%` to `70.37%` (`+5.97pp`), preventing a strawman frontier baseline.

---

## 2. Counterfactual Runtime-Evidence Pre-SFT Baseline (`n = 36`)
* **`Arm 2 v3` (`Qwen3-4B`)**: **`55.56%`** (`20 / 36`, `sql_exec = 94.4%`, `$0.125`)
* **`Arm 4 v3` (`gpt-5.4` `low`)**: **`61.11%`** (`22 / 36`, `sql_exec = 100.0%`, `$0.189`)
* Both models adapt to perturbed runtime rules rather than collapsing to 0% memorization; `gpt-5.4` `low` preserves a `+5.56pp` advantage.

---

## 3. Gate 4: 50-Item Manual Error Taxonomy (`Arm 2 v3`)
Audited `data/raw/arm2_v3_errors50.json`: 35 stratified items from the 67-item solvable gap (`Arm 4 v3 = 1`, `Arm 2 v3 = 0`) + 15 items where both failed.

### A. Solvable Gap (`Arm 4 = 1`, `Arm 2 = 0`, `n = 35`)
* **SFT-Amenable Pattern & Grounding Errors — `26 / 35` (`74.3%`)**:
  * Syntax / JSON-boundary / SQLite dialect errors (`9/35`): stray trailing `}` inside SQL (`4`), unclosed paren, unquoted spaced column, `LIMIT` before `UNION ALL`, `GROUP BY` after `LIMIT`, unparsed datetime equality.
  * `COUNT(DISTINCT ...)` & `COUNT(NULL)` discipline (`6/35`): counting join rows or `COUNT(deathdate)` where `deathdate IS NULL`.
  * Missing JOIN / wrong-table column attachment (`6/35`): querying `race`/`job_desc`/`state_abbr` on the wrong table or filtering `central_superstore` with `Region = 'East'`.
  * Sample-value leakage / `WHERE`-denominator / evidence drift (`5/35`): pasting raw UUID from Schema Card Sample Values instead of joining `patients`; putting target condition into `WHERE` making ratio `100%`.
* **Capacity / Multi-Table `UNION ALL` Reasoning Gap — `7 / 35` (`20.0%`)**: 4-way regional `superstore` `UNION ALL` synthesis when region is unstated, composite join keys, `AVG` vs. `SUM/COUNT` NULL-row nuance.
* **Benchmark Quirk Inside Gap — `2 / 35` (`5.7%`)**: e.g., gold SQL sorting `'US$...'` lexically without numeric cast while 4B cast correctly.

### B. Both Failed (`n = 15`)
* **`11 / 15` (`73%`)** stem from BIRD annotation quirks/typos (`'Joe'` vs. `'Joye'`, trailing space `'Sundial '`, contradictory `evidence` vs. gold SQL, unmentioned region in `superstore`), confirming `70.37%` is already close to the practical ceiling on `local_dev`.

---

## 4. Six-Point Pre-SFT Go / No-Go Gate Verdict: **GO**

| Gate | Requirement | Measured Result | Verdict |
|---|---|---|---|
| **1. Data Hygiene & Ceiling** | 0 split overlap; documented noise ceiling | 0 DB/question overlap; ~12% BIRD noise ceiling audited | **PASS** |
| **2. Schema Token Budget** | All eval DBs fit cleanly within context budget | `local_dev` `477–2,763` tok; `sealed_test` `369–4,324` tok | **PASS** |
| **3. Solvable Headroom** | Frontier proves solvability & leads 4B by `>= 8–12pp` (or large prompt compression win) | `gpt-5.4` `low` `70.37%` leads `Arm 2 v3` `61.93%` by **`+8.44pp`** (`p = 2.53e-5`), plus `+903` in / `+48` out prompt overhead to compress | **PASS** |
| **4. SFT-Amenable Error Share** | `>= 50%` of gap to frontier is SFT-amenable | **`74.3%`** (`26/35`) of inspected solvable gap is SFT-amenable | **PASS** |
| **5. Transparent Stack & Smoke** | Explicit `bf16` LoRA config + 100-item 1-epoch smoke | Gated first step of Phase 3 on Modal H100 (`transformers + peft + trl`, shared `apply_chat_template`) | **READY** |
| **6. Pre-Training TCO Sanity** | Realistic regime where SFT beats Frontier & Prompt 4B | 4B self-hosted inference (`$0.26–$0.31/1k`) is **~18x cheaper** than `gpt-5.4` `low` (`$5.57/1k`), with strong TCO payback at medium/high volume or strict latency SLAs | **PASS** |

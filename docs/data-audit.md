# Phase 0 Data Hygiene, Schema Budget & Noise Ceiling Audit

**Date**: 2026-11-27  
**Manifest**: `configs/splits_manifest.json` (`bird-sql-splits-v1`)  
**Policy**: Zero inspection of `sealed_test` or `sealed_minidev` question text, gold SQL, or query outputs (aggregate counts and schema metadata only).

---

## 1. Frozen Database-Disjoint Splits

| Split | Source | Databases | Rows | SHA-256 (prefix) | Role |
|---|---|---:|---:|---|---|
| **`sft_train`** | `birdsql/bird23-train-filtered` (minus `local_dev` DBs) | 63 | 6,115 | `84bf79789508` | SFT training & Arm 2 few-shot bank (max 3–5 items) |
| **`local_dev`** | 6 complete DBs held out from `bird23-train-filtered` | 6 | 486 | `10483743f2fd` | Scaffolding, prompt tuning, error taxonomy, checkpoint/router selection, 6-point Go/No-Go Gate |
| **`sealed_test`** | Official BIRD `dev_20240627/dev.json` | 11 | 1,534 | `002f901f6761` | Primary frozen confirmation set (`925 simple / 464 moderate / 145 challenging`) |
| **`sealed_minidev`** | Official `birdsql/bird_mini_dev` (`mini_dev_sqlite.jsonl`) | 11 | 500 | `f820cf461578` | Secondary hard-mode frozen slice (`8 simple / 32 moderate / 460 challenging`; only 13/500 exact question matches with `dev_20240627`) |

### Anti-Leakage & Cross-DB Similarity Verification
* `db_id` overlap across `sft_train`, `local_dev`, and `sealed_test`: **0**.
* Exact normalized question overlap across `sft_train`, `local_dev`, and `sealed_test`: **0**.
* Cross-database table/column Jaccard check:
  * Highest `train` vs. `sealed_test` Jaccard: `0.167` (`sales` <-> `debit_card_specializing`, generic ID/price column names only).
  * Detected one near-duplicate pair inside `train`: `law_episode` <-> `simpson_episodes` (`Jaccard = 0.868`). Both are kept together in `sft_train` (neither placed in `local_dev`).
* Selected `local_dev` DBs (6 distinct enterprise/public domains, zero near-duplicate sibling schemas in `sft_train`, 118.9 MB total SQLite):
  * `synthea` (Healthcare EHR, 141 Qs)
  * `regional_sales` (B2B Sales, 108 Qs)
  * `superstore` (E-commerce BI, 82 Qs)
  * `book_publishing_company` (Publishing Ops, 63 Qs)
  * `human_resources` (HR/People Analytics, 47 Qs)
  * `college_completion` (Education, 45 Qs)

---

## 2. Schema Card Format Parity & Token Budget Audit

### Format Parity Decision
The Hugging Face mirror (`prem-research/birdbench`) hosts all 69 training `.sqlite` binaries (median size 7.4 MB; 10 large DBs account for 29.3 GB of 32.4 GB total) without `database_description/*.csv`, whereas `train_column_meaning.json` exists only for `train` and not `dev`. To enforce **100% Train / Dev / Test input format parity** and mirror realistic enterprise deployments (where live DDL + sample column values exist without hand-curated CSV dictionaries):
* **Canonical Schema Card** = exact SQLite `CREATE TABLE` DDL + primary/foreign keys + up to **3 deterministic distinct non-null sample values** per column (truncated to 40 chars).

### Token Estimates (chars / 4)
* **`local_dev` (6 DBs)**:
  * Raw DDL: `206` – `1,150` tokens
  * Canonical Schema Card (DDL + 3 samples): **`477` – `2,763` tokens**
* **`sealed_test` (11 DBs)**:
  * Raw DDL: `244` – `1,816` tokens
  * Canonical Schema Card (DDL + 3 samples): **`369` – `4,324` tokens** (largest: `european_football_2` at `4,324` tokens across 199 columns; median: `1,420`–`2,439` tokens)
* **Gate 2 Result (PASS)**: Every `local_dev` and `sealed_test` database fits comfortably inside an 8k context window without needing risky column pruning.

---

## 3. Gold SQL Execution Verification

| Split | Executed OK | Errors | Timeouts (>5s) | Empty Gold Results | Latency p50 / p95 / max |
|---|---:|---:|---:|---:|---|
| **`local_dev`** (486) | **486 / 486** | 0 | 0 | **0** | `0.6 ms / 30.6 ms / 985.9 ms` |
| **`sealed_test`** (1,534, blind) | **1,532 / 1,534** | 0 | **2** | **0** | `0.6 ms / 58.1 ms / 2,571.9 ms` |
| **`sealed_minidev`** (500, blind) | **499 / 500** | 0 | **1** | 3 | `1.7 ms / 148.1 ms / 2,879.5 ms` |

* **Action Taken**: Raised evaluator per-query SQLite timeout from 10s to **30s** (matching official BIRD) inside isolated multiprocessing workers so legitimate slow gold queries never false-timeout while runaway `CROSS JOIN`s remain bounded.
* **Empty-Result False Positive Risk**: **0/1,532** gold queries return empty sets on `sealed_test` (`0/486` on `local_dev`), eliminating empty-set coincidence inflation.

---

## 4. Gate 1: 50-Item Manual `local_dev` Label-Quality & Enterprise-Dirtiness Audit

Manual inspection of 50 stratified `local_dev` examples (`data/raw/local_dev_audit50.json`, 8–9 per DB across all 6 DBs):
* **Clean, unambiguous items**: **~44 / 50 (~88%)**.
* **Annotation quirks / ambiguities**: **~6 / 50 (~12%)**, confirming BIRD's documented ~88–92% realistic ceiling:
  * Extra unrequested column in gold SQL (e.g., `synthea` #53 returns `(AVG(VALUE), units)` when asked only for average weight; `college_completion` #249 returns filter constant `race`).
  * `COUNT` vs. `SUM` ambiguity (2 items in `college_completion`: #391 and #231 count rows instead of summing `grad_cohort`).
  * Evidence/join imperfection (2 items: `synthea` #107 `evidence` says `MIN(DATE)` while SQL rightly takes `ORDER BY DATE DESC LIMIT 1`; `superstore` #149 joins all 4 regional tables unnecessarily).
* **High-Signal Real-World Dirtiness Observed (Validates Arm 1 & Arm 2 Design)**:
  * Currency stored as formatted TEXT: `human_resources.employee.salary` = `'US$100,000.00'` (requires `CAST(REPLACE(SUBSTR(salary, 4), ',', '') AS REAL)`).
  * Numeric columns with commas inside TEXT: `regional_sales.`Sales Orders`.`Unit Price`` requires `REPLACE(..., ',', '')`.
  * Non-ISO date strings & trailing whitespace: `'3/12/97'`, `'1991-06-15 00:00:00.0'`, `'WakeFern '`.
  * Unmentioned single-letter codes (`marital = 'S'`) discoverable only via column sample values.
  * Frequent SQLite integer-division (`CAST(... AS REAL)`) and spaced-identifier backtick escaping (`` `Sales Orders` ``, `` `Customer Names` ``).

**Gate 1 & Gate 2 Verdict**: **PASS.** Data hygiene, split integrity, format parity, gold executability, and real enterprise complexity are all verified. Ready to build Phase 1 evaluation harness.

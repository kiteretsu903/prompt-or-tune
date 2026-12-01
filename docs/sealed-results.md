# Phase 4 Frozen Sealed-Test Confirmation & Online Latency Results

**Date**: 2026-11-28  
**Freeze Manifest**: `configs/sealed_test_freeze.json` (`phase4-sealed-freeze-v1`)  
**Primary Split**: `sealed_test` (`1,534` items across 11 unseen BIRD `dev_20240627` DBs; strictly single-shot, zero dev-style tuning)  
**Secondary Hard-Mode Split**: `sealed_minidev` (`500` items across the same 11 DBs; 92% `challenging`, sparse/conversational `evidence`)  
**Online Latency Probe**: `data/processed/latency_probe_55.jsonl` (`55` stratified items, `5` per DB × `11` DBs, warm local OpenAI-compatible vLLM HTTP streaming server, `warmup_n = 3`)

---

## 1. Primary Confirmation Matrix (`sealed_test`, `n = 1,534`)

| Arm | Model & Prompt / Adapter | EX (%) | % of Frontier | Item 95% CI | DB-Cluster 95% CI | Valid JSON | SQL Exec | Empty Preds | Avg Tokens (In / Out) | SQL Time vs Gold (p50 / p95) | Batch Eval Cost (`n=1,534`) | Cost / 1k Req |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| **Baseline 0** | TF-IDF retrieval (`sft_train`, M4 CPU, p50 `1.70 ms`) | **0.00%** | 0.0% | `[0.0, 0.0]` | `[0.0, 0.0]` | 100.0% | 0.0% | 0 | — | — | `$0.000` | `$0.00` |
| **Arm 0** | `Qwen3-4B` + Raw DDL (`arm0-v1`) | **49.67%** | 74.7% | `[47.2, 52.2]` | `[41.6, 57.9]` | 99.5% | 90.9% | 152 | `922 / 50` | — | `$0.122` | `$0.08` |
| **Arm 1** | `Qwen3-4B` + Schema Card (`arm1-v1`) | **53.91%** | 81.1% | `[51.4, 56.5]` | `[45.5, 62.6]` | 99.2% | 91.9% | 92 | `2,863 / 51` | `0.94x / 3.36x` *(5 TO)* | `$0.156` | `$0.10` |
| **Arm 2 `v3`** | `Qwen3-4B` + SQLite Rules + 4-shot + `analysis` (`arm2-v3`) | **56.91%** | 85.6% | `[54.4, 59.3]` | `[50.5, 63.8]` | 99.7% | 92.6% | 78 | `3,766 / 98` | `0.94x / 2.80x` *(0 TO)* | `$0.166` | `$0.11` |
| **Arm 3b (`s42`)** | `Qwen3-4B` Compact LoRA SFT (`arm3b-v1`, e2) | **58.60%** | 88.1% | `[56.1, 61.1]` | `[51.1, 66.7]` | 99.9% | 93.7% | 67 | `2,846 / 57` | `0.71x / 2.02x` *(0 TO)* | `$0.192` | `$0.12` |
| **Arm 3b (`s123`)** | `Qwen3-4B` Compact LoRA SFT (`arm3b-v1`, e2, variance seed) | **57.50%** | 86.5% | `[54.8, 59.9]` | `[51.0, 64.3]` | 99.6% | 92.2% | 77 | `2,846 / 56` | — | `$0.186` | `$0.12` |
| **Arm 3a (`s42`)** | `Qwen3-4B` Matched LoRA SFT (`arm2-v3`, e2, identical `prompt_hash`) | **60.89%** | **91.6%** | `[58.3, 63.3]` | `[53.6, 68.4]` | **100.0%** | **95.2%** | 75 | `3,766 / 72` | **`0.58x / 1.42x`** *(0 TO)* | `$0.189` | `$0.12` |
| **Arm 5 (Locked Primary)** | `Arm 2 v3 -> gpt-6.1-sol (medium)` (`exec_fail_or_empty`, `12.5%` esc) | **63.75%** | **95.9%** | — | — | 100.0% | 99.5% | — | — | `105` rescued / `469` silent *(7 TO)* | **`$1.542`** | **`$1.00`** *(6.5x cheaper)* |
| **Arm 5 (Pre-Reg SFT Cascade)** | `Arm 3a e2 -> gpt-6.1-sol (medium)` (`exec_fail_or_empty`, `9.6%` esc) | **66.36%** | **99.8%** | — | — | 100.0% | 99.8% | — | — | `84` rescued / `452` silent *(3 TO)* | **`$1.238`** | **`$0.81`** *(8.1x cheaper)* |
| **Arm 4 `v3`** | `gpt-6.1-sol` (`reasoning.effort = medium`, `arm4-v3`) | **66.49%** | 100.0% | `[64.3, 68.8]` | `[60.3, 73.7]` | 100.0% | 96.7% | 33 | `2,680 / 120` | `1.36x / 26.20x` *(51 TO)* | `$10.063` | `$6.56` |

*Note: All costs for `Arm 0–Arm 3b` in the table above reflect offline H100 batch GPU billing (`$0.001097/s` with vLLM prefix caching); production online serving cost and latency are analyzed separately via the warm HTTP streaming probes in Section 4 and the Phase 5 TCO model. `Arm 4 v3` realized `0%` automatic prompt cache hits on `sealed_test` (`$6.56/1k` total, `$6.79/1k` valid executable), consistent with `local_dev` (`1%` cache hit).*

### Paired Exact McNemar Tests (`sealed_test`, `n = 1,534`)

| Step / Hypothesis | Paired Wins / Losses | Delta EX | Exact McNemar `p` | Statistical Verdict |
|---|---:|---:|---:|---|
| `Arm 1` vs `Arm 0` (Schema Card context scaffolding) | `+137 / -72` | **`+4.24pp`** | **`8.16e-6`** | Highly significant |
| `Arm 2 v3` vs `Arm 1` (SQLite rules + descriptive 4-shot + `analysis`) | `+171 / -125` | **`+3.00pp`** | **`0.0088`** | Significant |
| `Arm 3b (s42)` vs `Arm 1` (Compact SFT vs Compact Base) | `+191 / -119` | **`+4.69pp`** | **`5.14e-5`** | Highly significant |
| `Arm 3b (s42)` vs `Arm 2 v3` (Compact SFT vs Long 4-shot Base) | `+159 / -133` | `+1.69pp` | `0.1433` | Matches/exceeds long prompt with `-24%` in / `-42%` out tokens |
| `Arm 3b (s42)` vs `Arm 3b (s123)` (Multi-seed stability) | `+95 / -78` | `+1.11pp` | `0.2237` | Stable across seeds (`1.11pp` spread) |
| **`Arm 3a (s42)` vs `Arm 2 v3` (Pure causal LoRA SFT, identical `prompt_hash`)** | `+173 / -112` | **`+3.98pp`** | **`0.00036`** | **Highly significant causal SFT lift** |
| `Arm 3a (s42)` vs `Arm 3b (s42)` (Prompt rules + `analysis` on top of SFT) | `+124 / -89` | **`+2.28pp`** | **`0.0196`** | Significant |
| `Arm 4` (`gpt-6.1-sol med`) vs `Arm 3a (s42)` (Remaining frontier gap) | `+237 / -151` | **`+5.61pp`** | **`1.48e-5`** | Highly significant |

### Complete Arm 5 Cascade Matrix (`sealed_test`, `n = 1,534`, Fallback = `gpt-6.1-sol medium`)

| Fast Tier -> `gpt-6.1-sol (medium)` | Trigger | Final EX (%) | % of Frontier | Escalation Rate | Rescued | Residual Silent Errors | Total Cost (`n=1,534`) | Cost / 1k Req |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Arm 1 -> gpt-6.1-sol` | `exec_fail_only` | 58.67% | 88.2% | 8.1% | 73 | 583 | `$1.050` | `$0.68` |
| `Arm 2 v3 -> gpt-6.1-sol` | `exec_fail_only` | 61.08% | 91.9% | 7.4% | 64 | 547 | `$0.958` | `$0.62` |
| `Arm 3b (s42) -> gpt-6.1-sol` | `exec_fail_only` | 61.99% | 93.2% | 6.3% | 52 | 539 | `$0.867` | `$0.57` |
| `Arm 3a (s42) -> gpt-6.1-sol` | `exec_fail_only` | 63.82% | 96.0% | 4.8% | 45 | 527 | `$0.716` | `$0.47` |
| `Arm 1 -> gpt-6.1-sol` | `exec_fail_or_empty` | 61.86% | 93.0% | 14.1% | 122 | 491 | `$1.793` | `$1.17` |
| **`Arm 2 v3 -> gpt-6.1-sol` (Locked Primary)** | **`exec_fail_or_empty`** | **63.75%** | **95.9%** | **12.5%** | **105** | **469** | **`$1.542`** | **`$1.00`** |
| `Arm 3b (s42) -> gpt-6.1-sol` | `exec_fail_or_empty` | 63.95% | 96.2% | 10.6% | 82 | 472 | `$1.355` | `$0.88` |
| `Arm 3b (s123) -> gpt-6.1-sol` | `exec_fail_or_empty` | 64.67% | 97.3% | 12.8% | 110 | 455 | `$1.514` | `$0.99` |
| **`Arm 3a (s42) -> gpt-6.1-sol` (Pre-Reg SFT)** | **`exec_fail_or_empty`** | **66.36%** | **99.8%** | **9.6%** | **84** | **452** | **`$1.238`** | **`$0.81`** |

---

## 2. Difficulty & Per-Database Stratification (`sealed_test`, `n = 1,534`)

### By Official BIRD Difficulty

| Difficulty (`n`) | Arm 0 | Arm 1 | Arm 2 `v3` | Arm 3b (`s42`) | Arm 3a (`s42`) | Arm 5 (`Arm 2`) | Arm 5 (`Arm 3a`) | Arm 4 (`gpt-6.1-sol`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`simple`** (`925`, 60.3%) | 57.3% | 61.2% | 64.3% | 66.5% | 67.9% | 70.3% | **72.6%** | 72.2% |
| **`moderate`** (`464`, 30.2%) | 38.6% | 43.3% | 47.4% | 47.4% | 51.9% | 55.6% | **58.8%** | **58.8%** |
| **`challenging`** (`145`, 9.5%) | 36.6% | 41.4% | 40.0% | 44.1% | 44.8% | 48.3% | 50.3% | **54.5%** |

### By Database (11 Unseen DBs)

| Database (`n`) | Arm 0 | Arm 1 | Arm 2 `v3` | Arm 3b (`s42`) | Arm 3a (`s42`) | Arm 4 (`gpt-6.1-sol`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `california_schools` (89) | 16.9% | 21.3% | 32.6% | 32.6% | 40.4% | **64.0%** | Spaced/symbol columns + ratio semantics |
| `card_games` (191) | 47.1% | 48.2% | 50.8% | 54.5% | **58.6%** | 57.6% | `gpt-6.1-sol` hit 16 SQLite 30s timeouts |
| `codebase_community` (186) | 62.4% | 65.6% | 65.1% | 65.1% | **66.7%** | 64.5% | `gpt-6.1-sol` hit 13 SQLite 30s timeouts |
| `debit_card_specializing` (64) | 43.8% | 51.6% | 57.8% | 54.7% | 53.1% | **73.4%** | Complex multi-year ratios |
| `european_football_2` (129) | 46.5% | 48.1% | 61.2% | 63.6% | 65.9% | **67.4%** | Largest schema (199 cols); `gpt-6.1-sol` 14 TO |
| `financial` (106) | 41.5% | 53.8% | 51.9% | 50.0% | 47.2% | **67.9%** | Wretblad et al. (2024): 49% noisy |
| `formula_1` (174) | 39.7% | 39.7% | 48.9% | 46.6% | 48.3% | **64.9%** | Multi-hop race/lap aggregations |
| `student_club` (158) | 58.9% | 65.2% | 64.6% | 74.7% | 78.5% | **86.1%** | Largest SFT gain (`+13.9pp` vs Arm 2) |
| `superhero` (129) | 80.6% | 86.0% | 81.4% | **87.6%** | 86.8% | 86.8% | Clean schema; SFT matches/beats frontier |
| `thrombosis_prediction` (163) | 50.3% | 52.1% | **57.1%** | 53.4% | 55.2% | 49.1% | Wretblad et al. (2024): 40% noisy |
| `toxicology` (145) | 42.1% | 51.0% | 48.3% | 52.4% | 57.2% | **59.3%** | `gpt-6.1-sol` hit 6 SQLite 30s timeouts |

**Key SQL Efficiency Finding**: `gpt-6.1-sol (medium)` had `0` syntax/runtime errors across `1,534` items, yet produced `51` (`3.32%`) 30-second SQLite timeouts (`1.36x` median / `26.2x` p95 execution latency vs gold) due to heavy nested CTEs/correlated `EXISTS` on large tables. Conversely, LoRA SFT (`Arm 3a e2`) generated flat, index-friendly `INNER JOIN`s with **`0` timeouts** and **`0.58x` median / `1.42x` p95** SQL runtime vs gold.

---

## 3. Secondary Hard-Mode Regime Stress Test (`sealed_minidev`, `n = 500`, 92% Challenging)

`birdsql/bird_mini_dev` represents a dramatically harder regime: `460/500` (`92%`) `challenging`, conversational multi-clause queries, `135/500` (`27%`) empty `evidence`, and cleaned multi-CTE gold SQL (`ROUND(..., 6)`, `NULLIF(..., 0)`).

| Arm | EX (%) | Item 95% CI | DB-Cluster 95% CI | SQL Exec | Empty Preds | Eval Cost (`n=500`) |
|---|---:|---|---|---:|---:|---:|
| **Arm 1** (`Qwen3-4B` Schema Card) | 8.40% | `[6.0, 10.8]` | `[6.6, 10.9]` | 84.6% | 36 | `$0.138` |
| **Arm 2 `v3`** (`Qwen3-4B` Prompt Opt) | 7.60% | `[5.4, 10.0]` | `[5.3, 10.6]` | 78.8% | 29 | `$0.135` |
| **Arm 3b (`s42`)** (`Qwen3-4B` Compact SFT) | 6.40% | `[4.4, 8.6]` | `[4.2, 9.0]` | 84.0% | 39 | `$0.199` |
| **Arm 3a (`s42`)** (`Qwen3-4B` Matched SFT) | 5.20% | `[3.4, 7.2]` | `[3.0, 8.0]` | 83.8% | 36 | `$0.163` |
| **Arm 5** (`Arm 2 v3 -> gpt-6.1-sol`, `27.0%` esc) | 29.60% | — | — | — | `110` rec / **`328` silent** | `$1.360` |
| **Arm 5** (`Arm 3a -> gpt-6.1-sol`, `23.4%` esc) | 24.00% | — | — | — | `94` rec / **`359` silent** | `$1.209` |
| **Arm 4 `v3`** (**`gpt-6.1-sol medium`**, p50 `4.76s` / p95 `9.49s`) | **81.60%** | `[78.2, 85.0]` | `[75.5, 87.0]` | **94.2%** *(5.8% TO)* | 4 | `$3.997` |

**Regime Boundary Finding**: When workload complexity shifts from standard BI (`sealed_test`: 90% simple/moderate) to complex, conversational, sparse-evidence analytical SQL (`sealed_minidev`: 92% challenging), 4B models collapse to `5.2%–8.4%` while remaining `~80%–85%` syntactically executable—generating **`328–359 / 500` silent semantic errors** that bypass execution-only gates (`Arm 5` stalls at `24%–30%`). Meanwhile `gpt-6.1-sol (medium)` achieves **`81.60%`** via genuine multi-CTE reasoning (manually verified distinct SQL structure from gold). In production, hard/sparse-evidence analytical traffic must be routed *before* generation via complexity classification or semantic-layer routing rather than relying on post-execution error fallback alone.

---

## 4. Warm Online Streaming HTTP Latency Probes (`L4` vs `H100` vs `gpt-6.1-sol`)

Measured sequentially over `data/processed/latency_probe_55.jsonl` (`5` items × `11` DBs, `warmup_n = 3`) against a warm local OpenAI-compatible `vllm serve` HTTP streaming server (`--enable-prefix-caching --dtype bfloat16 --max-model-len 8192`).

> [!NOTE]
> **Real-World `vllm serve` Serving Catch (`5–6 / 55` items)**: While offline `vllm.LLM.generate()` automatically clamps `max_tokens` to fit `max_model_len = 8192`, online `vllm serve` strictly enforces `prompt_tokens + max_tokens (2048) <= 8192`, returning HTTP 400 on `european_football_2` (199 columns, ~6,200+ prompt tokens). Percentiles below report completed requests (`n = 49–50` across 10 DBs) alongside all-55 raw figures in parentheses; production vLLM deployments should set `--max-model-len 16384` or dynamically cap `max_tokens = min(2048, max_model_len - prompt_tokens)`.

| Hardware & Model | Arm | Completed `n` | Avg Tok (In / Out) | TTFT p50 / p95 (ms) | E2E API Latency p50 / p95 (ms) | Speedup vs `gpt-6.1-sol` (p50 / p95) |
|---|---|---:|---:|---:|---:|---:|
| **Modal `L4`** (`$0.80/hr`, 300 GB/s GDDR6) | `Arm 1` (compact base) | 49/55 | `2,341 / 59` | `80.5 / 521.6` | `1,830 / 3,165` *(1,775 / 2,911)* | `1.5x / 1.7x` |
| **Modal `L4`** (`$0.80/hr`) | `Arm 2 v3` (4-shot base) | 49/55 | `3,244 / 103` | `83.6 / 561.9` | `3,354 / 5,664` *(3,246 / 5,436)* | `0.8x / 0.9x` *(slower!)* |
| **Modal `L4`** (`$0.80/hr`) | `Arm 3a e2` (matched SFT) | 49/55 | `3,244 / 80` | `98.3 / 657.6` | `3,080 / 4,691` *(3,019 / 4,636)* | `0.9x / 1.1x` |
| **Modal `L4`** (`$0.80/hr`) | `Arm 3b e2` (compact SFT) | 49/55 | `2,324 / 60` | `96.5 / 591.7` | `2,422 / 3,911` *(2,337 / 3,736)* | `1.1x / 1.3x` |
| **Modal `H100`** (`$3.95/hr`, 3.35 TB/s HBM3) | `Arm 2 v3` (4-shot base) | 50/55 | `3,237 / 101` | **`23.9 / 73.1`** | `424 / 692` *(408 / 672)* | `6.4x / 7.6x` |
| **Modal `H100`** (`$3.95/hr`) | `Arm 3a e2` (matched SFT) | 50/55 | `3,237 / 79` | `30.3 / 100.5` | `500 / 764` *(493 / 758)* | `5.4x / 6.9x` |
| **Modal `H100`** (`$3.95/hr`) | `Arm 3b e2` (compact SFT) | 49/55 | `2,324 / 60` | **`24.6 / 90.6`** | **`387 / 647`** *(380 / 633)* | **`7.0x / 8.1x`** |
| **OpenAI API** (`sealed_test`, `n=1,534`) | `Arm 4 v3` (`gpt-6.1-sol med`) | 1,534 | `2,680 / 120` | — *(non-stream)* | `2,722 / 5,270` | `1.0x / 1.0x` |

### Key Systems & Serving Takeaways
1. **Do NOT blindly serve `bf16` 4B models on an `L4` expecting sub-second latency**: Memory-bandwidth limits (`300 GB/s` GDDR6) put `L4` `Arm 2 v3` (`3.35s` p50 / `5.66s` p95) and `Arm 3a e2` (`3.08s` p50) *slower* than OpenAI's hosted `gpt-6.1-sol (medium)` (`2.72s` p50; `2.82–2.84s` matched-ID median)! To hit sub-second enterprise interactive latency with `Qwen3-4B` in `bf16`, you need high-bandwidth HBM3 (`H100` `3.35 TB/s` delivers **`24–30 ms` TTFT** and **`387–500 ms` p50 E2E**, `5.4x–7.0x` faster than all-1,534 frontier and **18%–40% cheaper** in mean serverless compute) or FP8/AWQ quantization on smaller GPUs.
2. **Measured Prompt Compression & LoRA Overhead**: Compact `Arm 3b e2` cuts E2E latency by **`-21.4%` on `L4`** (`3,080 -> 2,422 ms`) and **`-22.6%` on `H100`** (`500 -> 387 ms`) relative to `Arm 3a e2`. Unmerged runtime vLLM LoRA serving adds `+6.4 ms` p50 TTFT and `+76 ms` p50 E2E on `H100` (`Arm 3a` vs `Arm 2 v3`), which vanishes if LoRA weights are merged into base weights (`peft.merge_and_unload()`) for single-tenant deployment.

---

## 5. Retrospective Zero-Leakage Pre-Execution + Post-Execution Dual-Gate Router (`Arm 5b`)

Because post-execution gating alone (`Arm 5`) collapsed on `sealed_minidev` (`24.0%–29.6%` vs `81.6%` due to `~80%` silent semantic errors), we conducted a **retrospective post-Phase-4 analysis** (not part of the pre-registered `configs/sealed_test_freeze.json`) via an offline, zero-leakage dual-gate router (`src/bird_eval/router.py`, `tests/test_router.py`) that scores each query *before* generation using only `(question, evidence, SchemaCard)`—never gold SQL, difficulty labels, or outcomes:

- **Transparent Domain-Prior Heuristic (`Arm 5b Heuristic`)**: Additive complexity score (`+2` if `question_words >= 25` or `sentence_count >= 2`; `+1` each for `evidence_empty`, universal analytical phrasing cue, `schema_lexical_overlap < 0.15`, or `num_columns >= 100`). Pre-routed queries skip the 4B tier completely (billing only Frontier); remaining queries run 4B + post-execution `exec_fail_or_empty` gate.
- **Supervised Control (`Arm 5b Supervised`)**: `StandardScaler + LogisticRegression(class_weight="balanced")` trained **strictly on `local_dev` (`n = 486`)** (`target_mode = "silent_frontier_win"`, `escalate_on_empty = True`), then applied zero-shot to unseen splits.
- **Matched-Pre-Route-Rate Random Control**: 200-trial Monte Carlo random pre-routing at the exact same `pre_route_rate` (`vsRand = EX - random_EX`). Note that matching `pre_route_rate` does not equate total Frontier calls or spend (`score >= 2` on Mixed `75/25`: heuristic uses **fewer** total Frontier calls `50.6%` vs `52.85%` for random, at `$4.04/1k` vs `$3.82/1k` because `sealed_minidev` Frontier items have higher unit token cost; `score >= 3`: `35.6%` vs `37.99%` calls, `$2.89/1k` vs `$2.84/1k`).

### Dual-Gate Router Results (`Arm 3a e2 -> gpt-6.1-sol medium`, `escalate_on_empty = True`)

| Workload (`n`) | Routing Policy | Final EX (%) | % of Frontier | Pre-Route | Post-Esc | Total Frontier | Silent-Win Recall | Cost / 1k | Skill vs. Matched-Rate Random |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sealed_test`** (`1,534`, BI) | Pure `gpt-6.1-sol (medium)` | 66.49% | 100.0% | 100.0% | 0.0% | 100.0% | — | `$6.56` | — |
| | `Arm 5` (Post-Exec Only) | 66.36% | 99.8% | 0.0% | 9.6% | **9.6%** | 0.0% | **`$0.81`** | — |
| | **`Arm 5b` Heuristic (`score >= 3`)** | **66.75%** | **100.4%** | 12.1% | 7.6% | 19.7% | 16.3% | **`$1.57`** | `+0.40pp` |
| | **`Arm 5b` Heuristic (`score >= 2`)** | **67.28%** | **101.2%** | 29.0% | 6.0% | 35.0% | 37.3% | `$2.77` | **`+0.88pp`** |
| | `Arm 5b` Supervised (`p >= 0.50`, dev-fit) | 65.38% | 98.3% | 11.7% | 8.8% | 20.5% | 11.1% | `$1.30` | `-1.00pp` |
| **`sealed_minidev`** (`500`, Hard) | Pure `gpt-6.1-sol (medium)` | 81.60% | 100.0% | 100.0% | 0.0% | 100.0% | — | `$7.99` | — |
| | `Arm 5` (Post-Exec Only) | 24.00% | 29.4% | 0.0% | 23.4% | 23.4% | 0.0% | `$2.42` | — |
| | **`Arm 5b` Heuristic (`score >= 2`)** | **80.60%** | **98.8%** | **97.0%** | 1.4% | 98.4% | **98.3%** | `$7.92` | `+0.79pp` |
| | `Arm 5b` Heuristic (`score >= 3`) | 70.40% | 86.3% | 79.6% | 5.0% | 84.6% | 80.8% | `$6.95` | `+0.61pp` |
| | `Arm 5b` Supervised (`p >= 0.50`, dev-fit) | 52.20% | 64.0% | 45.2% | 11.8% | 57.0% | 48.5% | `$4.52` | `+2.28pp` |
| **Mixed Enterprise `75/25`** (`2,034`) | Pure `gpt-6.1-sol (medium)` | 70.21% | 100.0% | 100.0% | 0.0% | 100.0% | — | `$6.91` | — |
| | `Arm 5` (Post-Exec Only) | 55.95% | 79.7% | 0.0% | 13.0% | 13.0% | 0.0% | `$1.20` | — |
| | **`Arm 5b` Heuristic (`score >= 2`)** | **70.55%** | **100.5%** | 45.7% | 4.9% | **50.6%** | **77.3%** | **`$4.04`** *(42% off)* | **`+8.13pp`** *(vs `62.43%` rand)* |
| | **`Arm 5b` Heuristic (`score >= 3`)** | **67.65%** | **96.4%** | 28.7% | 7.0% | **35.6%** | 58.6% | **`$2.89`** *(2.4x cheaper)* | **`+7.62pp`** *(vs `60.03%` rand)* |
| | `Arm 5b` Supervised (`p >= 0.50`, dev-fit) | 62.14% | 88.5% | 19.9% | 9.5% | 29.4% | 35.6% | `$2.09` | `+3.40pp` |

*Zero-SFT `Arm 2 v3 -> gpt-6.1-sol (medium)` on Mixed `75/25` (`n = 2,034`) shows the identical pattern: Post-Exec Only `55.36%` (`$1.43/1k`) -> **`Arm 5b` Heuristic (`score >= 2`) `69.03%`** (`98.3%` of frontier, `$4.11/1k`, **`+6.96pp`** over matched random) and **`score >= 3` `66.32%`** (`94.5%` of frontier, `$3.07/1k`, **`+6.70pp`** over matched random).*

### Key Dual-Gate Takeaways
1. **Beating Pure Frontier on Mixed Workloads at 42% Lower Cost**: On the combined `2,034`-item mixed workload (`75.4%` standard BI + `24.6%` hard analytical), **`Arm 5b` Heuristic (`score >= 2`, `Arm 3a -> gpt-6.1-sol`)** achieves **`70.55%` EX—surpassing pure `gpt-6.1-sol (medium)` (`70.21%`)** while cutting Frontier calls in half (`50.6%`) and reducing inference spend by **42%** (`$4.04` vs `$6.91/1k`), with **`+8.13pp`** routing lift over matched-pre-route-rate random routing (`50.6%` vs `52.85%` total Frontier calls). (It beats pure Frontier because `Arm 3a` solves standard queries with `0` SQLite timeouts instead of `gpt-6.1-sol`'s 51 timeouts, while `97.0%` of hard analytical queries bypass 4B directly to `gpt-6.1-sol`!)
2. **Domain-Prior Heuristics Beat Out-of-Distribution Supervised Routers**: Training a logistic router solely on `local_dev` (`486` short structured queries) under-triggered on conversational `sealed_minidev` queries (`45.2%` vs `97.0%` pre-route) and underperformed random on `sealed_test` (`-1.00pp`). Deploy transparent domain-prior complexity rules on day one, and only train a supervised router once production shadow logs span all real traffic regimes.
3. **Honest Generalization Caveat (Why Surface Heuristics Are a Day-1 Bridge, Not the Final State)**:
   - Most of `Arm 5b`'s `+8.13pp` lift on Mixed `75/25` comes from cleanly separating two distinct stylistic regimes (`sealed_test`: `14.9` avg words, `13.6%` multi-sentence vs `sealed_minidev`: `64.3` avg words, `89.0%` multi-sentence); *within* homogeneous `sealed_test`, lift over matched random is modest (`+0.88pp`, `19.8%` precision).
   - Surface heuristics carry four real production failure modes: (a) verbose but trivial Slack queries (false positives inflating API cost), (b) terse yet semantically complex finance queries like *"Q3 enterprise NDR"* (false negatives causing silent errors), (c) English-only lexical regexes breaking on multilingual traffic, and (d) static threshold drift if upstream UI prompts change.
   - **Production Evolution Path**: Pair Day-1 heuristics with a hard **pre-route budget cap** (e.g., max `35%` of traffic), then graduate to distribution-invariant **Fast-Tier Execution Disagreement** (`K = 2` batched `temp = 0.5` samples on `H100` executed in 2ms—escalating whenever the two result sets disagree, which is language-agnostic and immune to verbosity bias) plus an **in-distribution router** calibrated on `5%–10%` random shadow Frontier audits.

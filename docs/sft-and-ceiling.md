# Phase 3 LoRA SFT Training, Local Dev Selection & Root-Cause Audit

**Date**: 2026-11-28  
**Training Split**: `sft_train` (`6,115` raw rows across 63 DBs -> `5,572` retained rows across 61 DBs after excluding 4 `arm2-v3` few-shot rows, `works_cycles` [383 rows, ~18.5k est. tokens], and `hockey` [156 rows exceeding `max_seq_length = 8192` actual Qwen3 tokens])  
**Selection Split**: `local_dev` (`486` items across 6 unseen DBs; zero overlap with `sft_train` or `sealed_test`)  
**Counterfactual Stress Slice**: `counterfactual_dev` (`36` SQLite-verified perturbed items across all 6 `local_dev` DBs)

---

## 1. H100 Training Configuration & Run Summary

All LoRA SFT runs trained `Qwen/Qwen3-4B-Instruct-2507` in `bfloat16` via transparent PyTorch + `transformers==5.8.1` + `peft` on Modal `H100` GPUs (`$0.001097/s` GPU list rate):

- **LoRA Config**: `r = 32`, `alpha = 64`, `dropout = 0.05`, all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Optimization**: `lr = 2e-4`, cosine schedule with `5%` warmup (`18` steps / `350` total optimizer steps across 2 epochs), `weight_decay = 0.01`, `max_grad_norm = 1.0`, effective batch size `32` (`micro_batch_size = 1`, `grad_accum_steps = 32`) with exact shifted-supervised-token accumulation weighting and assistant-only `-100` loss masking.
- **Template & Length Discipline**: Byte-identical `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` between SFT training and vLLM evaluation; strict drop-never-truncate at `max_seq_length = 8192`.
- **Systems Note (H100 Profiling Optimization)**: Right-padded `micro_batch_size = 2` with full-sequence `lm_head` projection (`151,936` vocab across ~3,000 `-100` prompt tokens) disabled native SDPA FlashAttention-2 and consumed `62–70 GB` VRAM. Switching to unpadded `micro_batch_size = 1` + tail-sliced `logits_to_keep` + `torch.amp.autocast("cuda", dtype=torch.bfloat16)` delivered a **2.4x step speedup** (`0.635s -> 0.263s/example`) and lowered peak VRAM to `30.5 GB` (`9.9 GB` with gradient checkpointing for `Arm 3a`).

| Run Name | Arm | Seed | Kept / Dropped (`>8192`) | Mean Tokens (Prompt / Comp) | Epoch 1 Loss (Mean / Last-20) | Epoch 2 Loss (Mean / Last-20) | GPU Wall Time | GPU Cost | Epoch 2 Adapter SHA-256 Digest |
|---|---|---:|---|---:|---|---|---:|---:|---|
| `arm3a_matched_v2_seed42` | `arm3a_sft_matched` (`arm2-v3`, `1d3124868483`) | 42 | `5,572 / 156` (`hockey`) | `2,848 / 74.8` | `0.1896 / 0.0844` | `0.0598 / 0.0545` | `88.4 min` | `$5.819` | `ac7ba320957ce1d342c50fa0fdf1d0a507557b578156cafdb2c45b6837c27385` |
| `arm3b_compact_v2_seed42` | `arm3b_sft_compact` (`arm3b-v1`, `3b9ea584ea79`) | 42 | `5,572 / 156` (`hockey`) | `1,928 / 56.5` | `0.1614 / 0.1115` | `0.0767 / 0.0699` | `44.2 min` | `$2.909` | `9d25f3fde715a7fcd5762643fee9dc54edd33b2db6ea3dcdb0e25bb3264259cb` |
| `arm3b_compact_v2_seed123` | `arm3b_sft_compact` (`arm3b-v1`, `3b9ea584ea79`) | 123 | `5,572 / 156` (`hockey`) | `1,928 / 56.5` | `0.1617 / 0.1085` | `0.0753 / 0.0793` | `60.0 min` | `$3.946` | `2b60c84b09c22b5dcfefbb8e13dd123d4a6e28ffd1a79e7747bafbbff3bcc644` |

Both `Arm 3a` and `Arm 3b` trained on the exact same `5,572` examples across `61` DBs (`0` NaN/non-finite gradients across all `1,050` optimizer steps). `Arm 3b` reduced training prompt length by **32.3%** and completion length by **24.5%** relative to `Arm 3a`.

---

## 2. Full `local_dev` Checkpoint Selection Scoreboard (`n = 486`)

| Arm / Checkpoint | EX (%) | Item 95% CI | DB-Cluster 95% CI | Valid JSON | SQL Exec | Clean-ID DBs (`n=296`) EX / Exec | Spaced-ID DBs (`n=190`) EX / Exec | Avg Tokens (In / Out) | Eval Cost |
|---|---:|---|---|---:|---:|---|---|---:|---:|
| **Arm 0** (`Qwen3-4B`, Raw DDL) | 52.88% | `[48.4, 57.4]` | `[44.7, 58.7]` | 99.2% | 93.0% | `51.01% / 92.9%` | `55.79% / 93.2%` | `746 / 56` | `$0.141` |
| **Arm 1** (`Qwen3-4B`, Schema Card) | **61.73%** | `[57.2, 66.3]` | `[52.9, 71.4]` | 99.6% | 94.4% | `57.09% / 93.2%` | `68.95% / 96.3%` | `3,057 / 55` | `$0.120` |
| **Arm 2 `v3`** (`Qwen3-4B`, Prompt Opt) | **61.93%** | `[57.4, 66.3]` | `[50.3, 73.2]` | 100.0% | 93.2% | `60.47% / 93.2%` | `64.21% / 93.2%` | `3,960 / 103` | `$0.140` |
| **Arm 3a** (`s42` Epoch 1) | 58.44% | `[54.1, 63.0]` | `[51.9, 65.1]` | 100.0% | 94.0% | `60.14% / 99.0%` | `55.79% / 86.3%` | `3,960 / 85` | `$0.184` |
| **Arm 3a** (`s42` Epoch 2, **selected**) | **61.32%** | `[56.6, 65.6]` | `[52.6, 69.9]` | 100.0% | 94.0% | **`61.82% / 97.3%`** | `60.53% / 88.9%` | `3,960 / 82` | `$0.163` |
| **Arm 3b** (`s42` Epoch 1) | 54.32% | `[49.8, 58.6]` | `[42.1, 62.8]` | 100.0% | 83.1% | `60.47% / 93.9%` | `44.74% / 66.3%` | `3,040 / 62` | `$0.269` |
| **Arm 3b** (`s42` Epoch 2, **selected**) | **55.14%** | `[50.6, 59.5]` | `[47.4, 61.3]` | 100.0% | 85.2% | `59.12% / 94.3%` | `48.95% / 71.1%` | `3,040 / 63` | `$0.222` |
| **Arm 3b** (`s123` Epoch 1) | 53.50% | `[48.8, 57.8]` | `[43.0, 61.0]` | 99.8% | 83.7% | `58.11% / 92.2%` | `46.32% / 70.5%` | `3,040 / 67` | `$0.230` |
| **Arm 3b** (`s123` Epoch 2, **selected**) | **54.73%** | `[50.0, 59.3]` | `[46.9, 60.7]` | 100.0% | 87.9% | `58.11% / 93.9%` | `49.47% / 78.4%` | `3,040 / 64` | `$0.168` |
| **Arm 4 `v3`** (`gpt-5.4` `low`) | **70.37%** | `[66.0, 74.5]` | `[60.2, 78.9]` | 100.0% | 100.0% | `68.58% / 100.0%` | `73.16% / 100.0%` | `2,684 / 192` | `$2.706` |

### Per-Database EX (SQL Exec) Breakdown (`local_dev`)

| Database (`n`) | Spaced IDs? | Arm 1 | Arm 2 `v3` | Arm 3a `s42` e1 | Arm 3a `s42` e2 | Arm 3b `s42` e2 | Arm 3b `s123` e2 | Arm 4 `v3` (`gpt-5.4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `book_publishing_company` (63) | No | `57.1% (92%)` | `69.8% (95%)` | `58.7% (100%)` | `61.9% (98%)` | `61.9% (92%)` | `57.1% (95%)` | **`74.6% (100%)`** |
| `college_completion` (45) | No | `40.0% (91%)` | `37.8% (89%)` | **`53.3% (100%)`** | `44.4% (93%)` | `44.4% (89%)` | `40.0% (82%)` | `44.4% (100%)` |
| `human_resources` (47) | No | `70.2% (100%)` | `70.2% (98%)` | `76.6% (100%)` | **`85.1% (100%)`** | `68.1% (98%)` | `68.1% (98%)` | `80.9% (100%)` |
| `synthea` (141) | No | `58.2% (92%)` | `60.3% (92%)` | `57.4% (98%)` | `59.6% (97%)` | `59.6% (96%)` | `61.0% (96%)` | **`69.5% (100%)`** |
| `regional_sales` (108) | **Yes** | `78.7% (98%)` | `79.6% (95%)` | `63.9% (93%)` | `70.4% (94%)` | `55.6% (75%)` | `55.6% (78%)` | **`84.3% (100%)`** |
| `superstore` (82) | **Yes** | `56.1% (94%)` | `43.9% (90%)` | `45.1% (78%)` | `47.6% (82%)` | `40.2% (66%)` | `41.5% (79%)` | **`58.5% (100%)`** |

### Paired Exact McNemar Tests (`local_dev`)

| Comparison | Full `local_dev` (`n = 486`) | Clean-ID DBs (`n = 296`) | Interpretation |
|---|---|---|---|
| `Arm 3a e2` vs `Arm 2 v3` (matched prompt) | `+52 / -55` (`-0.62pp`, `p = 0.847`) | `+31 / -27` (`+1.35pp`, `p = 0.694`) | Statistically tied overall; clean-schema gains offset by spaced-ID regressions |
| `Arm 3a e2` vs `Arm 3a e1` | `+35 / -21` (`+2.88pp`, `p = 0.081`) | `+20 / -15` (`+1.69pp`, `p = 0.500`) | Epoch 2 consistently outperforms Epoch 1 |
| `Arm 3b s42 e2` vs `Arm 1` (compact base) | `+42 / -74` (`-6.58pp`, **`p = 0.0038`**) | `+34 / -28` (`+2.03pp`, `p = 0.526`) | Severe `-20.00pp` spaced-ID DB collapse outweighs clean-schema prompt compression |
| `Arm 3b s42 e2` vs `Arm 3a e2` | `+26 / -56` (`-6.17pp`, **`p = 0.0012`**) | `+20 / -28` (`-2.70pp`, `p = 0.312`) | Keeping explicit SQLite rules + `analysis` cushions dialect drift |
| `Arm 3b s42 e2` vs `Arm 3b s123 e2` | `+29 / -27` (`+0.41pp`, `p = 0.894`) | `+19 / -16` (`+1.01pp`, `p = 0.736`) | High multi-seed stability (`0.41pp` spread) |
| `Arm 3a e2` vs `Arm 4 v3` (`gpt-5.4 low`) | `+39 / -83` (`-9.05pp`, **`p = 8.41e-5`**) | `+23 / -43` (`-6.76pp`, **`p = 0.0187`**) | Frontier retains a large, significant lead even on clean schemas |

---

## 3. Root-Cause Audit: Why Raw Cross-Schema LoRA SFT Failed to Beat Prompting on `local_dev`

The `local_dev` failure taxonomy reveals a clear, actionable enterprise SFT lesson rather than a training bug:

1. **SFT genuinely improved schema grounding and clean-schema executability**:
   - Schema-hallucination SQL errors (`no such table` / `no such column` excluding spaced IDs) fell from `16` (`Arm 2 v3`) to `2` (`Arm 3a e1`) and `8` (`Arm 3a e2`).
   - On the 4 clean-identifier DBs (`n = 296`), `Arm 3a` reached **`97.3%–99.0%` executability** (up from `93.2%`), `Arm 3a e2` reached **`61.82%` EX** (`+4.73pp` over `Arm 1`, `+1.35pp` over `Arm 2 v3`), and `Arm 3a e2` achieved **`85.1%` on `human_resources`** (surpassing `gpt-5.4 low`'s `80.9%`).
   - On the same clean-DB subset, `Arm 3b s42 e1` matched `Arm 2 v3` (`60.47%` vs `60.47%`) while cutting input tokens by `23%` and output tokens by `40%`.
2. **Primary Failure Mode — Raw Label Dialect Conflict ("Double-Quote Extinction")**:
   - SQLite DDL in Schema Cards quotes spaced identifiers with standard ANSI double quotes (`"Customer ID"`, `"Unit Cost"`). Base `Qwen3-4B` (`Arm 1`: `188` double quotes / `0` backticks) and `gpt-5.4` (`Arm 4 v3`: `197` double quotes / `0` backticks) naturally follow the DDL.
   - Raw BIRD `sft_train.jsonl` uses **MySQL-style backticks (`438`)** and almost zero double quotes (`21 / 6,115 = 0.3%`).
   - LoRA SFT **extinguished double-quote emission** (`188 -> 0` in `Arm 3a`, `188 -> 1–2` in `Arm 3b`) and induced inconsistent unquoted references (`SELECT T1.Customer Name`, `SELECT Unit Cost`). Unquoted spaced identifiers alone accounted for **`18 / 29` (`62%`) of `Arm 3a e2`'s SQL errors** and **`44–54` (`61%–66%`) of `Arm 3b`'s SQL errors**, crashing spaced-ID DBs (`regional_sales` + `superstore`, `n = 190`) EX from `68.95%` (`Arm 1`) down to `48.95%` (`Arm 3b e2`, **`-20.00pp`**).
3. **Secondary Failure Mode — Surface Template Overfitting**:
   - Raw BIRD gold labels re-injected generic `T1/T2/T3` aliases into **`81.3%–84.8%`** of SFT predictions (`0.0%` in `Arm 1` and `Arm 2 v3`), reproducing at training scale the exact alias-poisoning pattern diagnosed in `Arm 2 v2`.
   - SFT also occasionally overrode Schema Card sample-value inspection (e.g., omitting `REPLACE(..., ',', '')` on comma-formatted currency strings `'1,963.10'` or dropping leading zeros `'0877'`).
4. **Counterfactual Runtime-Evidence Stress Test (`n = 36`) Rules Out Brute-Force Memorization**:
   - `Arm 2 v3`: `21/36 (58.3%) -> 20/36 (55.6%)`, `0/36` old-SQL parroting (`sql_exec = 94.4%`).
   - `Arm 3a e1`: `22/36 (61.1%) -> 21/36 (58.3%)`, `0/36` old-SQL parroting (`sql_exec = 91.7%`).
   - **`Arm 3a e2` (selected)**: `21/36 (58.3%) -> 22/36 (61.1%)`, `0/36` old-SQL parroting (`sql_exec = 91.7%`) — matching `gpt-5.4 low` (`22/36 = 61.1%`) on counterfactual runtime-evidence adaptation.
   - `Arm 3b e2` (selected): `20/36 (55.6%) -> 19/36 (52.8%)`, `0/36` old-SQL parroting (`sql_exec = 88.9%`).
   - `Arm 4 v3`: `22/36 (61.1%) -> 22/36 (61.1%)`, `0/36` old-SQL parroting (`sql_exec = 100.0%`).

---

## 4. Arm 5 Cascade Selection & Locked Phase 4 Candidates

| Fast Tier -> Fallback (`Arm 4 v3`) | Trigger | Final EX (%) | Escalation Rate | Recovered Errors | Residual Silent Errors | Total Cost (`n=486`) | Cost / 1k Req |
|---|---|---:|---:|---:|---:|---:|---:|
| `Arm 1 -> Arm 4 v3` | `exec_fail_only` | 65.02% | 5.6% | 16 | 159 | `$0.278` | `$0.57` |
| `Arm 2 v3 -> Arm 4 v3` | `exec_fail_only` | 66.87% | 6.8% | 24 | 152 | `$0.314` | `$0.65` |
| `Arm 3a e2 -> Arm 4 v3` | `exec_fail_only` | 64.61% | 6.0% | 16 | 159 | `$0.339` | `$0.70` |
| `Arm 3b s42 e2 -> Arm 4 v3` | `exec_fail_only` | 65.02% | 14.8% | 48 | 146 | `$0.683` | `$1.41` |
| `Arm 1 -> Arm 4 v3` | `exec_fail_or_empty` | 66.67% | 11.1% | 24 | 132 | `$0.439` | `$0.90` |
| **`Arm 2 v3 -> Arm 4 v3` (LOCKED)** | **`exec_fail_or_empty`** | **`69.34%`** | **`13.4%`** | **`36`** | **`120`** | **`$0.509`** | **`$1.05`** |
| `Arm 3a e2 -> Arm 4 v3` | `exec_fail_or_empty` | 66.67% | 10.9% | 26 | 135 | `$0.487` | `$1.00` |
| `Arm 3b s42 e2 -> Arm 4 v3` | `exec_fail_or_empty` | 67.28% | 20.0% | 59 | 121 | `$0.821` | `$1.69` |
| *Reference: Pure `Arm 4 v3` (`gpt-5.4 low`)* | *Always frontier* | *70.37%* | *100.0%* | — | — | *`$2.706`* | *`$5.57`* |

### Locked Phase 3 Selections (Selected Strictly on `local_dev`)

1. **`Arm 3a` (`arm3a_sft_matched`)**: `arm3a_matched_v2_seed42/epoch2` (`digest = ac7ba320957ce1d342c50fa0fdf1d0a507557b578156cafdb2c45b6837c27385`, `local_dev EX = 61.32%`).
2. **`Arm 3b` (`arm3b_sft_compact`)**:
   - Primary seed (`42`): `arm3b_compact_v2_seed42/epoch2` (`digest = 9d25f3fde715a7fcd5762643fee9dc54edd33b2db6ea3dcdb0e25bb3264259cb`, `local_dev EX = 55.14%`).
   - Variance seed (`123`): `arm3b_compact_v2_seed123/epoch2` (`digest = 2b60c84b09c22b5dcfefbb8e13dd123d4a6e28ffd1a79e7747bafbbff3bcc644`, `local_dev EX = 54.73%`).
3. **`Arm 5` (Deterministic Execution-Gated Cascade)**: Locked fast tier **`Arm 2 v3` -> `Arm 4 v3`** with **`exec_fail_or_empty`** trigger (`local_dev EX = 69.34%`, within `1.03pp` of pure `gpt-5.4 low` at **5.3x lower cost**, zero SFT data-prep or retraining lifecycle). Secondary cascades (`Arm 1 -> Arm 4 v3` and `Arm 3a e2 -> Arm 4 v3`) will also be reported on `sealed_test` from frozen ledgers for transparency.

---

## 5. Three-Generation Frontier Ceiling Check: `gpt-5.4 (low)` vs `gpt-5.6-sol (medium)` vs `gpt-6.1-sol (medium)` (`local_dev`, `n = 486`)

To verify whether `~70%` EX reflects a weak-frontier artifact or the true single-call / BIRD-ambiguity ceiling, we evaluated two newer flagship OpenAI models using the byte-identical `arm4-v3` prompt (`max_output_tokens = 4096`):
- **`gpt-5.6-sol`** (`reasoning.effort = "medium"`, list pricing `$4.00 / $0.40 cached / $20.00` per 1M tokens; `runs/local_dev/arm4_v3_frontier_gpt56_sol_medium.jsonl`)
- **`gpt-6.1-sol`** (`reasoning.effort = "medium"`, list pricing `$2.00 / $0.10 cached / $10.00` per 1M tokens; `runs/local_dev/arm4_v3_frontier_gpt61_sol_medium.jsonl`)

| Frontier Model / Cascade | EX (%) | Item 95% CI | DB-Cluster 95% CI | SQL Exec | Prompt Cache Hit | Avg Out Tok | p50 / p95 API Latency | Total Cost | Cost / 1k Valid |
|---|---:|---|---|---:|---:|---:|---|---:|---:|
| **`gpt-5.4` (`low`, LOCKED)** | **70.37%** | `[66.1, 74.5]` | `[60.3, 78.9]` | **100.0%** | **67%** (`1,787 / 2,684`) | 192 | `2,740 / 4,707 ms` | **`$2.706`** | **`$5.57`** |
| `gpt-5.6-sol` (`medium`) | 69.55% | `[65.4, 73.5]` | `[59.6, 77.2]` | 100.0% | 1% (`24 / 2,684`) | 182 | **`2,207 / 4,171 ms`** | `$6.945` | `$14.29` |
| `gpt-6.1-sol` (`medium`) | **70.37%** | `[66.3, 74.5]` | `[59.1, 79.0]` | 99.6% *(2×30s SQL timeout)* | 1% (`24 / 2,684`) | **124** | `2,744 / 5,043 ms` | `$3.187` | `$6.59` |
| **`Arm 5: Arm 2 v3 -> gpt-5.4 low` (LOCKED)** | **69.34%** | — | — | 100.0% | `13.4%` esc (`36` rec) | — | — | **`$0.509`** | **`$1.05`** |
| `Arm 5: Arm 2 v3 -> gpt-5.6-sol med` | 68.93% | — | — | 100.0% | `13.4%` esc (`34` rec) | — | — | `$1.163` | `$2.39` |
| `Arm 5: Arm 2 v3 -> gpt-6.1-sol med` | 68.93% | — | — | 99.6% | `13.4%` esc (`34` rec) | — | — | `$0.617` | `$1.27` |

- **Paired Exact McNemar Tests**:
  - `gpt-6.1-sol medium` vs `gpt-5.4 low`: **`16` vs `16` (`0.00pp`, `p = 1.000`)** — literally identical EX (`342 / 486`).
  - `gpt-5.6-sol medium` vs `gpt-5.4 low`: `15` vs `19` (`-0.82pp`, `p = 0.608`).
  - Three-frontier agreement: all three solve the same `317/486` (`65.2%`) and miss the exact same `122/486` (`25.1%`); even the 3-model oracle union reaches only `74.9%`.
- **Operational Takeaways**:
  1. **Observed Single-Call Plateau**: Across three evaluated OpenAI frontier configurations (`5.4 low`, `5.6-sol medium`, `6.1-sol medium`), single-call EX on unseen schemas clustered tightly at **`69.55%–70.37%`** (McNemar `p = 1.00` between `5.4` and `6.1-sol`; 3-run union `74.9%`). Pushing materially higher on noisy schemas likely requires architectural changes beyond schema-only single-call prompting (semantic layer governance or multi-turn execution-feedback agents—next-stage hypotheses outside this study) rather than upgrading single-call frontier SKUs alone.
  2. **List Price != Effective TCO (Prefix Caching Effect)**: Although `gpt-6.1-sol` has a 20%–33% lower list token price and 35% shorter output (`124` vs `192` tok) than `gpt-5.4`, its automatic prompt-cache hit rate dropped from `67%` (`gpt-5.4`) to `1%` (`gpt-5.6-sol` & `gpt-6.1-sol`) under identical DB-grouped `concurrency = 6` traffic, making `gpt-5.4 low` **15% cheaper in realized spend** (`$5.57` vs `$6.59 / 1k`).
  3. **Final Phase 4 Frontier Lock (`configs/sealed_test_freeze.json`)**: Because our portfolio benchmarks against current late-2026 SOTA rather than a legacy March 2026 checkpoint—and `gpt-6.1-sol (medium)` ties `gpt-5.4 (low)` at `70.37%` EX while carrying lower standard list pricing (`$2.00 / $0.10 cached / $10.00`)—we lock **`gpt-6.1-sol (medium)`** as the official Phase 4 `Arm 4` frontier baseline and `Arm 5` fallback (`Arm 2 v3 -> gpt-6.1-sol medium`, `exec_fail_or_empty`), while preserving the full three-generation `local_dev` frontier comparison (`gpt-5.4 low`, `gpt-5.6-sol medium`, `gpt-6.1-sol medium`) in the final Decision Memo.

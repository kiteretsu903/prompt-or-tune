# Engineering decisions

This note collects the seven trade-offs that shaped the BIRD-SQL benchmark, training stack, routing design, and hardware interpretation.

## 1. Moving from closed classification to BIRD-SQL

In my earlier BANKING77 study (77 fixed banking intents, 770-query selection panel trained on identical labels), a local `MiniLM` encoder reached `92.6%` accuracy in `~3 ms` on CPU, ahead of `Qwen3-4B` LoRA at `87.9%`. That closed the case for generative LLMs on fixed-taxonomy intent routing.

To test a problem where prompting, small-model SFT, frontier APIs, and routing compete, I needed three properties together: a single model call per request, deterministic scoring with no LLM-as-a-Judge, and unseen test structures where retrieval fails. Multi-turn agent suites such as AppWorld confound single-call trade-offs, and free-text QA benchmarks such as Doc2Dial rely on fuzzy lexical metrics or model judges. BIRD-SQL in SQLite met all three constraints, and TF-IDF retrieval dropped to `0.00%` EX on unseen schemas.

## 2. Database-disjoint splits and format-parity Schema Cards

In `configs/splits_manifest.json`, the three main splits (`sft_train`: 63 DBs, `6,115` rows; `local_dev`: 6 DBs, `486` rows; and `sealed_test`: 11 DBs, `1,534` rows) are strictly database-disjoint, with zero database overlap and zero exact normalized question overlap. The secondary hard-mode stress split (`sealed_minidev`: `500` rows, 92% challenging) intentionally shares those same 11 unseen `sealed_test` databases (with only 13 exact question matches to `sealed_test`) to measure workload-regime shift on identical unseen schemas. A cross-database table and column Jaccard audit also caught one near-duplicate pair inside BIRD train (`law_episode` and `simpson_episodes`, Jaccard `0.868`), so both stayed in `sft_train`.

BIRD's Hugging Face training mirror omits `database_description/*.csv`, while `train_column_meaning.json` exists only for `train` and not for `dev`. I left out `train`-only descriptions and built one canonical Schema Card for every split: exact SQLite `CREATE TABLE` DDL, primary and foreign keys, and up to 3 deterministic distinct non-null sample values per column (truncated to 40 characters). That keeps train, dev, and test inputs strictly identical and matches typical production databases that expose DDL and sample rows without hand-maintained data dictionaries.

## 3. Single-run frozen evaluation and variance accounting

Every `Qwen3-4B` evaluation (`Arm 0` through `Arm 3b`, plus warm latency probes) runs with greedy decoding (`temperature = 0`, `seed = 42`), so repeating identical passes changes almost nothing. For `gpt-6.1-sol` (`medium`), evaluating across `1,534` unseen queries keeps single-run backend jitter well below the measured step differences (`+3.98pp`, `+5.61pp`, and `+73pp` on `sealed_minidev`).

Training randomness matters more than repeating greedy inference, so I calibrated training variance by running `Arm 3b` across two independent seeds (`42` and `123`), observing a `0.41pp` spread on `local_dev` (`p = 0.89`) and `1.11pp` on `sealed_test` (`p = 0.22`). (`Arm 3a` and `Arm 4` are single runs.) The largest uncertainty in Text-to-SQL is database-to-database variation (`6` to `8pp` across schemas), which repeating the same 1,534 prompts three times cannot shrink. Controlling it calls for a large 11-database confirmation set, paired exact McNemar tests, and both item-level and DB-cluster 95% bootstrap confidence intervals.

## 4. Fixing prompt confounds before locking Phase 4

Two `local_dev` findings changed prompt design before any sealed test ran. First, using raw BIRD `sft_train` examples verbatim in `Arm 2 v2` introduced generic `T1/T2/T3` table aliases into `336/486` `Qwen3-4B` predictions (up from `0/486` in `Arm 1`), causing `68%` (`28/41`) of `Arm 2 v2`'s execution errors via alias swaps. Rewriting the 4 few-shots with descriptive aliases (`Arm 2 v3`) returned `T1/T2` usage to `0/486`.

Second, auditing `gpt-5.4` (`low`) on `local_dev` showed `52/173` misses came from two output conventions (`first || ' ' || last` vs. `first, last`; tie-preserving `MAX` vs. `ORDER BY ... LIMIT 1`). Adding two explicit sentences raised `Arm 4` by `+5.97pp` to `70.37%`. A prompt-parity ablation confirmed that handing `gpt-5.4` the 4-shot `arm2-v3` prompt scored lower (`69.34%`) and ran slower (`+24%` p50, `+49%` p95), so `Arm 4 v3` stayed concise and zero-shot.

## 5. H100 LoRA systems tuning and keeping raw SFT results honest

Early padded `micro_batch_size = 2` runs on Modal `H100` disabled native SDPA FlashAttention-2 and projected full `151,936`-vocabulary logits across ~3,000 masked `-100` prompt tokens, consuming `62` to `70 GB` of VRAM at `0.635s/example`. Switching to unpadded `micro_batch_size = 1`, `grad_accum_steps = 32`, tail-sliced `logits_to_keep`, and `torch.amp.autocast("cuda", dtype=torch.bfloat16)` sped training up `2.4x` (`0.263s/example`), lowered peak VRAM to `9.9` to `30.5 GB`, and kept all three 2-epoch runs to `$12.67` total (`$5.82` for `Arm 3a`, `$2.91` and `$3.95` for `Arm 3b`). Both arms trained on the exact same `5,572` rows across 61 DBs after dropping the 4 few-shots, `works_cycles` (383 rows), and `hockey` (156 rows over `8,192` tokens) with zero truncation.

On `local_dev`, raw BIRD training labels (438 MySQL backticks vs. 21 SQLite double quotes) wiped out `Qwen3-4B`'s SQLite double-quoting (`188 -> 0`) and dropped `Arm 3b` by `20.00pp` on spaced-identifier databases (`regional_sales` and `superstore`, `n = 190`). Instead of rewriting targets mid-experiment to chase dev numbers, I kept the pre-registered checkpoints and documented the dialect trap. On `sealed_test`, `Arm 3a` still delivered `+3.98pp` pure causal lift (`p = 0.00036`) at `1,534/1,534` identical per-item `prompt_hash`, `0` timeouts, and `0/36` old-SQL parroting on `counterfactual_dev`. In production, normalize training SQL quoting and aliases to match target DDL before fine-tuning.

## 6. Why GPU bandwidth flipped `L4` vs. `H100` and when to quantize

Online `vllm serve` HTTP streaming probes ran in `bf16` to match training precision and isolate serving latency from quantization accuracy changes. Because decoding `~8 GB` of `bf16` weights is memory-bandwidth-bound, Modal `L4` (`300 GB/s` GDDR6, `$0.80/hr`) served `Arm 3a` at `3.08s` p50 (slower than OpenAI `gpt-6.1-sol` at `2.72s`) and `$0.744/1k` in mean active compute. Modal `H100` (`3.35 TB/s` HBM3, `$3.95/hr`, 11x bandwidth at 4.9x hourly cost) served `Arm 3a` at `500 ms` p50 (`24` to `30 ms` TTFT) and `$0.600/1k` (`19.4%` cheaper per serverless request, and `39.6%` cheaper on `Arm 2 v3`).

Two production caveats apply. First, online `vllm serve --max-model-len 8192` rejected `5` to `6` of `55` probe requests on `european_football_2` (199 columns, `~6,200+` prompt tokens plus `max_tokens = 2048`) with HTTP 400 (plus `1` connection error on `financial` in 49-item runs); production servers should set `--max-model-len 16384` or cap `max_tokens` dynamically. Second, do not rent an idle 24/7 `H100` (`$2,883.50/mo`) for low traffic; use serverless billing at low volume, or quantize `Qwen3-4B` to FP8 or AWQ INT4 before deploying on smaller GPUs such as `L4` or `L40S`.

## 7. Retrospective `Arm 5b` routing and the `K = 2` evolution path

Phase 4 froze `Arm 5` as a post-execution-only cascade (`Arm 2 v3 -> gpt-6.1-sol`, `exec_fail_or_empty`, selected on `local_dev` where `Arm 2 v3` led `Arm 3a` under both `gpt-5.4` [`69.34%` vs. `66.67%`] and `gpt-6.1-sol` [`68.93%` vs. `66.87%`]). On `sealed_test`, `Arm 5` worked well (`63.75%` zero-SFT, `66.36%` SFT with `3` final timeouts vs. `51` for pure Frontier). On `sealed_minidev` (92% challenging), 4B models stayed `79%` to `85%` executable while producing `328` to `359` silent semantic errors, trapping `Arm 5` at `24.0%` to `29.6%`.

After Phase 4, I ran a retrospective zero-leakage dual-gate study (`Arm 5b`, `src/bird_eval/router.py`) using only `(question, evidence, SchemaCard)` before generation. Transparent additive complexity rules (`+2` for `>=25` words or `>=2` sentences, plus `+1` each for empty evidence, analytical phrasing, `<0.15` schema lexical overlap, or `>=100` columns) recovered `sealed_minidev` to `80.60%` and reached `70.55%` on Mixed `75/25` (`$4.04/1k`, `+8.13pp` over matched-pre-route-rate random while using fewer total Frontier calls: `50.6%` vs. `52.9%`), while a `local_dev`-trained logistic classifier fell behind (`62.14%`).

Because most of that mixed gain comes from separating coarse query styles (`+0.88pp` lift within `sealed_test` alone) and surface lexical features break on verbose trivial queries, terse finance metrics, and non-English traffic, treat surface rules as a budget-capped Day-1 bridge. The production next step is language-agnostic `K = 2` fast-tier execution-disagreement gating (sample two SQL queries in parallel on a prefix-cached `H100`, run both in SQLite in `~2 ms`, and escalate whenever the result sets disagree) combined with an in-distribution router fit on random Frontier shadow audits.

# Third-party datasets, models, and services

Original code, configuration manifests, and analysis prose in this repository are licensed under the MIT License (see [LICENSE](LICENSE)). Full third-party datasets, SQLite databases, and pretrained model weights are not redistributed here, except for the small BIRD-derived excerpts documented below.

## Datasets and embedded excerpts

- **BIRD-SQL (`bird23-train-filtered`, `dev_20240627`, `bird_mini_dev`)**: Published by the BIRD-Bench authors under **CC BY-SA 4.0** ([CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/); [bird-bench.github.io](https://bird-bench.github.io/); [birdsql/bird23-train-filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered); Li et al., NeurIPS 2023). Individual underlying databases retain their original upstream licenses.
- **BIRD-derived excerpts included in this repository (subject to CC BY-SA 4.0)**:
  - `src/bird_eval/prompts.py` (`_FEW_SHOTS`, 4 training-bank examples: `bird_train_00027`, `bird_train_00086`, `bird_train_00289`, and `bird_train_01012` from `birdsql/bird23-train-filtered`). Modifications: generic `T1`/`T2` table aliases in the SQL examples were normalized to descriptive aliases (`c`, `p`, `l`, `u`, etc.), and concise `analysis` strings were added to match the `arm2-v3` JSON contract.
  - `docs/tco-and-errors.md` (short question and SQL excerpts quoted in the 8 error-analysis cases for academic/technical commentary).
  - These BIRD-derived excerpts remain subject to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and are excluded from the root MIT license grant.
- **BANKING77** *(referenced only via prior Case 0 summary statistics)*: Published by PolyAI under **CC BY 4.0**.

## Models and compute platforms

- **`Qwen/Qwen3-4B-Instruct-2507`**: Published by the Qwen team under the **Apache 2.0** license.
- **OpenAI API (`gpt-5.4`, `gpt-5.6-sol`, `gpt-6.1-sol`)**: Accessed via the OpenAI Responses API under OpenAI's service terms. No frontier outputs were used to train or distill small models.
- **Modal**: Used for `H100` LoRA fine-tuning, `H100` vLLM batch evaluation, and warm `L4`/`H100` HTTP streaming latency probes.

## Literature referenced

- Wretblad, N., Riseby, F. G., Biswas, R., Ahmadi, A., and Holmström, O. (2024). *Understanding the Effects of Noise in Text-to-SQL: An Examination of the BIRD-Bench Benchmark.* ACL Anthology.
- Jin et al. (2026). BIRD Mini-Dev annotation quality audit (VLDB 2026).

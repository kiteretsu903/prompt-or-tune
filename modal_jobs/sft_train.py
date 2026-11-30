"""Explicit bf16 LoRA training on Modal H100; all GPU libraries are runtime imports."""

import argparse
import hashlib
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import modal

from bird_eval.runner_common import load_items
from bird_eval.schema_card import SchemaCard, load_schema_cards
from bird_eval.sft_data import (
    SFT_ARMS,
    build_sft_examples,
    encode_sft_dataset,
    validate_train_jsonl_path,
    validate_train_split_isolation,
)

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
H100_RATE_USD_PER_S = 0.001097
ADAPTER_ROOT = Path("/adapters")
TRAIN_MANIFEST = Path("/app/configs/splits_manifest.json")
app = modal.App("bird-sql-sft-train")
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("torch", "transformers==5.8.1", "peft>=0.15.0", "accelerate>=1.4.0",
                    "huggingface-hub", "safetensors", "pydantic>=2.9.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("bird_eval")
    # The remote guard must validate against the same frozen manifest as local runs.
    .add_local_file("configs/splits_manifest.json", str(TRAIN_MANIFEST))
)
volumes = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/adapters": modal.Volume.from_name("bird-adapters", create_if_missing=True),
}


def _safe_run_name(run_name):
    if not run_name or run_name in {".", ".."} or any(c in run_name for c in "/\\\0"):
        raise ValueError("run_name must be a safe single path component")


def compute_adapter_digest(adapter_dir: Path) -> str:
    adapter_dir = Path(adapter_dir)
    files = sorted((p for p in adapter_dir.rglob("adapter_*") if p.is_file()),
                   key=lambda p: p.relative_to(adapter_dir).as_posix())
    if not files:
        raise ValueError(f"No adapter_* files found in {adapter_dir}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(adapter_dir).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def collate_sft_batch(batch: list[dict], pad_token_id: int) -> dict:
    if not batch:
        raise ValueError("Cannot collate an empty micro-batch")
    width = max(len(row["input_ids"]) for row in batch)
    output = {key: [] for key in ("input_ids", "attention_mask", "labels")}
    for row in batch:
        length = len(row["input_ids"])
        if not length or len(row["labels"]) != length or len(row["attention_mask"]) != length:
            raise ValueError("Micro-batch token, label, and mask lengths must agree and be non-empty")
        for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100)):
            output[key].append(list(row[key]) + [pad] * (width - length))
    return output


def _write_summary(output_root, summary):
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def count_supervised_tokens(batch: dict) -> int:
    """Count targets that contribute to shifted causal LM cross-entropy."""
    return sum(1 for labels in batch["labels"] for token in labels[1:] if token != -100)


def compute_causal_lm_loss(model, batch, torch_mod):
    """Skip redundant masks and project only the causal completion tail when safe."""
    has_padding = any(tok == 0 for row in batch["attention_mask"] for tok in row)
    input_ids = torch_mod.tensor(batch["input_ids"], dtype=torch_mod.long, device=model.device)
    labels = torch_mod.tensor(batch["labels"], dtype=torch_mod.long, device=model.device)
    model_kwargs = {"input_ids": input_ids}
    if has_padding:
        model_kwargs["attention_mask"] = torch_mod.tensor(
            batch["attention_mask"], dtype=torch_mod.long, device=model.device)
    autocast_context = (
        torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16)
        if str(getattr(model, "device", "")).startswith("cuda")
        and hasattr(torch_mod, "amp") and hasattr(torch_mod.amp, "autocast")
        else nullcontext()
    )
    if not has_padding and len(batch["labels"]) == 1:
        row = batch["labels"][0]
        first_supervised = next((i for i, tok in enumerate(row) if tok != -100), len(row))
        if 0 < first_supervised < len(row) and all(tok != -100 for tok in row[first_supervised:]):
            keep = len(row) - first_supervised + 1
            with autocast_context:
                logits = model(**model_kwargs, logits_to_keep=keep).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, first_supervised:].contiguous()
            return torch_mod.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)).float(),
                shift_labels.reshape(-1), ignore_index=-100)
    with autocast_context:
        return model(**model_kwargs, labels=labels).loss


def train_lora_local(
    train_rows: list[dict], cards: dict[str, SchemaCard], model, tokenizer,
    output_root: Path, arm: str, *,
    manifest_path: Path | None = Path("configs/splits_manifest.json"),
    seed: int = 42, epochs: int = 2, max_examples: int | None = None,
    learning_rate: float = 2e-4, weight_decay: float = .01, warmup_ratio: float = .05,
    lr_scheduler: str = "cosine", micro_batch_size: int = 1, grad_accum_steps: int = 32,
    gradient_checkpointing: bool = True,
    max_grad_norm: float = 1.0, max_seq_length: int = 8192, exclude_db_ids: set[str] | None = None,
    optimizer=None, scheduler=None, step_fn=None, clip_fn=None,
    on_epoch_saved=None, log_every_steps: int = 20,
) -> dict:
    """Train explicitly; injected step_fn(batch, weight) returns the unscaled loss.

    A step hook performs its own backward pass with loss * weight. The runtime
    path below does exactly that with torch. Other hooks implement the same
    optimizer, scheduler, and clipping boundaries without requiring local torch.
    """
    if min(epochs, micro_batch_size, grad_accum_steps, max_seq_length, log_every_steps) < 1:
        raise ValueError("Epochs, batch sizes, and maximum length must be positive")
    if lr_scheduler != "cosine":
        raise ValueError("Only the cosine warmup scheduler is supported")
    if step_fn is not None and any(h is None for h in (optimizer, scheduler, clip_fn)):
        raise ValueError("An injected step requires optimizer, scheduler, and clip hooks")
    random.seed(seed)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define a pad token or EOS token ID")
    examples, data_stats = build_sft_examples(
        train_rows, cards, arm, manifest_path=manifest_path, max_examples=max_examples,
        seed=seed, exclude_db_ids=exclude_db_ids,
    )
    encoded, token_stats = encode_sft_dataset(examples, tokenizer, max_seq_length=max_seq_length)
    if any(not any(label != -100 for label in e["labels"]) for e in encoded):
        raise ValueError("Every kept SFT example must contain unmasked assistant tokens")
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False
    micro_batches_per_epoch = math.ceil(len(encoded) / micro_batch_size)
    steps_per_epoch = math.ceil(micro_batches_per_epoch / grad_accum_steps)
    total_steps = epochs * steps_per_epoch
    warmup_steps = math.ceil(total_steps * warmup_ratio)
    if step_fn is None:
        import torch
        from transformers import get_cosine_schedule_with_warmup

        if hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        parameters = [p for p in model.parameters() if p.requires_grad]
        if optimizer is None:
            optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
        if scheduler is None:
            scheduler = get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        if clip_fn is None:
            def clip_fn(norm):
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, norm, error_if_nonfinite=True)
                if not math.isfinite(float(grad_norm)):
                    raise ValueError(f"Non-finite gradient norm: {grad_norm}")
                return grad_norm

        def step_fn(batch, weight):
            loss = compute_causal_lm_loss(model, batch, torch)
            raw_loss = float(loss.detach().item())
            if not math.isfinite(raw_loss):
                raise ValueError(f"Non-finite training loss: {raw_loss}")
            (loss * weight).backward()
            return raw_loss

    output_root = Path(output_root)
    summary = dict(
        status="running", arm=arm, seed=seed, epochs=[], optimizer_steps=0, step_losses=[],
        effective_batch_size=micro_batch_size * grad_accum_steps,
        data_stats=data_stats, token_stats=token_stats,
        config=dict(epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay,
                    warmup_ratio=warmup_ratio, warmup_steps=warmup_steps, lr_scheduler=lr_scheduler,
                    micro_batch_size=micro_batch_size, grad_accum_steps=grad_accum_steps,
                    gradient_checkpointing=gradient_checkpointing,
                    max_grad_norm=max_grad_norm, max_seq_length=max_seq_length,
                    max_examples=max_examples, exclude_db_ids=sorted(exclude_db_ids or set()),
                    dtype="bfloat16", attn_implementation="sdpa"),
    )
    started = time.monotonic()

    def log_progress(epoch, step, step_loss):
        print(f"epoch={epoch} step={step}/{steps_per_epoch} step_loss={step_loss:.6f} "
              f"elapsed_s={time.monotonic() - started:.1f}", flush=True)

    try:
        model.train()
        for epoch in range(1, epochs + 1):
            indices = list(range(len(encoded)))
            random.Random(seed + epoch).shuffle(indices)
            batches = [indices[i:i + micro_batch_size] for i in range(0, len(indices), micro_batch_size)]
            epoch_losses = []
            for offset in range(0, len(batches), grad_accum_steps):
                chunk = batches[offset:offset + grad_accum_steps]
                micro_batches = [collate_sft_batch([encoded[i] for i in indices], tokenizer.pad_token_id)
                                 for indices in chunk]
                token_counts = [count_supervised_tokens(batch) for batch in micro_batches]
                if any(count <= 0 for count in token_counts):
                    raise ValueError("Every micro-batch must contain shifted supervised tokens")
                total_window_tokens = sum(token_counts)
                optimizer.zero_grad()
                losses = []
                for batch, token_count in zip(micro_batches, token_counts, strict=True):
                    loss = float(step_fn(batch, token_count / total_window_tokens))
                    if not math.isfinite(loss):
                        raise ValueError(f"Non-finite training loss: {loss}")
                    losses.append(loss * token_count)
                grad_norm = clip_fn(max_grad_norm)
                if grad_norm is not None and not math.isfinite(float(grad_norm)):
                    raise ValueError(f"Non-finite gradient norm: {grad_norm}")
                optimizer.step()
                scheduler.step()
                step_loss = sum(losses) / total_window_tokens
                epoch_losses.append(step_loss)
                summary["step_losses"].append(step_loss)
                summary["optimizer_steps"] += 1
                if summary["optimizer_steps"] % log_every_steps == 0:
                    log_progress(epoch, len(epoch_losses), step_loss)
            epoch_dir = output_root / f"epoch{epoch}"
            model.save_pretrained(epoch_dir)
            summary["epochs"].append(dict(
                epoch=epoch, adapter_path=str(epoch_dir), adapter_digest=compute_adapter_digest(epoch_dir),
                train_loss_mean=mean(epoch_losses), train_loss_last_20=mean(epoch_losses[-20:]),
                optimizer_steps=len(epoch_losses),
            ))
            _write_summary(output_root, summary)
            if on_epoch_saved is not None:
                on_epoch_saved(summary["epochs"][-1])
            log_progress(epoch, len(epoch_losses), epoch_losses[-1])
        summary["status"] = "completed"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_summary(output_root, summary)
    return summary


@app.function(image=image, gpu="H100", volumes=volumes, timeout=7200)
def train_lora_h100(
    train_rows: list[dict], schema_cards_raw: dict[str, dict], run_name: str, arm: str, *,
    seed: int = 42, epochs: int = 2, max_examples: int | None = None,
    lora_r: int = 32, lora_alpha: int = 64, lora_dropout: float = .05,
    learning_rate: float = 2e-4, micro_batch_size: int = 1, grad_accum_steps: int = 32,
    gradient_checkpointing: bool = True,
    max_seq_length: int = 8192, exclude_db_ids: list[str] | None = None, model_id: str = MODEL_ID,
) -> dict:
    gpu_started = time.monotonic()
    output_root = None
    training_error = None
    summary = dict(status="running", run_name=run_name, arm=arm, seed=seed, model_id=model_id,
                   lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                   target_modules=list(TARGET_MODULES))
    try:
        _safe_run_name(run_name)
        output_root = ADAPTER_ROOT / run_name
        if output_root.exists():
            # Run names identify immutable checkpoint histories, including failed attempts.
            output_root = None
            raise ValueError(f"Run directory already exists: {run_name}")
        if arm not in SFT_ARMS:
            raise ValueError(f"Unsupported SFT arm: {arm}")
        validate_train_split_isolation(train_rows, TRAIN_MANIFEST)
        cards = {db: SchemaCard.model_validate(raw) for db, raw in schema_cards_raw.items()}
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=list(TARGET_MODULES), bias="none", task_type="CAUSAL_LM"))
        summary.update(train_lora_local(
            train_rows, cards, model, tokenizer, output_root, arm, manifest_path=TRAIN_MANIFEST,
            seed=seed, epochs=epochs, max_examples=max_examples, learning_rate=learning_rate,
            micro_batch_size=micro_batch_size, grad_accum_steps=grad_accum_steps,
            gradient_checkpointing=gradient_checkpointing,
            max_seq_length=max_seq_length, exclude_db_ids=set(exclude_db_ids or []),
            on_epoch_saved=lambda epoch_info: volumes["/adapters"].commit(),
        ))
    except BaseException as exc:
        training_error = exc
        if output_root is not None and (output_root / "train_summary.json").exists():
            summary.update(json.loads((output_root / "train_summary.json").read_text(encoding="utf-8")))
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        cache_error = adapter_error = None
        try:
            volumes["/root/.cache/huggingface"].commit()
        except Exception as exc:
            cache_error = exc
            error = f"{type(exc).__name__}: {exc}"
            if summary.get("error"):
                error = f"{summary['error']}; persistence failure: {error}"
            summary.update(status="failed", error=error)

        summary["persisted_gpu_wall_s"] = time.monotonic() - gpu_started
        summary["gpu_wall_s"] = summary["persisted_gpu_wall_s"]
        summary["estimated_gpu_cost_usd"] = summary["gpu_wall_s"] * H100_RATE_USD_PER_S
        if output_root is not None:
            _write_summary(output_root, summary)
        try:
            volumes["/adapters"].commit()
        except Exception as exc:
            adapter_error = exc
            error = f"{type(exc).__name__}: {exc}"
            if summary.get("error"):
                error = f"{summary['error']}; persistence failure: {error}"
            summary.update(status="failed", error=error)
            summary["gpu_wall_s"] = time.monotonic() - gpu_started
            summary["estimated_gpu_cost_usd"] = summary["gpu_wall_s"] * H100_RATE_USD_PER_S
            if output_root is not None:
                try:
                    _write_summary(output_root, summary)
                except Exception as write_exc:
                    exc.add_note(f"Could not write failure summary: {type(write_exc).__name__}: {write_exc}")
            try:
                volumes["/adapters"].commit()
            except Exception as retry_exc:
                (training_error or exc).add_note(
                    f"Adapter failure metadata commit retry failed: {type(retry_exc).__name__}: {retry_exc}")

        # Returned telemetry includes all persistence work; the saved cutoff is explicit.
        summary["gpu_wall_s"] = time.monotonic() - gpu_started
        summary["estimated_gpu_cost_usd"] = summary["gpu_wall_s"] * H100_RATE_USD_PER_S
        if training_error is None:
            if adapter_error is not None:
                raise adapter_error from cache_error
            if cache_error is not None:
                raise cache_error
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--schema-cards", type=Path, default=Path("data/processed/sft_train_schema_cards.json"))
    parser.add_argument("--manifest-path", type=Path, default=Path("configs/splits_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft_runs"))
    parser.add_argument("--jobs-json", type=Path, help="JSON list of run_name, arm, and optional training kwargs")
    parser.add_argument("--arm", choices=SFT_ARMS)
    parser.add_argument("--run-name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=32)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                        action="store_false", default=True)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--exclude-db-ids", nargs="*", default=[])
    parser.add_argument("--model-id", default=MODEL_ID)
    args = parser.parse_args()
    shared_cli_kwargs = {key: value for key, value in vars(args).items() if key not in {
        "train_jsonl", "schema_cards", "manifest_path", "out_dir", "jobs_json", "arm", "run_name"
    }}
    if args.jobs_json:
        if args.arm or args.run_name:
            parser.error("--jobs-json cannot be combined with --arm or --run-name")
        jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
        if not isinstance(jobs, list) or not jobs:
            parser.error("--jobs-json must contain a non-empty list")
        if any(not isinstance(job, dict) or not {"run_name", "arm"} <= job.keys()
               for job in jobs):
            parser.error("Each job must be an object containing run_name and arm")
        jobs = [{**shared_cli_kwargs, **job} for job in jobs]
    else:
        if not args.arm or not args.run_name:
            parser.error("A single run requires --arm and --run-name")
        jobs = [dict(shared_cli_kwargs, arm=args.arm, run_name=args.run_name)]
    names = set()
    for job in jobs:
        _safe_run_name(job["run_name"])
        if job["run_name"] in names or job["arm"] not in SFT_ARMS:
            raise ValueError("Run names must be unique and arms must be supported SFT arms")
        names.add(job["run_name"])
    validate_train_jsonl_path(args.train_jsonl, args.manifest_path)
    rows = load_items(args.train_jsonl)
    validate_train_split_isolation(rows, args.manifest_path)
    cards = {db: c.model_dump() for db, c in load_schema_cards(args.schema_cards).items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any((args.out_dir / f"{name}.json").exists() for name in names):
        raise ValueError("A local run summary already exists; choose new run names")
    results, errors = [], []
    with app.run():
        if args.jobs_json:
            # Launch every run before waiting for any result.
            handles = []
            for job in jobs:
                caller_started = time.monotonic()
                try:
                    handle = train_lora_h100.spawn(rows, cards, **job)
                except Exception as exc:
                    handle = exc
                handles.append((job, handle, caller_started))
        else:
            handles = [(jobs[0], None, time.monotonic())]
        for job, handle, caller_started in handles:
            try:
                if isinstance(handle, Exception):
                    raise handle
                summary = (handle.get() if handle is not None else train_lora_h100.remote(rows, cards, **job))
            except Exception as exc:
                summary = dict(status="failed", **job, error=f"{type(exc).__name__}: {exc}")
                summary["caller_wall_s"] = time.monotonic() - caller_started
                errors.append(summary)
            (args.out_dir / f"{job['run_name']}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            results.append(summary)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if errors:
        raise RuntimeError(f"{len(errors)} SFT run(s) failed; see saved summaries")


if __name__ == "__main__":
    main()

import importlib.util
import json
import sys
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_sft_data import FakeTokenizer, card, row


@pytest.fixture
def jobs(monkeypatch):
    commits, remote_calls, images = [], [], []

    class Image:
        @classmethod
        def from_registry(cls, *a, **k):
            images.append(("from_registry", a, k))
            return cls()

        @classmethod
        def debian_slim(cls, *a, **k):
            images.append(("debian_slim", a, k))
            return cls()

        def __getattr__(self, name):
            def build(*a, **k):
                images.append((name, a, k))
                return self
            return build

    class App:
        def __init__(self, name):
            self.name, self.configs = name, []

        def function(self, **kwargs):
            self.configs.append(kwargs)
            return lambda f: f

        def run(self):
            remote_calls.append("run")
            return nullcontext()

    monkeypatch.setitem(sys.modules, "modal", NS(Image=Image, App=App,
        Volume=NS(from_name=lambda name, **k: NS(commit=lambda: commits.append(name)))))
    for lib in ["torch", "transformers", "peft", "huggingface_hub"]:
        monkeypatch.setitem(sys.modules, lib, None)

    def load(name):
        spec = importlib.util.spec_from_file_location("test_" + name, Path("modal_jobs") / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return NS(load=load, commits=commits, remote_calls=remote_calls, images=images)


def train_manifest(tmp_path):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"splits": {
        name: {"db_ids": ids, "path": str(tmp_path / f"{name}.jsonl")}
        for name, ids in [("sft_train", ["train", "other"]), ("local_dev", ["dev"]),
                          ("sealed_test", ["test"]), ("sealed_minidev", ["mini"])]
    }}))
    return p


def test_extractor_import_worker_cleanup_and_volume(jobs, monkeypatch, tmp_path):
    module = jobs.load("extract_train_schemas")
    monkeypatch.setattr(module, "TRAIN_MANIFEST", train_manifest(tmp_path), raising=False)
    assert jobs.remote_calls == []
    assert module.app.name == "bird-sql-extract-train-schemas"
    config = module.app.configs[0]
    assert {k: config[k] for k in ["cpu", "memory", "timeout", "max_containers"]} == dict(
        cpu=2, memory=4096, timeout=1800, max_containers=16)
    downloads, extracted = [], []

    def download(**kwargs):
        downloads.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"sqlite bytes")
        return str(path)

    def extract(path, db, **kwargs):
        assert path.exists()
        extracted.append((path, db, kwargs))
        return card(db)

    monkeypatch.setitem(sys.modules, "huggingface_hub", NS(hf_hub_download=download))
    monkeypatch.setattr("bird_eval.schema_card.extract_schema_card", extract)
    result = module.extract_single_train_db("train", max_sample_values=2, max_value_len=9)
    assert downloads[0]["filename"] == "train/train_databases/train/train.sqlite"
    assert downloads[0]["repo_id"] == "prem-research/birdbench"
    assert downloads[0]["repo_type"] == "dataset"
    assert extracted[0][1:] == ("train", dict(max_sample_values=2, max_value_len=9))
    assert not extracted[0][0].exists() and not Path(downloads[0]["local_dir"]).exists()
    assert result["card"] == card().model_dump() and result["sqlite_bytes"] == 12
    assert result["raw_ddl_chars"] > 0 and result["schema_card_chars"] > result["raw_ddl_chars"]
    for name in ["../train", "", "/tmp", ".", "..", "a\\b", "a/b"]:
        with pytest.raises(ValueError):
            module.extract_single_train_db(name)

    def fail(*a, **k):
        raise RuntimeError("schema failure")
    monkeypatch.setattr("bird_eval.schema_card.extract_schema_card", fail)
    with pytest.raises(RuntimeError, match="schema failure"):
        module.extract_single_train_db("train")
    assert not Path(downloads[-1]["local_dir"]).exists()
    dest = tmp_path / "cards.json"
    module.save_schema_cards_volume({"train": result["card"]}, str(dest))
    assert json.loads(dest.read_text()) == {"train": result["card"]}
    assert jobs.commits == ["bird-adapters"]
    with pytest.raises(IsADirectoryError):
        module.save_schema_cards_volume({}, str(tmp_path))
    assert jobs.commits == ["bird-adapters"] * 2


def test_extractor_mapper_selects_only_train_and_checks_coverage(jobs, tmp_path, capsys):
    module = jobs.load("extract_train_schemas")
    manifest = train_manifest(tmp_path)
    seen = []

    def mapper(ids):
        seen.extend(ids)
        return [dict(db_id=db, card=card(db).model_dump(), raw_ddl_chars=100,
                     schema_card_chars=400, sqlite_bytes=10) for db in reversed(ids)]

    out = tmp_path / "cards.json"
    summary = module.run_extract_train_schemas(manifest, out, mapper=mapper)
    assert seen == ["other", "train"]
    assert sorted(json.loads(out.read_text())) == ["other", "train"]
    assert summary["total_dbs"] == 2
    assert summary["largest_dbs"][0]["estimated_schema_tokens"] == 100
    assert json.loads(capsys.readouterr().out) == summary
    assert jobs.remote_calls == []
    with pytest.raises(ValueError, match="returned"):
        module.run_extract_train_schemas(manifest, out, mapper=lambda ids: [])
    data = json.loads(manifest.read_text())
    data["splits"]["sealed_minidev"]["db_ids"] = ["train"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="overlap"):
        module.run_extract_train_schemas(manifest, out, mapper=mapper)


def test_collation_and_digest(jobs, tmp_path):
    module = jobs.load("sft_train")
    assert jobs.remote_calls == []
    result = module.collate_sft_batch([
        dict(input_ids=[1, 2], attention_mask=[1, 1], labels=[-100, 2]),
        dict(input_ids=[3], attention_mask=[1], labels=[3]),
    ], pad_token_id=9)
    assert result == dict(input_ids=[[1, 2], [3, 9]], attention_mask=[[1, 1], [1, 0]],
                          labels=[[-100, 2], [3, -100]])
    with pytest.raises(ValueError):
        module.compute_adapter_digest(tmp_path)
    (tmp_path / "adapter_config.json").write_text('{"r":32}')
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    digest = module.compute_adapter_digest(tmp_path)
    assert len(digest) == 64 and digest == module.compute_adapter_digest(tmp_path)
    (tmp_path / "ignored.json").write_text("not adapter")
    assert digest == module.compute_adapter_digest(tmp_path)
    (tmp_path / "adapter_model.safetensors").rename(tmp_path / "adapter_other.safetensors")
    assert digest != module.compute_adapter_digest(tmp_path)


@pytest.fixture
def loss_torch():
    """Exercise the tensor/CE contract offline without installing GPU libraries."""
    class Tensor(np.ndarray):
        def contiguous(self):
            return self.copy()

        def size(self, dim):
            return self.shape[dim]

        def float(self):
            return self.astype(np.float32)

    def tensor(value, **kwargs):
        return np.asarray(value).view(Tensor)

    def cross_entropy(logits, labels, ignore_index):
        selected = labels != ignore_index
        logits, labels = np.asarray(logits)[selected], np.asarray(labels)[selected]
        shifted = logits - logits.max(axis=-1, keepdims=True)
        return (np.log(np.exp(shifted).sum(axis=-1))
                - shifted[np.arange(len(labels)), labels]).mean()

    return NS(tensor=tensor, long="long", nn=NS(functional=NS(cross_entropy=cross_entropy)))


@pytest.mark.parametrize("padded", [False, True])
def test_causal_loss_uses_cuda_bfloat16_autocast(jobs, loss_torch, padded):
    module = jobs.load("sft_train")
    events = []

    @contextmanager
    def autocast(device_type, *, dtype):
        events.append(("enter", device_type, dtype))
        yield
        events.append("exit")

    loss_torch.amp = NS(autocast=autocast)
    loss_torch.bfloat16 = "bf16"

    class LossModel:
        device = "cuda"

        def __call__(self, **kwargs):
            assert events == [("enter", "cuda", "bf16")]
            events.append("forward")
            return NS(logits=loss_torch.tensor([[[0., 1.], [1., 0.], [0., 1.]]]), loss=1.)

    batch = dict(input_ids=[[0, 1, 0]], attention_mask=[[1, 1, 0 if padded else 1]],
                 labels=[[-100, 1, -100 if padded else 0]])
    assert np.isfinite(module.compute_causal_lm_loss(LossModel(), batch, loss_torch))
    assert events == [("enter", "cuda", "bf16"), "forward", "exit"]


def test_causal_loss_tail_slice_matches_full_shift_exactly(jobs, loss_torch):
    module = jobs.load("sft_train")
    batch = dict(input_ids=[[0, 1, 2, 3, 4, 5]], attention_mask=[[1] * 6],
                 labels=[[-100, -100, -100, -100, 2, 1]])
    full_logits = loss_torch.tensor([
        [[9., 0., 1.], [2., 1., 0.], [3., 1., 2.],
         [0., 1., 4.], [2., 5., 1.], [7., 0., 0.]],
    ])
    calls = []

    class LossModel:
        device = "cpu"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return NS(logits=full_logits[:, -kwargs["logits_to_keep"]:, :])

    expected = loss_torch.nn.functional.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, 3).float(),
        loss_torch.tensor(batch["labels"])[:, 1:].reshape(-1), ignore_index=-100)
    actual = module.compute_causal_lm_loss(LossModel(), batch, loss_torch)
    assert actual == expected
    assert len(calls) == 1
    assert set(calls[0]) == {"input_ids", "logits_to_keep"}
    assert calls[0]["logits_to_keep"] == 3
    np.testing.assert_array_equal(calls[0]["input_ids"], batch["input_ids"])


@pytest.mark.parametrize(("labels", "mask"), [
    ([[-100, 1, 2, -100]], [[1, 1, 1, 0]]),
    ([[-100, 1, 2, 1], [-100, 2, 1, 2]], [[1] * 4, [1] * 4]),
    ([[-100, 1, -100, 2]], [[1] * 4]),
    ([[1, 2, 1, 2]], [[1] * 4]),
    ([[-100] * 4], [[1] * 4]),
])
def test_causal_loss_falls_back_to_full_labels(jobs, loss_torch, labels, mask):
    module = jobs.load("sft_train")
    calls, sentinel = [], object()

    class LossModel:
        device = "cpu"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return NS(loss=sentinel)

    batch = dict(input_ids=[[0, 1, 2, 1] for _ in labels], labels=labels, attention_mask=mask)
    assert module.compute_causal_lm_loss(LossModel(), batch, loss_torch) is sentinel
    assert len(calls) == 1
    padded = any(0 in row for row in mask)
    assert set(calls[0]) == {"input_ids", "labels"} | ({"attention_mask"} if padded else set())
    np.testing.assert_array_equal(calls[0]["labels"], labels)
    if padded:
        np.testing.assert_array_equal(calls[0]["attention_mask"], mask)


class Model:
    def __init__(self):
        self.config = NS(use_cache=True)
        self.saved, self.checkpointing, self.inputs = [], [], False

    def gradient_checkpointing_enable(self, **kwargs):
        self.checkpointing.append(kwargs)

    def enable_input_require_grads(self):
        self.inputs = True

    def train(self):
        pass

    def save_pretrained(self, path):
        self.saved.append(path)
        path.mkdir(parents=True)
        (path / "adapter_config.json").write_text('{"r":32}')
        (path / "adapter_model.safetensors").write_bytes(b"adapter" + str(len(self.saved)).encode())


@pytest.mark.parametrize("checkpointing", [True, False])
def test_training_defaults_keep_effective_batch_32_without_padding(jobs, tmp_path, checkpointing):
    module = jobs.load("sft_train")
    model, batches = Model(), []
    kwargs = {} if checkpointing else {"gradient_checkpointing": False}

    def step(batch, weight):
        batches.append((batch, weight))
        return 3.

    summary = module.train_lora_local(
        [row(str(i)) for i in range(33)], {"train": card()}, model, FakeTokenizer(),
        tmp_path / "defaults", "arm3b_sft_compact", manifest_path=train_manifest(tmp_path),
        epochs=1, optimizer=NS(zero_grad=lambda: None, step=lambda: None),
        scheduler=NS(step=lambda: None), step_fn=step, clip_fn=lambda norm: None, **kwargs)
    assert summary["config"]["micro_batch_size"] == 1
    assert summary["config"]["grad_accum_steps"] == 32
    assert summary["config"]["gradient_checkpointing"] is checkpointing
    assert summary["effective_batch_size"] == 32 and summary["optimizer_steps"] == 2
    assert len(batches) == 33
    assert [weight for _, weight in batches] == [1 / 32] * 32 + [1.]
    assert all(len(batch["labels"]) == 1 and all(batch["attention_mask"][0])
               for batch, _ in batches)
    assert bool(model.checkpointing) is checkpointing


@pytest.mark.parametrize("log_every_steps", [None, 2])
def test_epoch_callback_sees_saved_checkpoint_and_summary_with_live_progress(
    jobs, monkeypatch, tmp_path, log_every_steps,
):
    module = jobs.load("sft_train")
    output, saved, prints = tmp_path / "progress", [], []
    monkeypatch.setattr(module, "print", lambda line, **kwargs: prints.append((line, kwargs)),
                        raising=False)
    monkeypatch.setattr(module.time, "monotonic", lambda: 10.)

    def on_saved(epoch_info):
        persisted = json.loads((output / "train_summary.json").read_text())
        assert persisted["status"] == "running"
        assert epoch_info == persisted["epochs"][-1]
        assert Path(epoch_info["adapter_path"]).is_dir()
        assert module.compute_adapter_digest(Path(epoch_info["adapter_path"])) == epoch_info["adapter_digest"]
        saved.append(epoch_info["epoch"])

    kwargs = {} if log_every_steps is None else {"log_every_steps": log_every_steps}
    module.train_lora_local(
        [row(str(i)) for i in range(21)], {"train": card()}, Model(), FakeTokenizer(), output,
        "arm3b_sft_compact", manifest_path=train_manifest(tmp_path), epochs=2,
        grad_accum_steps=1, on_epoch_saved=on_saved,
        optimizer=NS(zero_grad=lambda: None, step=lambda: None),
        scheduler=NS(step=lambda: None), step_fn=lambda batch, weight: 3.,
        clip_fn=lambda norm: None, **kwargs)
    assert saved == [1, 2]
    assert len(prints) == (4 if log_every_steps is None else 23)
    for line, kwargs in prints:
        assert kwargs == {"flush": True}
        assert all(key in line for key in ["epoch=", "step=", "/21", "step_loss=3.", "elapsed_s=0."])
    assert "epoch=1" in prints[0][0]
    assert f"step={20 if log_every_steps is None else 2}/21" in prints[0][0]
    assert "epoch=2" in prints[-1][0] and "step=21/21" in prints[-1][0]


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_local_interrupt_preserves_completed_steps_and_epochs(jobs, tmp_path, error_type):
    module = jobs.load("sft_train")
    attempts = []
    interruption = error_type("stopped")

    def step(batch, weight):
        attempts.append(batch)
        if len(attempts) == 4:
            raise interruption
        return 2.

    with pytest.raises(error_type) as caught:
        module.train_lora_local(
            [row("one"), row("two")], {"train": card()}, Model(), FakeTokenizer(),
            tmp_path / "interrupted", "arm3b_sft_compact", manifest_path=train_manifest(tmp_path),
            epochs=2, grad_accum_steps=1,
            optimizer=NS(zero_grad=lambda: None, step=lambda: None),
            scheduler=NS(step=lambda: None), step_fn=step, clip_fn=lambda norm: None)
    assert caught.value is interruption
    persisted = json.loads((tmp_path / "interrupted/train_summary.json").read_text())
    assert persisted["status"] == "failed" and persisted["optimizer_steps"] == 3
    assert persisted["step_losses"] == [2.] * 3
    assert [epoch["epoch"] for epoch in persisted["epochs"]] == [1]
    assert persisted["error"] == f"{error_type.__name__}: stopped"


@pytest.mark.parametrize("preset_pad", [None, 123])
def test_training_accumulation_tail_and_epoch_checkpoints(jobs, tmp_path, preset_pad):
    module = jobs.load("sft_train")
    model, tokenizer = Model(), FakeTokenizer()
    tokenizer.pad_token_id = preset_pad
    losses, events = [], []
    optimizer = NS(zero_grad=lambda: events.append("zero"), step=lambda: events.append("step"))
    scheduler = NS(step=lambda: events.append("schedule"))

    def step(batch, weight):
        losses.append((batch, weight))
        return 6.0

    summary = module.train_lora_local([row(str(i)) for i in range(9)], {"train": card()},
        model, tokenizer, tmp_path / "run", "arm3b_sft_compact",
        manifest_path=train_manifest(tmp_path), epochs=2, micro_batch_size=2, grad_accum_steps=3,
        optimizer=optimizer, scheduler=scheduler, step_fn=step,
        clip_fn=lambda norm: events.append(("clip", norm)))
    assert [w for _, w in losses] == pytest.approx([1 / 3] * 3 + [2 / 3, 1 / 3]
                                                 + [1 / 3] * 3 + [2 / 3, 1 / 3])
    assert events == ["zero", ("clip", 1.0), "step", "schedule"] * 4
    assert tokenizer.pad_token_id == (9 if preset_pad is None else 123)
    assert model.checkpointing == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    assert model.inputs and model.config.use_cache is False
    assert [p.name for p in model.saved] == ["epoch1", "epoch2"]
    assert [e["optimizer_steps"] for e in summary["epochs"]] == [2, 2]
    assert summary["optimizer_steps"] == 4 and summary["effective_batch_size"] == 6
    assert summary["step_losses"] == [6.0] * 4
    for epoch in summary["epochs"]:
        assert epoch["adapter_digest"] == module.compute_adapter_digest(Path(epoch["adapter_path"]))
        assert epoch["train_loss_mean"] == epoch["train_loss_last_20"] == 6.0
    assert json.loads((tmp_path / "run/train_summary.json").read_text()) == summary
    assert tokenizer.calls[0][1] == dict(tokenize=False, add_generation_prompt=True)
    for batch, _ in losses:
        assert all(any(label != -100 for label in labels) for labels in batch["labels"])


@pytest.mark.parametrize("failure", [False, True])
def test_remote_cost_loading_lora_and_commits(jobs, monkeypatch, tmp_path, failure):
    module = jobs.load("sft_train")
    calls = []
    model = Model()
    tokenizer = FakeTokenizer()
    fake_torch = NS(bfloat16="bf16", manual_seed=lambda s: calls.append(("seed", s)),
                    cuda=NS(manual_seed_all=lambda s: calls.append(("cuda_seed", s))))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", NS(
        AutoTokenizer=NS(from_pretrained=lambda *a, **k: tokenizer),
        AutoModelForCausalLM=NS(from_pretrained=lambda *a, **k: calls.append((a, k)) or model)))
    monkeypatch.setitem(sys.modules, "peft", NS(
        LoraConfig=lambda **k: calls.append(("lora", k)) or k,
        get_peft_model=lambda m, config: m))
    monkeypatch.setattr(module, "ADAPTER_ROOT", tmp_path)
    monkeypatch.setattr(module, "TRAIN_MANIFEST", train_manifest(tmp_path))
    ticks = iter([10.0, 30.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks, 30.0))

    def train(*a, **k):
        assert a[2] is model and a[3] is tokenizer
        assert a[4] == tmp_path / "one"
        assert k["micro_batch_size"] == 1 and k["grad_accum_steps"] == 32
        assert k["gradient_checkpointing"] is True
        if failure:
            raise RuntimeError("training failure")
        a[4].mkdir()
        return {"epochs": [], "status": "completed"}

    monkeypatch.setattr(module, "train_lora_local", train)
    if failure:
        with pytest.raises(RuntimeError, match="training failure"):
            module.train_lora_h100([row()], {"train": card().model_dump()}, "one", "arm3b_sft_compact")
        summary = json.loads((tmp_path / "one/train_summary.json").read_text())
        assert "training failure" in summary["error"]
    else:
        summary = module.train_lora_h100([row()], {"train": card().model_dump()}, "one", "arm3b_sft_compact")
    assert jobs.commits == ["huggingface-cache", "bird-adapters"]
    assert summary["gpu_wall_s"] == 20
    assert summary["estimated_gpu_cost_usd"] == pytest.approx(.02194)
    assert json.loads((tmp_path / "one/train_summary.json").read_text()) == summary
    model_load = next(k for a, k in calls if isinstance(a, tuple))
    assert model_load["dtype"] == "bf16" and model_load["attn_implementation"] == "sdpa"
    assert "torch_dtype" not in model_load
    lora = next(k for a, k in calls if a == "lora")
    assert lora == dict(r=32, lora_alpha=64, lora_dropout=.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM")


def test_modal_runner_cli_adapter_digest(monkeypatch, capsys):
    from bird_eval import modal_runner

    received = []
    monkeypatch.setattr(modal_runner, "run_modal_eval", lambda **k: received.append(k) or {})
    monkeypatch.setattr(sys, "argv", ["modal_runner", "--eval-jsonl", "unused", "--db-root", "unused",
        "--out-ledger", "unused", "--adapter-digest", "abc123"])
    modal_runner.main()
    assert received[0]["adapter_digest"] == "abc123"
    assert json.loads(capsys.readouterr().out) == {}


@pytest.mark.parametrize("grad_norm", [1.0, float("inf"), float("nan")])
def test_runtime_training_scales_backward_and_builds_cosine_schedule(jobs, monkeypatch, tmp_path, grad_norm):
    module = jobs.load("sft_train")
    model = Model()
    model.grad = 0.0
    model.device = "cuda"
    parameter = NS(requires_grad=True)
    seeds, updates, clips, schedules = [], [], [], []
    values = iter([6., 12., 18., 24., 30.])

    class Loss:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return NS(item=lambda: self.value)

        def __truediv__(self, divisor):
            return Loss(self.value / divisor)

        def __mul__(self, weight):
            return Loss(self.value * weight)

        def backward(self):
            model.grad += self.value

    class RuntimeModel(Model):
        device = "cuda"

        def parameters(self):
            return [parameter, NS(requires_grad=False)]

        def __call__(self, **batch):
            assert all(isinstance(v, list) for v in batch.values())
            return NS(loss=Loss(next(values)))

    runtime_model = RuntimeModel()
    helper_calls = []

    def compute_loss(model, batch, torch_mod):
        helper_calls.append(batch)
        assert model is runtime_model and torch_mod is sys.modules["torch"]
        return model(**batch).loss

    monkeypatch.setattr(module, "compute_causal_lm_loss", compute_loss)
    backends = NS(cuda=NS(matmul=NS(allow_tf32=False)), cudnn=NS(allow_tf32=False))

    def zero():
        model.grad = 0.0

    def adam(parameters, **kwargs):
        assert parameters == [parameter]
        assert kwargs == dict(lr=2e-4, weight_decay=.01)
        return NS(zero_grad=zero, step=lambda: updates.append(model.grad))

    def cosine(optimizer, **kwargs):
        assert kwargs == dict(num_warmup_steps=1, num_training_steps=2)
        return NS(step=lambda: schedules.append("step"))

    def clip(parameters, norm, **kwargs):
        clips.append((model.grad, norm))
        assert kwargs == {"error_if_nonfinite": True}
        return grad_norm

    monkeypatch.setitem(sys.modules, "torch", NS(long="long", manual_seed=lambda s: seeds.append(s),
        cuda=NS(manual_seed_all=lambda s: seeds.append(s)),
        backends=backends, tensor=lambda v, **k: v, optim=NS(AdamW=adam),
        nn=NS(utils=NS(clip_grad_norm_=clip))))
    monkeypatch.setitem(sys.modules, "transformers", NS(get_cosine_schedule_with_warmup=cosine))
    def train():
        return module.train_lora_local([row(str(i)) for i in range(9)], {"train": card()},
            runtime_model, FakeTokenizer(), tmp_path / "runtime", "arm3b_sft_compact",
            manifest_path=train_manifest(tmp_path), epochs=1, micro_batch_size=2, grad_accum_steps=3)

    if grad_norm != 1.0:
        with pytest.raises(ValueError, match="Non-finite gradient norm"):
            train()
        assert updates == schedules == runtime_model.saved == []
        assert helper_calls
        assert json.loads((tmp_path / "runtime/train_summary.json").read_text())["status"] == "failed"
        return
    result = train()
    assert len(helper_calls) == 5
    assert backends.cuda.matmul.allow_tf32 and backends.cudnn.allow_tf32
    assert seeds == [42, 42]
    assert updates == pytest.approx([12., 26.])
    assert [g for g, _ in clips] == pytest.approx([12., 26.])
    assert [n for _, n in clips] == [1., 1.]
    assert schedules == ["step", "step"] and result["step_losses"] == pytest.approx([12., 26.])


@pytest.mark.parametrize("multi", [False, True])
def test_training_cli_saves_summaries_and_spawns_before_collecting(jobs, monkeypatch, tmp_path, multi):
    module = jobs.load("sft_train")
    train_path, cards_path = tmp_path / "train.jsonl", tmp_path / "cards.json"
    train_path.write_text(json.dumps(row()) + "\n")
    cards_path.write_text(json.dumps({"train": card().model_dump()}))
    configs = [dict(run_name="first", arm="arm3b_sft_compact", seed=42)]
    events = []

    def remote(rows, cards, **kwargs):
        assert rows == [row()] and cards == {"train": card().model_dump()}
        assert kwargs["micro_batch_size"] == 1 and kwargs["grad_accum_steps"] == 32
        assert kwargs["gradient_checkpointing"] is True
        events.append(("remote", kwargs["run_name"]))
        return dict(status="completed", **kwargs)

    def spawn(rows, cards, **kwargs):
        events.append(("spawn", kwargs["run_name"]))
        return NS(get=lambda: remote(rows, cards, **kwargs))

    monkeypatch.setattr(module, "train_lora_h100", NS(remote=remote, spawn=spawn))
    argv = ["sft_train", "--train-jsonl", str(train_path), "--schema-cards", str(cards_path),
            "--manifest-path", str(train_manifest(tmp_path)), "--out-dir", str(tmp_path / "summaries")]
    if multi:
        configs.append(dict(run_name="second", arm="arm3a_sft_matched", seed=43))
        jobs_path = tmp_path / "jobs.json"
        jobs_path.write_text(json.dumps(configs))
        argv.extend(["--jobs-json", str(jobs_path)])
    else:
        argv.extend(["--arm", "arm3b_sft_compact", "--run-name", "first"])
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert events == ([("spawn", "first"), ("spawn", "second"),
                       ("remote", "first"), ("remote", "second")] if multi else [("remote", "first")])
    for config in configs:
        saved = json.loads((tmp_path / "summaries" / f"{config['run_name']}.json").read_text())
        assert saved["status"] == "completed" and saved["seed"] == config["seed"]


def test_training_cli_merges_shared_args_with_job_overrides(jobs, monkeypatch, tmp_path):
    module = jobs.load("sft_train")
    train_path, cards_path = tmp_path / "train.jsonl", tmp_path / "cards.json"
    train_path.write_text(json.dumps(row()) + "\n")
    cards_path.write_text(json.dumps({"train": card().model_dump()}))
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(json.dumps([
        dict(run_name="shared", arm="arm3b_sft_compact"),
        dict(run_name="override", arm="arm3a_sft_matched", seed=123, epochs=3, max_examples=7),
    ]))
    received = []

    def spawn(*args, **kwargs):
        received.append(kwargs)
        return NS(get=lambda: dict(status="completed", **kwargs))

    monkeypatch.setattr(module, "train_lora_h100", NS(spawn=spawn))
    monkeypatch.setattr(sys, "argv", ["sft_train", "--jobs-json", str(jobs_path),
        "--train-jsonl", str(train_path), "--schema-cards", str(cards_path),
        "--manifest-path", str(train_manifest(tmp_path)), "--out-dir", str(tmp_path / "out"),
        "--max-examples", "100", "--epochs", "1", "--seed", "99",
        "--lora-r", "8", "--lora-alpha", "16", "--lora-dropout", "0.1",
        "--learning-rate", "0.001", "--micro-batch-size", "4", "--grad-accum-steps", "8",
        "--max-seq-length", "1024", "--exclude-db-ids", "other", "--model-id", "test-model",
        "--no-gradient-checkpointing"])
    module.main()
    assert received[0] == dict(
        run_name="shared", arm="arm3b_sft_compact", seed=99, epochs=1, max_examples=100,
        lora_r=8, lora_alpha=16, lora_dropout=.1, learning_rate=.001, micro_batch_size=4,
        grad_accum_steps=8, max_seq_length=1024, exclude_db_ids=["other"], model_id="test-model",
        gradient_checkpointing=False,
    )
    assert received[1] == {**received[0], "run_name": "override", "arm": "arm3a_sft_matched",
                           "seed": 123, "epochs": 3, "max_examples": 7}


def test_phase3_jobs_use_fresh_v2_runs_and_unpadded_effective_batch_32():
    jobs = json.loads(Path("configs/phase3_sft_jobs.json").read_text())
    assert [(job["run_name"], job["arm"], job["seed"]) for job in jobs] == [
        ("arm3a_matched_v2_seed42", "arm3a_sft_matched", 42),
        ("arm3b_compact_v2_seed42", "arm3b_sft_compact", 42),
        ("arm3b_compact_v2_seed123", "arm3b_sft_compact", 123),
    ]
    for job in jobs:
        assert job["micro_batch_size"] == 1 and job["grad_accum_steps"] == 32
        assert job["epochs"] == 2 and job["exclude_db_ids"] == ["works_cycles"]
        assert job["gradient_checkpointing"] is (job["arm"] == "arm3a_sft_matched")


@pytest.mark.parametrize("job", [None, [], "invalid", 7, {},
    {"run_name": "missing-arm"}, {"arm": "arm3b_sft_compact"}])
def test_training_cli_rejects_malformed_job_entries(jobs, monkeypatch, tmp_path, capsys, job):
    module = jobs.load("sft_train")
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(json.dumps([job]))
    monkeypatch.setattr(sys, "argv", ["sft_train", "--jobs-json", str(jobs_path)])
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert caught.value.code == 2
    assert "Each job must be an object containing run_name and arm" in capsys.readouterr().err
    assert jobs.remote_calls == []


def test_cli_collects_successes_even_if_another_run_fails(jobs, monkeypatch, tmp_path):
    module = jobs.load("sft_train")
    train_path, cards_path = tmp_path / "train.jsonl", tmp_path / "cards.json"
    train_path.write_text(json.dumps(row()) + "\n")
    cards_path.write_text(json.dumps({"train": card().model_dump()}))
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(json.dumps([
        dict(run_name="failed", arm="arm3b_sft_compact"),
        dict(run_name="successful", arm="arm3a_sft_matched"),
    ]))

    def get(name):
        if name == "failed":
            raise RuntimeError("GPU error")
        return dict(run_name=name, status="completed")

    monkeypatch.setattr(module, "train_lora_h100", NS(spawn=lambda *a, **k: NS(get=lambda: get(k["run_name"]))))
    monkeypatch.setattr(sys, "argv", ["sft_train", "--jobs-json", str(jobs_path),
        "--train-jsonl", str(train_path), "--schema-cards", str(cards_path),
        "--manifest-path", str(train_manifest(tmp_path)), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(RuntimeError, match="1 SFT run"):
        module.main()
    assert "GPU error" in json.loads((tmp_path / "out/failed.json").read_text())["error"]
    assert json.loads((tmp_path / "out/successful.json").read_text())["status"] == "completed"


def test_cli_records_spawn_failure_and_collects_launched_runs(jobs, monkeypatch, tmp_path):
    module = jobs.load("sft_train")
    train_path, cards_path = tmp_path / "train.jsonl", tmp_path / "cards.json"
    train_path.write_text(json.dumps(row()) + "\n")
    cards_path.write_text(json.dumps({"train": card().model_dump()}))
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(json.dumps([
        dict(run_name="first", arm="arm3b_sft_compact"),
        dict(run_name="failed_launch", arm="arm3a_sft_matched"),
        dict(run_name="third", arm="arm3b_sft_compact"),
    ]))
    events = []

    def spawn(*a, **kwargs):
        name = kwargs["run_name"]
        events.append(("spawn", name))
        if name == "failed_launch":
            raise RuntimeError("launch failure")
        def get():
            events.append(("get", name))
            return dict(run_name=name, status="completed")
        return NS(get=get)

    monkeypatch.setattr(module, "train_lora_h100", NS(spawn=spawn))
    monkeypatch.setattr(sys, "argv", ["sft_train", "--jobs-json", str(jobs_path),
        "--train-jsonl", str(train_path), "--schema-cards", str(cards_path),
        "--manifest-path", str(train_manifest(tmp_path)), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(RuntimeError, match="1 SFT run"):
        module.main()
    assert events == [("spawn", "first"), ("spawn", "failed_launch"), ("spawn", "third"),
                       ("get", "first"), ("get", "third")]
    assert "launch failure" in json.loads((tmp_path / "out/failed_launch.json").read_text())["error"]
    assert json.loads((tmp_path / "out/first.json").read_text())["status"] == "completed"
    assert json.loads((tmp_path / "out/third.json").read_text())["status"] == "completed"


@pytest.mark.parametrize("db_id", ["book_publishing_company", "california_schools", "unknown"])
def test_direct_extractor_rejects_non_train_before_download(jobs, monkeypatch, db_id):
    module = jobs.load("extract_train_schemas")
    monkeypatch.setattr(module, "TRAIN_MANIFEST", Path("configs/splits_manifest.json"), raising=False)
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs)
        pytest.fail("Non-training databases must never be downloaded")

    monkeypatch.setitem(sys.modules, "huggingface_hub", NS(hf_hub_download=download))
    with pytest.raises(ValueError, match="split isolation"):
        module.extract_single_train_db(db_id)
    assert downloads == []
    assert ("add_local_file", ("configs/splits_manifest.json",
                              "/app/configs/splits_manifest.json"), {}) in jobs.images


@pytest.mark.parametrize("filename", ["sealed_test.jsonl", "sealed_minidev.jsonl", "local_dev.jsonl"])
def test_training_cli_rejects_held_out_before_load(jobs, monkeypatch, tmp_path, filename):
    module = jobs.load("sft_train")
    loaded = []

    def load(path):
        loaded.append(path)
        pytest.fail("Held-out inputs must never reach load_items")

    monkeypatch.setattr(module, "load_items", load)
    monkeypatch.setattr(sys, "argv", ["sft_train", "--train-jsonl", str(tmp_path / filename),
        "--manifest-path", str(train_manifest(tmp_path)), "--arm", "arm3b_sft_compact",
        "--run-name", "blocked"])
    with pytest.raises(ValueError, match="[Hh]eld-out"):
        module.main()
    assert loaded == jobs.remote_calls == []


@pytest.mark.parametrize("grad_accum_steps", [2, 3])
def test_token_weighted_accumulation_matches_concatenated_gradient_and_loss(
    jobs, tmp_path, grad_accum_steps,
):
    module = jobs.load("sft_train")

    class Tokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            if text.startswith('{"sql":'):
                # Ten supervised tokens total, with sum 28: mean loss and gradient 2.8.
                return {"input_ids": [2] if "short" in text else [2] * 8 + [10]}
            return {"input_ids": [99]}

    def run(name, micro_batch_size):
        grad, updates = Fraction(0), []

        def zero():
            nonlocal grad
            grad = Fraction(0)

        def step(batch, weight):
            nonlocal grad
            tokens = [t for labels in batch["labels"] for t in labels[1:] if t != -100]
            # Analytic backward for L(theta) = theta * mean(tokens), at theta=1.
            loss = Fraction(sum(tokens), len(tokens))
            grad += loss * Fraction(str(weight))
            return float(loss)

        summary = module.train_lora_local(
            [row("short", sql="SELECT 'short'"), row("long", sql="SELECT 'long'")],
            {"train": card()}, Model(), Tokenizer(), tmp_path / name, "arm3b_sft_compact",
            manifest_path=train_manifest(tmp_path), epochs=1, micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            optimizer=NS(zero_grad=zero, step=lambda: updates.append(grad)),
            scheduler=NS(step=lambda: None), step_fn=step, clip_fn=lambda norm: None,
        )
        return updates, summary["step_losses"]

    reference_gradients, reference_losses = run("concatenated", 2)
    assert reference_gradients == [Fraction(14, 5)]
    gradients, losses = run("accumulated", 1)
    assert gradients == reference_gradients
    assert losses == reference_losses == [2.8]


def test_effective_batch_32_preserves_token_normalization_for_full_and_tail_windows(jobs, tmp_path):
    module = jobs.load("sft_train")

    class Tokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            if text.startswith('{"sql":'):
                return {"input_ids": [2] if "short" in text else [2] * 8 + [10]}
            return {"input_ids": [99]}

    rows = [row(str(i), sql=f"SELECT '{'short' if i % 2 else 'long'}'") for i in range(35)]

    def run(name, micro_batch_size, grad_accum_steps):
        gradient, updates = 0., []

        def zero():
            nonlocal gradient
            gradient = 0.

        def step(batch, weight):
            nonlocal gradient
            targets = [tok for labels in batch["labels"] for tok in labels[1:] if tok != -100]
            # L(theta) = theta * mean(targets); dL/dtheta = mean(targets).
            loss = sum(targets) / len(targets)
            gradient += loss * weight
            return loss

        summary = module.train_lora_local(
            rows, {"train": card()}, Model(), Tokenizer(), tmp_path / name,
            "arm3b_sft_compact", manifest_path=train_manifest(tmp_path), epochs=1,
            micro_batch_size=micro_batch_size, grad_accum_steps=grad_accum_steps,
            optimizer=NS(zero_grad=zero, step=lambda: updates.append(gradient)),
            scheduler=NS(step=lambda: None), step_fn=step, clip_fn=lambda norm: None)
        assert summary["effective_batch_size"] == 32 and summary["optimizer_steps"] == 2
        return updates, summary["step_losses"]

    expected_gradients, expected_losses = run("full", 32, 1)
    for name, micro_batch_size, grad_accum_steps in [("old", 2, 16), ("new", 1, 32)]:
        gradients, losses = run(name, micro_batch_size, grad_accum_steps)
        assert gradients == pytest.approx(expected_gradients, rel=1e-14)
        assert losses == pytest.approx(expected_losses, rel=1e-14)


def test_supervised_token_count_uses_causal_shift(jobs):
    module = jobs.load("sft_train")
    batch = {"labels": [[123, -100, 2, -100], [-100, 3, 4, 5]]}
    assert module.count_supervised_tokens(batch) == 4
    assert module.count_supervised_tokens({"labels": [[2, -100]]}) == 0


def test_training_rejects_micro_batch_with_no_shifted_supervised_tokens(jobs, monkeypatch, tmp_path):
    module = jobs.load("sft_train")
    monkeypatch.setattr(module, "encode_sft_dataset", lambda *a, **k: (
        [dict(input_ids=[2, 3], attention_mask=[1, 1], labels=[2, -100])], {}))
    model, calls = Model(), []
    with pytest.raises(ValueError, match="supervised tokens"):
        module.train_lora_local([row()], {"train": card()}, model, FakeTokenizer(),
            tmp_path / "empty", "arm3b_sft_compact", manifest_path=train_manifest(tmp_path),
            optimizer=NS(zero_grad=lambda: None, step=lambda: calls.append("step")),
            scheduler=NS(step=lambda: calls.append("schedule")),
            step_fn=lambda *a: calls.append("forward") or 1., clip_fn=lambda norm: None)
    assert calls == model.saved == []
    summary = json.loads((tmp_path / "empty/train_summary.json").read_text())
    assert summary["status"] == "failed"


@pytest.mark.parametrize("norm", [float("inf"), float("-inf"), float("nan")])
def test_injected_nonfinite_gradient_norm_prevents_step_and_checkpoint(jobs, tmp_path, norm):
    module = jobs.load("sft_train")
    model, calls = Model(), []
    with pytest.raises(ValueError, match="Non-finite gradient norm"):
        module.train_lora_local([row()], {"train": card()}, model, FakeTokenizer(),
            tmp_path / "nonfinite", "arm3b_sft_compact", manifest_path=train_manifest(tmp_path),
            optimizer=NS(zero_grad=lambda: None, step=lambda: calls.append("step")),
            scheduler=NS(step=lambda: calls.append("schedule")),
            step_fn=lambda batch, weight: 1., clip_fn=lambda max_norm: norm)
    assert calls == model.saved == []
    summary = json.loads((tmp_path / "nonfinite/train_summary.json").read_text())
    assert summary["status"] == "failed" and summary["optimizer_steps"] == 0
    assert "Non-finite gradient norm" in summary["error"]


@pytest.fixture
def remote_training(jobs, monkeypatch, tmp_path):
    module = jobs.load("sft_train")
    monkeypatch.setattr(module, "ADAPTER_ROOT", tmp_path)
    monkeypatch.setattr(module, "TRAIN_MANIFEST", train_manifest(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", NS(bfloat16="bf16", manual_seed=lambda s: None,
                                               cuda=NS(manual_seed_all=lambda s: None)))
    monkeypatch.setitem(sys.modules, "transformers", NS(
        AutoTokenizer=NS(from_pretrained=lambda *a, **k: FakeTokenizer()),
        AutoModelForCausalLM=NS(from_pretrained=lambda *a, **k: Model())))
    monkeypatch.setitem(sys.modules, "peft", NS(LoraConfig=lambda **k: k,
                                               get_peft_model=lambda m, config: m))
    clock = [10.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def train(*args, **kwargs):
        clock[0] += 5
        args[4].mkdir()
        return dict(status="completed", epochs=[], optimizer_steps=7)

    monkeypatch.setattr(module, "train_lora_local", train)
    return module, clock


@pytest.mark.parametrize("failure", [None, KeyboardInterrupt, SystemExit, RuntimeError])
def test_remote_commits_each_epoch_and_preserves_progress_on_base_exception(
    remote_training, jobs, monkeypatch, tmp_path, failure,
):
    module, _ = remote_training
    local_train = jobs.load("sft_train").train_lora_local
    attempts, persisted, events = [], [], []
    interruption = failure("stopped") if failure else None

    def step(batch, weight):
        attempts.append(batch)
        if failure in (KeyboardInterrupt, SystemExit) and len(attempts) == 4:
            raise interruption
        return 2.

    def train(*args, **kwargs):
        return local_train(*args, **kwargs,
            optimizer=NS(zero_grad=lambda: None, step=lambda: None),
            scheduler=NS(step=lambda: None), step_fn=step, clip_fn=lambda norm: None)

    def adapter_commit():
        saved = json.loads((tmp_path / "epochs/train_summary.json").read_text())
        persisted.append(saved)
        events.append("adapters")
        if failure is RuntimeError and len(persisted) == 1:
            raise interruption

    monkeypatch.setattr(module, "train_lora_local", train)
    monkeypatch.setattr(module.volumes["/adapters"], "commit", adapter_commit)
    monkeypatch.setattr(module.volumes["/root/.cache/huggingface"], "commit",
                        lambda: events.append("cache"))

    def run():
        return module.train_lora_h100(
            [row("one"), row("two")], {"train": card().model_dump()},
            "epochs", "arm3b_sft_compact", epochs=2, grad_accum_steps=1,
            gradient_checkpointing=False)

    if failure:
        with pytest.raises(failure) as caught:
            run()
        assert caught.value is interruption
    else:
        run()
    assert events == (["adapters", "cache", "adapters"] if failure else
                      ["adapters", "adapters", "cache", "adapters"])
    assert persisted[0]["status"] == "running"
    assert persisted[0]["optimizer_steps"] == 2
    assert [epoch["epoch"] for epoch in persisted[0]["epochs"]] == [1]
    saved = json.loads((tmp_path / "epochs/train_summary.json").read_text())
    assert saved == persisted[-1]
    assert saved["optimizer_steps"] == (2 if failure is RuntimeError else 3 if failure else 4)
    assert saved["step_losses"] == [2.] * saved["optimizer_steps"]
    assert saved["config"]["gradient_checkpointing"] is False
    if failure:
        assert saved["status"] == "failed"
        assert saved["error"] == f"{failure.__name__}: stopped"
    else:
        assert saved["status"] == "completed"


@pytest.mark.parametrize(("cache_fails", "adapter_fails", "retry_fails", "training_fails"), [
    (True, False, False, False), (False, True, False, False),
    (False, True, True, False), (True, True, True, False),
    (True, True, False, True),
])
def test_remote_volume_commit_failure_records_failed_cost_and_raises(
    remote_training, monkeypatch, tmp_path, cache_fails, adapter_fails, retry_fails, training_fails,
):
    module, clock = remote_training
    events, persisted = [], []
    training_error = ValueError("training failure")

    if training_fails:
        def train(*args, **kwargs):
            clock[0] += 5
            raise training_error
        monkeypatch.setattr(module, "train_lora_local", train)

    def cache_commit():
        clock[0] += 7
        events.append("cache")
        if cache_fails:
            raise RuntimeError("cache commit failure")

    def adapter_commit():
        events.append("adapters")
        persisted.append(json.loads((tmp_path / "persist/train_summary.json").read_text()))
        clock[0] += 11
        if adapter_fails and (len(persisted) == 1 or retry_fails):
            raise RuntimeError("adapter commit failure")

    monkeypatch.setattr(module.volumes["/root/.cache/huggingface"], "commit", cache_commit)
    monkeypatch.setattr(module.volumes["/adapters"], "commit", adapter_commit)
    error_type = ValueError if training_fails else RuntimeError
    with pytest.raises(error_type) as caught:
        module.train_lora_h100([row()], {"train": card().model_dump()}, "persist", "arm3b_sft_compact")
    assert events == ["cache", "adapters"] + (["adapters"] if adapter_fails else [])
    summary = json.loads((tmp_path / "persist/train_summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["gpu_wall_s"] == (23. if adapter_fails else 12.)
    assert summary["persisted_gpu_wall_s"] == 12.
    assert summary["estimated_gpu_cost_usd"] == pytest.approx(
        summary["gpu_wall_s"] * module.H100_RATE_USD_PER_S)
    if cache_fails:
        assert persisted[0]["status"] == "failed"
        assert "cache commit failure" in persisted[0]["error"]
        assert "cache commit failure" in summary["error"]
    if adapter_fails:
        assert persisted[1]["status"] == "failed"
        assert "adapter commit failure" in persisted[1]["error"]
        assert "adapter commit failure" in summary["error"]
    if training_fails:
        assert caught.value is training_error
        assert "training failure" in summary["error"]
    else:
        assert "commit failure" in str(caught.value)
        assert summary["optimizer_steps"] == 7
        if cache_fails and adapter_fails:
            assert "cache commit failure" in str(caught.value.__cause__)
    if retry_fails:
        assert any("retry" in note and "adapter commit failure" in note
                   for note in getattr(caught.value, "__notes__", []))


def test_remote_timing_includes_cache_and_measures_adapter_persistence(
    remote_training, monkeypatch, tmp_path,
):
    module, clock = remote_training
    persisted = []

    def cache_commit():
        clock[0] += 7
        path = tmp_path / "persist/train_summary.json"
        assert not path.exists() or json.loads(path.read_text())["status"] != "completed"

    def adapter_commit():
        summary = json.loads((tmp_path / "persist/train_summary.json").read_text())
        assert summary["status"] == "completed"
        assert summary["gpu_wall_s"] == summary["persisted_gpu_wall_s"] == 12.
        persisted.append(summary)
        clock[0] += 11

    monkeypatch.setattr(module.volumes["/root/.cache/huggingface"], "commit", cache_commit)
    monkeypatch.setattr(module.volumes["/adapters"], "commit", adapter_commit)
    summary = module.train_lora_h100([row()], {"train": card().model_dump()}, "persist", "arm3b_sft_compact")
    assert clock[0] == 33.
    assert summary["gpu_wall_s"] == 23.
    assert summary["persisted_gpu_wall_s"] == 12.
    assert summary["estimated_gpu_cost_usd"] == pytest.approx(23. * module.H100_RATE_USD_PER_S)
    saved = json.loads((tmp_path / "persist/train_summary.json").read_text())
    assert persisted == [saved]
    assert saved["gpu_wall_s"] == saved["persisted_gpu_wall_s"] == 12.
    assert saved["estimated_gpu_cost_usd"] == pytest.approx(12. * module.H100_RATE_USD_PER_S)


@pytest.mark.parametrize("failure_at", ["spawn", "get", "remote"])
def test_training_cli_failure_summary_preserves_caller_timing(jobs, monkeypatch, tmp_path, failure_at):
    module = jobs.load("sft_train")
    train_path, cards_path = tmp_path / "train.jsonl", tmp_path / "cards.json"
    train_path.write_text(json.dumps(row()) + "\n")
    cards_path.write_text(json.dumps({"train": card().model_dump()}))
    clock = [10.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def fail(*args, **kwargs):
        clock[0] += 7
        raise RuntimeError("caller failure")

    def spawn(*args, **kwargs):
        clock[0] += 3
        return NS(get=fail)

    monkeypatch.setattr(module, "train_lora_h100", NS(
        remote=fail, spawn=fail if failure_at == "spawn" else spawn))
    argv = ["sft_train", "--train-jsonl", str(train_path), "--schema-cards", str(cards_path),
            "--manifest-path", str(train_manifest(tmp_path)), "--out-dir", str(tmp_path / "out")]
    if failure_at == "remote":
        argv += ["--arm", "arm3b_sft_compact", "--run-name", "failed"]
    else:
        jobs_path = tmp_path / "jobs.json"
        jobs_path.write_text(json.dumps([dict(run_name="failed", arm="arm3b_sft_compact")]))
        argv += ["--jobs-json", str(jobs_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="1 SFT run"):
        module.main()
    summary = json.loads((tmp_path / "out/failed.json").read_text())
    assert summary["status"] == "failed" and "caller failure" in summary["error"]
    assert summary["caller_wall_s"] == (10. if failure_at == "get" else 7.)

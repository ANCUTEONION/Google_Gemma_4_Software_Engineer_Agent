"""Small edit-only LoRA trainer for the E05 Kaggle notebook.

The single-process, all-GPU model partition and chunked SDPA path follow the
public 4-L4 training notebook (ayush04barai/lora-step-2, version 366776559).
This is deliberately not a distributed Trainer/device_map='auto' recipe.
"""
import contextlib
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


DEFAULTS = dict(rank=16, alpha=8, learning_rate=2e-5, accumulation=4,
                epochs=3, max_updates=50, seed=42, session_hours=4.0,
                reserve_minutes=15, attention_chunk=2048)
LAYERS = list(range(30, 60))
TARGETS = {"q_proj": "self_attn", "o_proj": "self_attn", "down_proj": "mlp"}
PREFIX = "base_model.model.model.language_model."
SERVING_BASE = "google/gemma-4-31b-it-qat-w4a16-ct"


class LoraLinear(nn.Module):
    def __init__(self, base, rank=16, alpha=8):
        super().__init__()
        self.base = base
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        for p in base.parameters():
            p.requires_grad_(False)
        device = base.weight.device
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=device, dtype=torch.float32)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x, *args, **kwargs):
        output = self.base(x, *args, **kwargs)
        update = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype)))
        return output + (self.scale * update).to(output.dtype)


def inject_lora(model, rank=16, alpha=8):
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pattern = re.compile(r".*language_model\.(layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj))$")
    modules = {}
    for name, base in list(model.named_modules()):
        match = pattern.fullmatch(name)
        if match and int(match[2]) in LAYERS and TARGETS.get(match[4]) == match[3]:
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected unquantized Linear at {name}, got {type(base)}")
            wrapped = LoraLinear(base, rank, alpha)
            parent, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attr, wrapped)
            modules[match[1]] = wrapped
    if len(modules) != 90:
        raise ValueError(f"Expected exactly 90 matching 31B LoRA modules, found {len(modules)}")
    return modules


def register_chunked_attention(chunk_size=2048):
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from torch.utils.checkpoint import checkpoint

    def chunked_sdpa(module, query, key, value, attention_mask, dropout=0.0,
                     scaling=None, is_causal=None, **kw):
        length, kv_length = query.shape[2], key.shape[2]
        if length <= chunk_size:
            return sdpa_attention_forward(module, query, key, value, attention_mask,
                                          dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
        outputs = []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            if attention_mask is not None:
                mask = attention_mask[:, :, start:end, :]
            else:
                qi = torch.arange(start, end, device=query.device)[:, None] + kv_length - length
                mask = (torch.arange(kv_length, device=query.device)[None, :] <= qi)[None, None]

            def attend(q, k, v, m):
                return sdpa_attention_forward(module, q, k, v, m, dropout=dropout,
                                              scaling=scaling, is_causal=False, **kw)[0]

            args = (query[:, :, start:end], key, value, mask)
            outputs.append(checkpoint(attend, *args, use_reentrant=False)
                           if torch.is_grad_enabled() else attend(*args))
        return torch.cat(outputs, dim=1), None

    AttentionInterface.register("e05_chunked_sdpa", chunked_sdpa)
    AttentionMaskInterface.register("e05_chunked_sdpa", sdpa_mask)


def load_training_model(model_dir, config=None):
    from transformers import AutoModelForCausalLM
    cfg = {**DEFAULTS, **(config or {})}
    if torch.cuda.device_count() != 4:
        raise RuntimeError("Select GPU L4 x4; this notebook does not switch to a smaller base model.")
    if not all("L4" in torch.cuda.get_device_name(i) for i in range(4)):
        raise RuntimeError("The selected accelerator is not four L4 GPUs.")
    register_chunked_attention(cfg["attention_chunk"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.bfloat16,
        device_map="balanced", max_memory={i: "19GiB" for i in range(4)},
        attn_implementation="e05_chunked_sdpa")
    if any(str(p.device).startswith(("cpu", "meta")) for p in model.parameters()):
        raise RuntimeError("The training model must remain entirely on GPUs, without CPU/disk offload.")
    text = model.config.get_text_config()
    expected = dict(num_hidden_layers=60, hidden_size=5376,
                    intermediate_size=21504, vocab_size=262144)
    if any(getattr(text, k) != v for k, v in expected.items()):
        raise ValueError("The attached model is not the expected official Gemma 4 31B architecture")
    modules = inject_lora(model, cfg["rank"], cfg["alpha"])
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    return model, modules


def completion_loss(model, example, softcap=30):
    """Predict target[start:] at hidden positions start-1:-1, without prefix logits."""
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor(example["ids"], dtype=torch.long, device=device)
    start = example["start"]
    if not 0 < start < len(ids):
        raise ValueError("Invalid supervised target boundary")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with autocast:
        hidden = model.model(input_ids=ids[None]).last_hidden_state[0]
    positions = torch.arange(start - 1, len(ids) - 1, device=hidden.device)
    head = model.get_output_embeddings()
    logits = head(hidden[positions].to(head.weight.device)).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    targets = ids[torch.arange(start, len(ids), device=ids.device)].to(logits.device)
    return F.cross_entropy(logits, targets)


def training_groups(size, epochs=3, accumulation=4, max_updates=50, seed=42):
    rng = random.Random(seed)
    emitted = 0
    for _ in range(epochs):
        order = list(range(size))
        rng.shuffle(order)
        for start in range(0, size, accumulation):
            if emitted >= max_updates:
                return
            yield order[start:start + accumulation]
            emitted += 1


def export_adapter(modules, directory, rank=16, alpha=8, layers=None, targets=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, layer in modules.items():
        if layer.rank != rank or layer.alpha != alpha:
            raise ValueError("Training and exported LoRA scaling must match")
        for part in ("A", "B"):
            value = getattr(layer, "lora_" + part).weight.detach()
            if not torch.isfinite(value).all():
                raise ValueError("Adapter has NaN/Inf")
            tensors[f"{PREFIX}{name}.lora_{part}.weight"] = value.to(torch.bfloat16).cpu().contiguous()
    temporary = directory / "adapter_model.safetensors.tmp"
    save_file(tensors, str(temporary), metadata={"format": "pt"})
    temporary.replace(directory / "adapter_model.safetensors")
    config = dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=SERVING_BASE,
                  r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", fan_in_fan_out=False,
                  inference_mode=True, init_lora_weights=True, use_dora=False, use_rslora=False,
                  modules_to_save=None, target_modules=sorted(targets or TARGETS),
                  layers_to_transform=list(LAYERS if layers is None else layers), layers_pattern=None,
                  rank_pattern={}, alpha_pattern={}, revision=None)
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


@torch.no_grad()
def roundtrip_adapter(modules, directory, x=None, model=None, example=None):
    """Round BF16 weights, unload B, then restore from the exported canonical PEFT keys."""
    directory = Path(directory)
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    scale = config["lora_alpha"] / config["r"]
    saved = load_file(str(directory / "adapter_model.safetensors"))
    expected_keys = {f"{PREFIX}{n}.lora_{p}.weight" for n in modules for p in ("A", "B")}
    if set(saved) != expected_keys:
        raise ValueError("Saved adapter keys do not match the trained modules")
    for layer in modules.values():
        if layer.scale != scale:
            raise ValueError("Reloaded scale differs from training scale")
        for part in ("A", "B"):
            weight = getattr(layer, "lora_" + part).weight
            weight.copy_(weight.to(torch.bfloat16).to(weight.dtype))

    def probe():
        if model is None:
            layer = next(iter(modules.values()))
            return layer(x).float().cpu()
        ids = torch.tensor(example["ids"][:256], device=model.get_input_embeddings().weight.device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16) if ids.device.type == "cuda" else contextlib.nullcontext():
            hidden = model.model(input_ids=ids).last_hidden_state[:, -1:, :]
        head = model.get_output_embeddings()
        return head(hidden.to(head.weight.device)).float().cpu()

    if model is not None:
        model.eval()
    before = probe()
    for layer in modules.values():
        layer.lora_A.weight.zero_()
        layer.lora_B.weight.zero_()
    for name, layer in modules.items():
        for part in ("A", "B"):
            weight = getattr(layer, "lora_" + part).weight
            weight.copy_(saved[f"{PREFIX}{name}.lora_{part}.weight"].to(weight))
    after = probe()
    torch.testing.assert_close(before, after, atol=0.02 if model else 1e-6, rtol=0.002 if model else 1e-6)
    return dict(passed=True, scale=scale, max_abs_logit_difference=float((before - after).abs().max()),
                kind="BF16 export and canonical-key reload into training modules")


def run_training(model, modules, train, held, output_dir, session_started, config=None):
    cfg = {**DEFAULTS, **(config or {})}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "trained_adapter" / "main_lora"
    groups = list(training_groups(len(train), cfg["epochs"], cfg["accumulation"],
                                  cfg["max_updates"], cfg["seed"]))
    if not train or not held or len(groups) < 2:
        raise ValueError("Need a nonempty repository-held-out split and at least two optimizer updates")
    params = [p for layer in modules.values() for p in (layer.lora_A.weight, layer.lora_B.weight)]
    train_ids = {id(p) for p in params}
    if any(p.requires_grad != (id(p) in train_ids) for p in model.parameters()):
        raise ValueError("Only LoRA A/B parameters may be trainable")
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    validation = held[:8]
    deadline = session_started + cfg["session_hours"] * 3600
    training_deadline = deadline - cfg["reserve_minutes"] * 60

    def check_session_budget():
        # Cooperative checks cannot interrupt a running CUDA operation.
        if time.monotonic() >= deadline:
            raise RuntimeError("GPU session budget reached; no passing receipt will be issued")

    @torch.no_grad()
    def validate():
        model.eval()
        values = []
        for example in validation:
            check_session_budget()
            values.append(float(completion_loss(model, example, softcap)))
            check_session_budget()
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Validation loss is not finite")
        return sum(values) / len(values)

    if time.monotonic() >= training_deadline:
        raise RuntimeError("No training time remains inside the four-hour session budget")
    before_loss = validate()
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0)
    updates = seen = supervised_tokens = 0
    history = []
    warmup = max(1, math.ceil(0.05 * len(groups)))
    per_epoch = math.ceil(len(train) / cfg["accumulation"])
    stop_reason = "epoch_or_update_limit"
    model.train()
    try:
        for group_index, group in enumerate(groups):
            if time.monotonic() >= training_deadline:
                stop_reason = "wall_time_budget"
                break
            step = updates + 1
            progress = max(0.0, (step - warmup) / max(1, len(groups) - warmup))
            lr = cfg["learning_rate"] * (step / warmup if step <= warmup else 0.5 * (1 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index in group:
                if time.monotonic() >= training_deadline:
                    break
                loss = completion_loss(model, train[index], softcap)
                check_session_budget()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                if time.monotonic() >= training_deadline:
                    break
                # Includes an epoch's short final batch with the correct denominator.
                (loss / len(group)).backward()
                check_session_budget()
                losses.append(float(loss.detach()))
            if len(losses) != len(group):
                optimizer.zero_grad(set_to_none=True)
                stop_reason = "wall_time_budget_partial_batch_discarded"
                break
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise ValueError("Missing/nonfinite adapter gradient")
            if any(p.grad is not None for p in model.parameters() if id(p) not in train_ids):
                raise ValueError("Frozen base received gradients")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            seen += len(group)
            supervised_tokens += sum(len(train[i]["ids"]) - train[i]["start"] for i in group)
            if not any(torch.count_nonzero(layer.lora_B.weight).item() for layer in modules.values()):
                raise ValueError("Optimizer did not change the zero-initialized LoRA B weights")
            row = dict(update=updates, epoch=group_index // per_epoch + 1,
                       examples=seen, supervised_tokens=supervised_tokens,
                       loss=sum(losses) / len(losses), lr=lr, grad_norm=float(grad_norm),
                       elapsed_minutes=(time.monotonic() - session_started) / 60)
            history.append(row)
            print(json.dumps(row), flush=True)
            (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            end_epoch = (group_index + 1) % per_epoch == 0
            if updates % 10 == 0 or end_epoch:
                export_adapter(modules, output_dir / "checkpoints" / f"update_{updates:04d}",
                               cfg["rank"], cfg["alpha"])
        if updates < 2:
            raise RuntimeError("Fewer than two validated updates: no submission will be built")
        check_session_budget()
        export_adapter(modules, adapter_dir, cfg["rank"], cfg["alpha"])
        check_session_budget()
        roundtrip = roundtrip_adapter(modules, adapter_dir, model=model, example=train[0])
        check_session_budget()
        after_loss = validate()
        receipt = dict(status="passed", updates=updates, examples_seen=seen,
                       supervised_tokens_seen=supervised_tokens, stop_reason=stop_reason,
                       config=cfg, train_examples=len(train), held_out_examples=len(held),
                       held_out_examples_evaluated=len(validation), held_out_loss_before=before_loss,
                       held_out_loss_after=after_loss, roundtrip_passed=roundtrip["passed"],
                       roundtrip=roundtrip, base_frozen=True, gradients_checked=True,
                       weights_sha256=hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
                       elapsed_minutes=(time.monotonic() - session_started) / 60,
                       leaderboard_improvement_verified=False)
        check_session_budget()
        (adapter_dir / "training_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        (output_dir / "training_result.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if after_loss >= before_loss:
            print("Held-out loss did not decrease; this adapter has no demonstrated held-out benefit.", flush=True)
        print(json.dumps(receipt, indent=2), flush=True)
        return receipt
    except BaseException as error:
        optimizer.zero_grad(set_to_none=True)
        failure = dict(status="failed", updates=updates, error=repr(error), submission_ready=False)
        (output_dir / "training_result.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        # No passing receipt is issued on an interrupted or failed training/validation run.
        (adapter_dir / "training_receipt.json").unlink(missing_ok=True)
        raise

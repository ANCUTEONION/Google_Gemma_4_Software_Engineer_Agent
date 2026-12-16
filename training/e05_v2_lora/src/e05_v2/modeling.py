"""Gemma 4 LoRA modeling with per-example sample weights and thought/done CE breakdown."""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
import re
from typing import Any

LAYERS = list(range(30, 60))
TARGETS = {"q_proj": "self_attn", "o_proj": "self_attn", "down_proj": "mlp"}
PREFIX = "base_model.model.model.language_model."
SERVING_BASE = "google/gemma-4-31b-it-qat-w4a16-ct"


def LoraLinear(base, rank: int = 16, alpha: int = 8):
    """Wrap an unquantized nn.Linear projection with FP32 trainable LoRA A/B."""
    import torch
    from torch import nn

    class AdapterLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.rank = int(rank)
            self.alpha = int(alpha)
            self.scale = self.alpha / self.rank
            for parameter in base.parameters():
                parameter.requires_grad_(False)
            self.lora_A = nn.Linear(base.in_features, self.rank, bias=False, device=base.weight.device, dtype=torch.float32)
            self.lora_B = nn.Linear(self.rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

        def forward(self, x, *args, **kwargs):
            output = self.base(x, *args, **kwargs)
            with torch.autocast(device_type=x.device.type, enabled=False):
                update = self.lora_B(self.lora_A(x.float()))
            return output + (self.scale * update).to(output.dtype)

    return AdapterLinear()


def adapter_parameters(modules: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{name}.lora_{part}.weight": getattr(layer, "lora_" + part).weight
        for name, layer in modules.items()
        for part in ("A", "B")
    }


def inject_lora(
    model,
    rank: int = 16,
    alpha: int = 8,
    *,
    layers: list[int] | None = None,
    targets: dict[str, str] | None = None,
    expected_module_count: int | None = 90,
):
    """Inject LoRA into selected Gemma 4 language_model projections."""
    import torch

    active_layers = set(LAYERS if layers is None else layers)
    active_targets = TARGETS if targets is None else targets
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    pattern = re.compile(r".*(?:language_model\.)?(layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj))$")
    modules = {}
    for name, base in list(model.named_modules()):
        match = pattern.fullmatch(name)
        if match and int(match[2]) in active_layers and active_targets.get(match[4]) == match[3]:
            if not isinstance(base, torch.nn.Linear):
                raise TypeError(f"Expected unquantized Linear at {name}, got {type(base)}")
            wrapped = LoraLinear(base, rank, alpha)
            parent, attribute = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attribute, wrapped)
            modules[match[1]] = wrapped
    if expected_module_count is not None and len(modules) != expected_module_count:
        raise ValueError(f"Expected {expected_module_count} adapter modules, found {len(modules)}")
    return modules


def CompletionLossWrapper(model, softcap: float | None = None, use_sample_weights: bool = True):
    """Sample-weighted completion-only cross-entropy with assistant_final thought/done split."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class CompletionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.softcap = softcap
            self.use_sample_weights = bool(use_sample_weights)

        def _compute_logits_and_targets(self, example: dict[str, Any]):
            ids, start = example["ids"], example["start"]
            if not 0 < start < len(ids):
                raise ValueError("Invalid supervised target boundary")
            device = self.model.get_input_embeddings().weight.device
            tokens = torch.tensor(ids, dtype=torch.long, device=device)
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
            with autocast:
                hidden = self.model.model(input_ids=tokens[None]).last_hidden_state[0]
                head = self.model.get_output_embeddings()
                logits = head(hidden[start - 1 : -1].to(head.weight.device)).float()
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            targets = tokens[start:].to(logits.device)
            return logits, targets

        def forward(self, example: dict[str, Any] | None):
            if example is None:
                return sum(parameter.sum() * 0.0 for parameter in self.parameters() if parameter.requires_grad)
            logits, targets = self._compute_logits_and_targets(example)
            raw_ce = F.cross_entropy(logits, targets)
            weight = float(example.get("weight", 1.0)) if self.use_sample_weights else 1.0
            if weight <= 0.0 or not math.isfinite(weight):
                raise ValueError(f"Invalid sample weight: {weight}")
            return raw_ce * weight

        @torch.no_grad()
        def evaluate_example(self, example: dict[str, Any]) -> dict[str, Any]:
            logits, targets = self._compute_logits_and_targets(example)
            per_tok = F.cross_entropy(logits, targets, reduction="none")
            raw_ce = float(per_tok.mean().item())
            weight = float(example.get("weight", 1.0)) if self.use_sample_weights else 1.0
            result: dict[str, Any] = {
                "raw_ce": raw_ce,
                "weighted_loss": raw_ce * weight,
                "weight": weight,
                "supervised_tokens": int(per_tok.numel()),
            }
            fsplit = example.get("final_split_idx")
            start = example["start"]
            if isinstance(fsplit, int) and start < fsplit < len(example["ids"]):
                rel = fsplit - start
                thought_part = per_tok[:rel]
                done_part = per_tok[rel:]
                result["thought_ce"] = float(thought_part.mean().item())
                result["thought_tokens"] = int(thought_part.numel())
                result["done_ce"] = float(done_part.mean().item())
                result["done_tokens"] = int(done_part.numel())
            return result

    return CompletionModel()


def register_chunked_attention(chunk_size: int = 512):
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def chunked_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        length, kv_length = query.shape[2], key.shape[2]
        if length <= chunk_size:
            return sdpa_attention_forward(
                module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
            )
        outputs = []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            if attention_mask is not None:
                mask = attention_mask[:, :, start:end, :]
            else:
                positions = torch.arange(start, end, device=query.device)[:, None] + kv_length - length
                mask = (torch.arange(kv_length, device=query.device)[None, :] <= positions)[None, None]

            def attend(q, k, v, m):
                return sdpa_attention_forward(module, q, k, v, m, dropout=dropout, scaling=scaling, is_causal=False, **kwargs)[0]

            args = (query[:, :, start:end], key, value, mask)
            outputs.append(checkpoint(attend, *args, use_reentrant=False) if torch.is_grad_enabled() else attend(*args))
        return torch.cat(outputs, dim=1), None

    AttentionInterface.register("e05_v2_chunked_sdpa", chunked_sdpa)
    AttentionMaskInterface.register("e05_v2_chunked_sdpa", sdpa_mask)


def required_gpu_count(training: dict[str, Any], backend: str) -> int:
    return 4 if backend == "model_parallel" else int(training.get("gpu_count", 4))


def load_training_model(model_dir: str | Path, training: dict[str, Any], backend: str, local_rank: int = 0):
    import torch
    from transformers import AutoModelForCausalLM

    count = required_gpu_count(training, backend)
    if torch.cuda.device_count() < count:
        raise RuntimeError(f"Training requires {count} CUDA GPUs")
    torch.manual_seed(int(training.get("seed", 42)))
    torch.cuda.manual_seed_all(int(training.get("seed", 42)))
    register_chunked_attention(int(training.get("attention_chunk", 512)))
    if backend == "ddp":
        torch.cuda.set_device(local_rank)
        device_map = {"": local_rank}
        max_memory = {
            local_rank: int(
                torch.cuda.get_device_properties(local_rank).total_memory * float(training.get("memory_fraction_limit", 0.90))
            )
        }
    elif backend == "model_parallel":
        device_map = "balanced"
        max_memory = {index: "19GiB" for index in range(4)}
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map=device_map,
        max_memory=max_memory,
        attn_implementation="e05_v2_chunked_sdpa",
    )
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("CPU/disk offload is prohibited; all base weights must be on GPUs")
    text = model.config.get_text_config()
    expected = {"num_hidden_layers": 60, "hidden_size": 5376, "intermediate_size": 21504, "vocab_size": 262144}
    if any(getattr(text, key, None) != value for key, value in expected.items()):
        raise ValueError("Training model is not the required official Gemma 4 31B architecture")

    modules = inject_lora(
        model,
        rank=int(training.get("rank", 16)),
        alpha=int(training.get("alpha", 8)),
        layers=training.get("layers", LAYERS),
    )
    wrapper = CompletionLossWrapper(
        model,
        softcap=getattr(text, "final_logit_softcapping", None),
        use_sample_weights=bool(training.get("use_sample_weights", True)),
    )
    if backend == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        wrapper = DistributedDataParallel(
            wrapper,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
    return wrapper, modules


def export_adapter(
    modules: dict[str, Any],
    directory: str | Path,
    rank: int = 16,
    alpha: int = 8,
    *,
    layers: list[int] | None = None,
    targets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export official PEFT-compatible BF16 safetensors adapter with exact CPU roundtrip probe."""
    import torch
    from safetensors.torch import load_file, save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    active_layers = LAYERS if layers is None else list(layers)
    active_targets = TARGETS if targets is None else targets
    tensors, shapes = {}, {}
    for name, layer in modules.items():
        if (layer.rank, layer.alpha, layer.scale) != (rank, alpha, alpha / rank):
            raise ValueError("Training and export LoRA scaling differ")
        for part in ("A", "B"):
            key = f"{PREFIX}{name}.lora_{part}.weight"
            value = getattr(layer, "lora_" + part).weight.detach()
            if not torch.isfinite(value).all():
                raise ValueError(f"Adapter contains NaN/Inf: {key}")
            tensors[key] = value.to(torch.bfloat16).cpu().contiguous()
            shapes[key] = list(value.shape)

    temporary = directory / "adapter_model.safetensors.tmp"
    save_file(tensors, str(temporary), metadata={"format": "pt"})
    temporary.replace(directory / "adapter_model.safetensors")

    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": SERVING_BASE,
        "r": int(rank),
        "lora_alpha": int(alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "target_modules": sorted(active_targets),
        "layers_to_transform": active_layers,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
    }
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    reloaded = load_file(str(directory / "adapter_model.safetensors"))
    if reloaded.keys() != tensors.keys():
        raise ValueError("Exported adapter key roundtrip failed")
    for key, value in tensors.items():
        if not torch.equal(value, reloaded[key]):
            raise ValueError(f"Exported tensor roundtrip failed: {key}")

    max_difference = 0.0
    for name, layer in modules.items():
        prefix = f"{PREFIX}{name}"
        sa = tensors[prefix + ".lora_A.weight"].float()
        sb = tensors[prefix + ".lora_B.weight"].float()
        la = reloaded[prefix + ".lora_A.weight"].float()
        lb = reloaded[prefix + ".lora_B.weight"].float()
        x = torch.linspace(-0.5, 0.5, sa.shape[1])[None]
        before = (x @ sa.T @ sb.T) * layer.scale
        after = (x @ la.T @ lb.T) * (config["lora_alpha"] / config["r"])
        torch.testing.assert_close(before, after, atol=0.0, rtol=0.0)
        max_difference = max(max_difference, float((before - after).abs().max()))

    (directory / "NOTICE.txt").write_text(
        "E05 v2 Pure-Native Gemma 4 LoRA adapter.\n"
        "Trained exclusively on repository-disjoint native Gemma 4 trajectories with sample-weighted completion loss.\n"
        "The base model remains subject to Google's Gemma terms.\n",
        encoding="utf-8",
    )
    (directory / "LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
    return {
        "tensor_count": len(tensors),
        "tensor_shapes": shapes,
        "dtype": "BF16",
        "finite": True,
        "rank": int(rank),
        "alpha": int(alpha),
        "scale": alpha / rank,
        "roundtrip_passed": True,
        "roundtrip_max_abs_projection_difference": max_difference,
    }

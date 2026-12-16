"""E05 v2 pure-native trainer: sample-weighted updates, fractional snapshots, and Gate 2 selection.

Key improvements over v1:
- Normalizes global weighted gradients by sum(sample_weights) in each effective batch
  so relative category weights hold without shifting overall learning-rate scale.
- Exports intermediate PEFT adapters at configurable epoch fractions (e.g. 0.5, 1.0, 1.5, 2.0).
- Reports 5-tool + fine-grained category validation CE AND separately breaks down
  assistant_final thought_ce vs done_ce (with token counts).
- Abolishes blind min(macro_loss) promotion; records all snapshots for Gate 2 probe selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import yaml

VALID_TOOLS = ("edit_file", "read_file", "run_command", "submit_patch", "assistant_final")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str) and "${" in value:
        import re

        def repl(m):
            var, default = m.group(1), m.group(2)
            return os.environ.get(var, default if default is not None else "")

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", repl, value)
    return value


def load_train_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = expand_env(raw)
    base_dir = config_path.resolve().parent.parent
    return cfg, base_dir


def resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def training_groups(size: int, epochs: int = 2, effective_batch: int = 8, seed: int = 42) -> list[dict[str, Any]]:
    if size < 1 or epochs < 1 or effective_batch < 1:
        raise ValueError("Training size, epochs, and effective_batch must be positive")
    rng, result = random.Random(seed), []
    for epoch in range(1, epochs + 1):
        indices = list(range(size))
        rng.shuffle(indices)
        for start in range(0, size, effective_batch):
            result.append({"epoch": epoch, "indices": indices[start : start + effective_batch]})
    return result


def snapshot_cursors(groups: list[dict[str, Any]], epochs: int, fractions: list[float]) -> dict[int, str]:
    """Map exact update cursor (1-indexed) to canonical snapshot label (e.g. 'epoch_0p5')."""
    total = len(groups)
    updates_per_epoch = total / max(1, epochs)
    mapping: dict[int, str] = {}
    for frac in sorted(set(float(f) for f in fractions)):
        if frac <= 0 or frac > epochs + 1e-9:
            raise ValueError(f"Snapshot fraction {frac} out of range (0, {epochs}]")
        cursor = max(1, min(total, int(round(frac * updates_per_epoch))))
        label = f"epoch_{str(frac).replace('.', 'p')}"
        mapping[cursor] = label
    return mapping


def local_microbatches(indices: list[int], rank: int = 0, world_size: int = 1) -> list[int | None]:
    return [indices[offset + rank] if offset + rank < len(indices) else None for offset in range(0, len(indices), world_size)]


def weighted_gradient_scale(weights: list[float], world_size: int = 1) -> float:
    total_w = sum(weights)
    if total_w <= 0 or not math.isfinite(total_w):
        raise ValueError("Batch sample weight sum must be finite and positive")
    return world_size / total_w


def make_scheduler(optimizer, total_updates: int, warmup_ratio: float = 0.08):
    import torch

    warmup = max(1, math.ceil(total_updates * warmup_ratio))

    def multiplier(index: int) -> float:
        update = index + 1
        if update <= warmup:
            return update / warmup
        progress = min(1.0, (update - warmup) / max(1, total_updates - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def read_v2_dataset(data_dir: Path, use_sample_weights: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    manifest_path = data_dir / "dataset_manifest.json"
    receipt_path = data_dir / "preparation_receipt.json"
    train_path = data_dir / "train.jsonl.gz"
    val_path = data_dir / "validation.jsonl.gz"
    for p in (manifest_path, receipt_path, train_path, val_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing prepared v2 dataset file: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not receipt.get("train_ready"):
        raise ValueError("Prepared v2 dataset receipt is not train_ready")
    if _sha256_file(manifest_path) != receipt.get("manifest_sha256"):
        raise ValueError("dataset_manifest.json SHA256 mismatch against preparation_receipt.json")
    for name, path in (("train.jsonl.gz", train_path), ("validation.jsonl.gz", val_path)):
        if _sha256_file(path) != manifest["outputs"][name]["sha256"]:
            raise ValueError(f"SHA256 mismatch for {name}")

    def load_gz(path: Path) -> list[dict[str, Any]]:
        examples = []
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids, labels = row["input_ids"], row["labels"]
                start = int(row["supervised_start"])
                if len(ids) != len(labels) or not (0 < start < len(ids)) or labels[start:] != ids[start:]:
                    raise ValueError(f"Invalid tensor boundary in {row.get('sample_id')}")
                if row["tool_name"] not in VALID_TOOLS:
                    raise ValueError(f"Unexpected tool_name in v2 dataset: {row['tool_name']}")
                examples.append({
                    "sample_id": row["sample_id"],
                    "ids": ids,
                    "start": start,
                    "final_split_idx": row.get("final_split_idx"),
                    "tool": row["tool_name"],
                    "category": row["category"],
                    "weight": float(row["sample_weight"]) if use_sample_weights else 1.0,
                })
        return examples

    train_ex = load_gz(train_path)
    val_ex = load_gz(val_path)
    hashes = {
        "train_sha256": _sha256_file(train_path),
        "validation_sha256": _sha256_file(val_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "preparation_receipt_sha256": _sha256_file(receipt_path),
    }
    return train_ex, val_ex, hashes


def optimizer_update(
    wrapper,
    modules: dict[str, Any],
    examples: list[dict[str, Any]],
    indices: list[int],
    optimizer,
    max_grad_norm: float = 1.0,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, float]:
    """Perform one global weight-normalized update across DDP or single/MP ranks."""
    import torch
    from .modeling import adapter_parameters

    parameters = list(adapter_parameters(modules).values())
    optimizer.zero_grad(set_to_none=True)
    batch_weights = [float(examples[i].get("weight", 1.0)) for i in indices]
    scale = weighted_gradient_scale(batch_weights, world_size=world_size)
    local = local_microbatches(indices, rank, world_size)

    weighted_sum = 0.0
    raw_sum = 0.0
    for microstep, index in enumerate(local):
        synchronize = microstep == len(local) - 1
        scope = wrapper.no_sync() if world_size > 1 and not synchronize else contextlib.nullcontext()
        with scope:
            loss = wrapper(None if index is None else examples[index])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            (loss * scale).backward()
        if index is not None:
            w = float(examples[index].get("weight", 1.0))
            val = float(loss.detach())
            weighted_sum += val
            raw_sum += val / w

    valid = all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    if world_size > 1:
        flag = torch.tensor(int(valid), device=parameters[0].device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        valid = bool(flag.item())
    if not valid:
        raise ValueError("Missing or nonfinite adapter gradients")

    trainable_ids = {id(p) for p in parameters}
    if any(p.grad is not None for p in wrapper.parameters() if id(p) not in trainable_ids):
        raise ValueError("Frozen base parameter received gradients")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if world_size > 1:
        t = torch.tensor([weighted_sum, raw_sum], device=parameters[0].device, dtype=torch.float64)
        torch.distributed.all_reduce(t)
        weighted_sum, raw_sum = float(t[0]), float(t[1])

    return {
        "weighted_loss": weighted_sum / sum(batch_weights),
        "raw_loss": raw_sum / len(indices),
        "grad_norm": grad_norm,
        "batch_weight_sum": sum(batch_weights),
    }


def validate(wrapper, examples: list[dict[str, Any]], rank: int = 0, world_size: int = 1) -> dict[str, Any]:
    """Compute per-tool, per-category, and assistant_final thought/done validation panel."""
    import torch

    eval_mod = wrapper.module if hasattr(wrapper, "module") else wrapper
    wrapper.eval()
    started = time.monotonic()
    local_rows = []
    with torch.no_grad():
        for idx in range(rank, len(examples), world_size):
            ex = examples[idx]
            detail = eval_mod.evaluate_example(ex)
            local_rows.append({"tool": ex["tool"], "category": ex["category"], **detail})

    if world_size > 1:
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, local_rows)
        rows = [row for shard in gathered for row in shard]
    else:
        rows = local_rows

    def group_stats(key: str) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r[key]].append(r)
        out = {}
        for name, items in sorted(grouped.items()):
            w_sum = sum(x["weight"] for x in items)
            out[name] = {
                "examples": len(items),
                "mean_raw_ce": sum(x["raw_ce"] for x in items) / len(items),
                "weighted_mean_ce": sum(x["weighted_loss"] for x in items) / max(1e-12, w_sum),
                "supervised_tokens": sum(x["supervised_tokens"] for x in items),
            }
        return out

    per_tool = group_stats("tool")
    per_category = group_stats("category")

    # Separate breakdown for assistant_final thought vs done tokens
    fin_items = [r for r in rows if "thought_ce" in r and "done_ce" in r]
    if fin_items:
        final_breakdown = {
            "examples": len(fin_items),
            "thought_mean_ce": sum(x["thought_ce"] for x in fin_items) / len(fin_items),
            "thought_tokens_total": sum(x["thought_tokens"] for x in fin_items),
            "done_mean_ce": sum(x["done_ce"] for x in fin_items) / len(fin_items),
            "done_tokens_total": sum(x["done_tokens"] for x in fin_items),
        }
    else:
        final_breakdown = None

    unweighted_macro = sum(v["mean_raw_ce"] for v in per_tool.values()) / max(1, len(per_tool))
    total_w = sum(r["weight"] for r in rows) or 1.0
    weighted_overall = sum(r["weighted_loss"] for r in rows) / total_w

    return {
        "examples": len(rows),
        "unweighted_macro_ce": unweighted_macro,
        "weighted_overall_ce": weighted_overall,
        "per_tool": per_tool,
        "per_category": per_category,
        "assistant_final_breakdown": final_breakdown,
        "seconds": time.monotonic() - started,
    }


def train_loop(
    wrapper,
    modules: dict[str, Any],
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    run_dir: Path,
    settings: dict[str, Any],
    data_hashes: dict[str, str],
    *,
    rank: int = 0,
    world_size: int = 1,
    export_layers: list[int] | None = None,
    export_targets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Train LoRA with sample weights and fractional intermediate snapshot exports."""
    import torch
    from .modeling import adapter_parameters, export_adapter

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(settings.get("epochs", 2))
    eff_batch = int(settings.get("effective_batch", 8))
    seed = int(settings.get("seed", 42))
    groups = training_groups(len(train_examples), epochs=epochs, effective_batch=eff_batch, seed=seed)
    snap_map = snapshot_cursors(groups, epochs, settings.get("snapshot_fractions", [0.5, 1.0, 1.5, 2.0]))

    params = adapter_parameters(modules)
    optimizer = torch.optim.AdamW(
        list(params.values()),
        lr=float(settings.get("learning_rate", 1e-5)),
        weight_decay=float(settings.get("weight_decay", 0.01)),
    )
    scheduler = make_scheduler(optimizer, len(groups), float(settings.get("warmup_ratio", 0.08)))

    baseline_panel = validate(wrapper, val_examples, rank=rank, world_size=world_size)
    history = []
    snapshots = []

    for cursor_idx, group in enumerate(groups, 1):
        wrapper.train()
        lr = optimizer.param_groups[0]["lr"]
        t0 = time.monotonic()
        metrics = optimizer_update(
            wrapper,
            modules,
            train_examples,
            group["indices"],
            optimizer,
            max_grad_norm=float(settings.get("max_grad_norm", 1.0)),
            rank=rank,
            world_size=world_size,
        )
        scheduler.step()
        step_row = {
            "update": cursor_idx,
            "epoch": group["epoch"],
            "examples": len(group["indices"]),
            "lr": lr,
            "seconds": time.monotonic() - t0,
            **metrics,
        }
        history.append(step_row)
        if rank == 0:
            _write_json(run_dir / "history.json", history)
            print(json.dumps(step_row, ensure_ascii=False), flush=True)

        if cursor_idx in snap_map:
            snap_label = snap_map[cursor_idx]
            panel = validate(wrapper, val_examples, rank=rank, world_size=world_size)
            panel.update(snapshot=snap_label, update=cursor_idx, epoch=group["epoch"])
            if rank == 0:
                adapter_dir = run_dir / "snapshots" / snap_label / "main_lora"
                exported = export_adapter(
                    modules,
                    adapter_dir,
                    rank=int(settings.get("rank", 16)),
                    alpha=int(settings.get("alpha", 8)),
                    layers=export_layers,
                    targets=export_targets,
                )
                snap_entry = {
                    "snapshot": snap_label,
                    "update": cursor_idx,
                    "epoch": group["epoch"],
                    "adapter_dir": str(adapter_dir.resolve()),
                    "weights_sha256": _sha256_file(adapter_dir / "adapter_model.safetensors"),
                    "config_sha256": _sha256_file(adapter_dir / "adapter_config.json"),
                    "validation": panel,
                    "export": exported,
                }
                _write_json(adapter_dir / "validation_panel.json", panel)
                snapshots.append(snap_entry)
                print(
                    json.dumps(
                        {
                            "event": "snapshot_exported",
                            "snapshot": snap_label,
                            "update": cursor_idx,
                            "unweighted_macro_ce": panel["unweighted_macro_ce"],
                            "weighted_overall_ce": panel["weighted_overall_ce"],
                            "assistant_final_breakdown": panel["assistant_final_breakdown"],
                            "weights_sha256": snap_entry["weights_sha256"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            if world_size > 1:
                torch.distributed.barrier()

    receipt = {
        "schema_version": 2,
        "status": "completed",
        "selection_policy": settings.get("selection_policy", "gate2_offline_probes_manual_promote"),
        "selected_snapshot": None,  # Explicitly deferred to Gate 2 behavior probes
        "rank": int(settings.get("rank", 16)),
        "alpha": int(settings.get("alpha", 8)),
        "scale": int(settings.get("alpha", 8)) / int(settings.get("rank", 16)),
        "learning_rate": float(settings.get("learning_rate", 1e-5)),
        "weight_decay": float(settings.get("weight_decay", 0.01)),
        "use_sample_weights": bool(settings.get("use_sample_weights", True)),
        "updates": len(groups),
        "epochs_completed": epochs,
        "train_examples": len(train_examples),
        "validation_examples": len(val_examples),
        "data_hashes": data_hashes,
        "baseline_validation": baseline_panel,
        "snapshots": snapshots,
        "training_config": settings,
    }
    if rank == 0:
        _write_json(run_dir / "receipt.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> None:
    import torch
    from .modeling import load_training_model

    parser = argparse.ArgumentParser(description="Run E05 v2 pure-native LoRA training")
    parser.add_argument("--config", required=True, help="Path to train_v2_*.yaml")
    parser.add_argument("--backend", choices=("ddp", "model_parallel"), default="model_parallel")
    args = parser.parse_args(argv)

    cfg, base_dir = load_train_config(Path(args.config))
    settings = cfg["training"]
    data_dir = resolve_path(base_dir, cfg["paths"]["data_dir"])
    run_dir = resolve_path(base_dir, cfg["paths"]["output_dir"])
    model_dir = resolve_path(base_dir, cfg["paths"]["training_model"])

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    try:
        if args.backend == "ddp":
            torch.cuda.set_device(local_rank)
            torch.distributed.init_process_group("nccl")
        train_ex, val_ex, data_hashes = read_v2_dataset(data_dir, bool(settings.get("use_sample_weights", True)))
        wrapper, modules = load_training_model(model_dir, settings, args.backend, local_rank=local_rank)
        receipt = train_loop(
            wrapper,
            modules,
            train_ex,
            val_ex,
            run_dir,
            settings,
            data_hashes,
            rank=rank,
            world_size=world_size,
        )
        if rank == 0:
            print(json.dumps({"status": receipt["status"], "updates": receipt["updates"], "snapshots": [s["snapshot"] for s in receipt["snapshots"]]}, indent=2))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

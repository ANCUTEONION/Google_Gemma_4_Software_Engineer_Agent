"""Task/tool-diverse native-action pilot around the verified four-L4 trainer.

Coverage is separate from the trainer's hash-bound receipt. A budget-limited
pilot is never reported as training the complete eligible data pool.
"""
from collections import Counter
import json
from pathlib import Path
import random


def _identity(example):
    return (example["repo"], example["issue"], example["action_sha256"],
            example.get("observation_sha256", ""))


def _select(examples, max_examples, seed):
    if not isinstance(max_examples, int) or isinstance(max_examples, bool) or max_examples < 1:
        raise ValueError("The sample limit must be a positive integer")
    unique = {}
    for example in examples:
        unique.setdefault(_identity(example), example)
    remaining = [unique[key] for key in sorted(unique)]
    random.Random(seed).shuffle(remaining)
    selected, tools, kinds, tasks = [], Counter(), Counter(), Counter()
    while remaining and len(selected) < max_examples:
        index = min(range(len(remaining)), key=lambda i: (
            tools[remaining[i]["tool_name"]],
            kinds[(remaining[i]["tool_name"], remaining[i].get("command_kind", ""))],
            tasks[(remaining[i]["repo"], remaining[i]["issue"])],
        ))
        example = remaining.pop(index)
        selected.append(example)
        tools[example["tool_name"]] += 1
        kinds[(example["tool_name"], example.get("command_kind", ""))] += 1
        tasks[(example["repo"], example["issue"])] += 1
    return selected


def select_pilot(train, max_examples=160, seed=42):
    """Select without replacement, balancing available tools then tasks."""
    return _select(train, max_examples, seed)


def select_validation(held, max_examples=8, seed=42):
    """Freeze a bounded, tool-diverse panel from repository-held-out data."""
    return _select(held, max_examples, seed)


def _summary(examples):
    return dict(examples=len(examples), unique_examples=len({_identity(e) for e in examples}),
                tasks=len({(e["repo"], e["issue"]) for e in examples}),
                repositories=len({e["repo"] for e in examples}),
                by_tool=dict(sorted(Counter(e["tool_name"] for e in examples).items())),
                context_tokens=sum(len(e["ids"]) for e in examples),
                supervised_tokens=sum(len(e["ids"]) - e["start"] for e in examples))


def _manifest(examples):
    keys = ("repo", "issue", "tool_name", "command_kind", "action_sha256", "observation_sha256",
            "trajectory_id", "turn")
    return [{key: e[key] for key in keys if key in e} for e in examples]


def run_training(model, modules, train, held, output_dir, session_started, config=None):
    """Run one pilot epoch and audit only fully completed optimizer updates."""
    if __package__:
        from . import training
    else:
        import training

    cfg = {**training.DEFAULTS, **(config or {})}
    cfg["epochs"] = 1
    cfg["max_updates"] = min(cfg["max_updates"], 50)
    pilot = select_pilot(train, cfg.get("max_train_examples", 160), cfg["seed"])
    panel = select_validation(held, cfg.get("validation_examples", 8), cfg["seed"])
    groups = list(training.training_groups(len(pilot), epochs=1,
                  accumulation=cfg["accumulation"], max_updates=cfg["max_updates"], seed=cfg["seed"]))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / "training_result.json"
    previous_receipt = receipt_path.read_bytes() if receipt_path.exists() else None
    coverage_path = output_dir / "training_coverage.json"
    report = dict(status="prepared", effective_config=cfg, pool=_summary(train),
                  pilot=_summary(pilot), validation_pool=_summary(held),
                  validation_panel=_summary(panel), pilot_manifest=_manifest(pilot),
                  validation_panel_manifest=_manifest(panel), planned_updates=len(groups),
                  actual=None, coverage=None)
    coverage_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt = None
    try:
        receipt = training.run_training(model, modules, pilot, panel, output_dir, session_started, cfg)
        report["status"] = receipt["status"]
        return receipt
    except BaseException:
        report["status"] = "failed"
        if receipt_path.exists() and receipt_path.read_bytes() != previous_receipt:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        raise
    finally:
        updates = receipt.get("updates") if isinstance(receipt, dict) else None
        if type(updates) is int and 0 <= updates <= len(groups):
            trained = [pilot[index] for group in groups[:updates] for index in group]
            report["completed_updates"] = updates
            report["actual"] = actual = _summary(trained)
            report["trained_manifest"] = _manifest(trained)
            pool = report["pool"]
            report["coverage"] = {
                key: actual[numerator] / pool[denominator] if pool[denominator] else 0.0
                for key, numerator, denominator in (
                    ("example_fraction", "unique_examples", "unique_examples"),
                    ("task_fraction", "tasks", "tasks"),
                    ("repository_fraction", "repositories", "repositories"),
                    ("supervised_token_fraction", "supervised_tokens", "supervised_tokens"))}
            report["coverage"]["by_tool"] = {
                tool: dict(trained=actual["by_tool"].get(tool, 0), available=available,
                           fraction=actual["by_tool"].get(tool, 0) / available)
                for tool, available in pool["by_tool"].items()}
        coverage_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

"""Bounded two-epoch LoRA training with complete, FP32 resumable checkpoints.

Only adapter weights and optimizer/runtime state are saved. The caller reloads
the same frozen base and supplies the same frozen examples and input identity.
Time limits are cooperative: an in-flight CUDA operation cannot be preempted.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch

if __package__:
    from . import training
else:
    import training

completion_loss = training.completion_loss
load_training_model = training.load_training_model
LoraLinear = training.LoraLinear
inject_lora = training.inject_lora

DEFAULTS = dict(rank=16, alpha=8, learning_rate=2e-5, min_learning_rate=2e-6,
                accumulation=4, epochs=2, max_updates=200, seed=42,
                session_hours=11.0, total_hours=15.0, reserve_minutes=30,
                final_reserve_minutes=45, validation_examples=16,
                attention_chunk=2048)
VALIDATION_LABEL = "fixed-panel completion loss; no solve validation"


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _example_manifest(examples):
    """Audit frozen examples without recording session-specific input paths."""
    keys = ("repo", "issue", "tier", "category", "tool_name", "action_sha256", "turn")
    rows = []
    for example in examples:
        row = {key: example.get(key) for key in keys}
        source = example.get("source_file")
        row.update(source_file=str(source).replace("\\", "/").rsplit("/", 1)[-1] if source else None,
                   ids_sha256=_hash(example["ids"]), start=example["start"])
        rows.append(row)
    return rows


def _config(config):
    if set(config or {}) - set(DEFAULTS):
        raise ValueError("Unknown mixed-training configuration keys")
    cfg = {**DEFAULTS, **(config or {})}
    for key, maximum in (("epochs", 2), ("max_updates", 200), ("validation_examples", 16)):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= maximum:
            raise ValueError(f"{key} must be an integer in [1, {maximum}]")
    if cfg["accumulation"] != 4 or type(cfg["seed"]) is not int:
        raise ValueError("Use accumulation=4 and an integer seed")
    if not 0 < cfg["session_hours"] <= 11 or cfg["total_hours"] != 15:
        raise ValueError("Session limit is 11 hours and cumulative limit is 15 hours")
    if cfg["reserve_minutes"] != 30 or cfg["final_reserve_minutes"] != 45:
        raise ValueError("Reserve 30 minutes per session and 45 minutes globally")
    if cfg["learning_rate"] != 2e-5 or cfg["min_learning_rate"] != 2e-6:
        raise ValueError("The approved learning-rate peak/floor are 2e-5/2e-6")
    if type(cfg["rank"]) is not int or cfg["rank"] <= 0 or cfg["alpha"] <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    return cfg


def build_groups(size, epochs=2, accumulation=4, max_updates=200, seed=42):
    """Freeze separate shuffles of the same dataset, with short epoch tails."""
    rng = random.Random(seed)
    orders, groups = [], []
    for epoch in range(1, epochs + 1):
        order = list(range(size))
        rng.shuffle(order)
        orders.append(order)
        for start in range(0, size, accumulation):
            if len(groups) < max_updates:
                groups.append(dict(epoch=epoch, indices=order[start:start + accumulation]))
    return orders, groups


def learning_rate(step, total_updates, peak=2e-5, floor=2e-6):
    """One continuous warmup (5%) and cosine schedule, including resumed steps."""
    warmup = max(1, math.ceil(0.05 * total_updates))
    if step <= warmup:
        return peak * step / warmup
    progress = min(1.0, (step - warmup) / max(1, total_updates - warmup))
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def _parameters(modules):
    return {f"{name}.lora_{part}.weight": getattr(layer, "lora_" + part).weight
            for name, layer in sorted(modules.items()) for part in ("A", "B")}


def _rng_state():
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same CUDA RNG device count")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def save_checkpoint(directory, modules, optimizer, state, invariants):
    """Atomically save FP32 masters, AdamW, next group, RNG and experiment hashes.

    Epoch exports travel with each checkpoint so an epoch-1 recommendation
    survives copying just this directory into the next Kaggle session.
    """
    started = time.monotonic()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {**state, "format_version": 1, "invariants": invariants,
               "invariants_sha256": _hash(invariants), "rng": _rng_state(),
               "lora": _cpu(_parameters(modules)), "optimizer": _cpu(optimizer.state_dict())}
    if any(value.dtype != torch.float32 for value in payload["lora"].values()):
        raise ValueError("Resume checkpoints require unrounded FP32 LoRA masters")
    payload["epoch_adapters"] = []
    for row in state.get("epoch_adapters", []):
        source = Path(row["adapter_dir"])
        if not source.is_absolute():
            source = directory / source
        relative = Path("epoch_adapters") / source.parent.name / source.name
        target = directory / relative
        if source.resolve() != target.resolve():
            shutil.copytree(source, target, dirs_exist_ok=True)
        payload["epoch_adapters"].append({**row, "adapter_dir": relative.as_posix()})
    temporary = directory / "resume_state.pt.tmp"
    torch.save(payload, temporary)
    temporary.replace(directory / "resume_state.pt")
    digest = hashlib.sha256((directory / "resume_state.pt").read_bytes()).hexdigest()
    # Include CPU transfer, epoch copying, serialization and hashing overhead.
    elapsed = state["cumulative_seconds"] + time.monotonic() - started
    _write_json(directory / "checkpoint_manifest.json", dict(
        format_version=1, state_sha256=digest, invariants_sha256=_hash(invariants),
        cursor=state["cursor"], cumulative_seconds=elapsed,
        next_group=invariants["groups"][state["cursor"]] if state["cursor"] < len(invariants["groups"]) else None))
    return str(directory.resolve())


def load_checkpoint(directory, modules, optimizer, invariants):
    """Load a locally trusted checkpoint, rejecting changed inputs before mutation."""
    directory = Path(directory)
    manifest = json.loads((directory / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    path = directory / "resume_state.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["state_sha256"]:
        raise ValueError("Checkpoint state integrity hash differs")
    state = torch.load(path, map_location="cpu", weights_only=False)
    expected = _hash(invariants)
    if (state.get("format_version") != 1 or state["invariants"] != invariants or
            state["invariants_sha256"] != expected or manifest["invariants_sha256"] != expected):
        raise ValueError("Resume invariant/input identity mismatch; start a new experiment")
    parameters = _parameters(modules)
    if state["lora"].keys() != parameters.keys():
        raise ValueError("Resume LoRA module keys differ")
    for name, parameter in parameters.items():
        saved = state["lora"][name]
        if saved.dtype != torch.float32 or saved.shape != parameter.shape or not torch.isfinite(saved).all():
            raise ValueError(f"Invalid FP32 resume tensor: {name}")
    if not 0 <= state["cursor"] <= len(invariants["groups"]):
        raise ValueError("Invalid next-group cursor")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state["lora"][name].to(parameter))
    optimizer.load_state_dict(state["optimizer"])
    # AdamW.load_state_dict places momentum on each sharded parameter's device;
    # leave the non-capturable scalar step on CPU as required by PyTorch.
    for parameter, values in optimizer.state.items():
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in values:
                values[name] = values[name].to(parameter.device)
    state["cumulative_seconds"] = max(state["cumulative_seconds"], manifest["cumulative_seconds"])
    state["epoch_adapters"] = [{**row, "adapter_dir": str((directory / row["adapter_dir"]).resolve())}
                               for row in state["epoch_adapters"]]
    _restore_rng(state["rng"])
    return state


def finalize_session(checkpoint_dir, session_started, prior_cumulative_seconds, session_hours=11.0):
    """Charge post-training packaging time while the GPUs remain allocated.

    Call after packaging, with the same pre-model-load monotonic start and the
    trainer receipt's prior_cumulative_seconds. No model or GPU is needed here.
    Accounting is saved even on an overrun; an overrun raises instead of issuing
    a passing finalization receipt.
    """
    if not 0 < session_hours <= 11 or prior_cumulative_seconds < 0:
        raise ValueError("Invalid session accounting limits")
    directory = Path(checkpoint_dir)
    path = directory / "resume_state.pt"
    manifest_path = directory / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["state_sha256"]:
        raise ValueError("Checkpoint state integrity hash differs")
    state = torch.load(path, map_location="cpu", weights_only=False)
    state["cumulative_seconds"] = max(state["cumulative_seconds"], manifest["cumulative_seconds"],
                                      prior_cumulative_seconds + time.monotonic() - session_started)
    temporary = directory / "resume_state.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(path)
    manifest["state_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    session_seconds = time.monotonic() - session_started
    cumulative = max(state["cumulative_seconds"], prior_cumulative_seconds + session_seconds)
    manifest["cumulative_seconds"] = cumulative
    _write_json(manifest_path, manifest)
    result = dict(status="passed", cumulative_seconds=cumulative, session_seconds=session_seconds,
                  prior_cumulative_seconds=prior_cumulative_seconds, elapsed_minutes=cumulative / 60)
    if session_seconds >= session_hours * 3600 or cumulative >= DEFAULTS["total_hours"] * 3600:
        for receipt in (directory / "epoch_adapters").rglob("training_receipt.json"):
            receipt.unlink(missing_ok=True)
        _write_json(directory / "session_finalization.json", {**result, "status": "failed"})
        raise RuntimeError("Cumulative/session GPU budget reached during post-training packaging")
    _write_json(directory / "session_finalization.json", result)
    return result


@torch.no_grad()
def roundtrip_preserving_fp32(modules, directory, **kwargs):
    """The shared BF16 probe mutates weights: always restore all FP32 masters."""
    parameters = _parameters(modules)
    masters = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    model = kwargs.get("model")
    was_training = model.training if model is not None else None
    rng = _rng_state()
    try:
        return training.roundtrip_adapter(modules, directory, **kwargs)
    finally:
        for name, parameter in parameters.items():
            parameter.copy_(masters[name])
        _restore_rng(rng)
        if model is not None:
            model.train(was_training)


def run_training(model, modules, train, held, output_dir, session_started,
                 config=None, resume_from=None, input_identity=None):
    cfg = _config(config)
    if not train or len(train) > 400 or not held:
        raise ValueError("Use a frozen nonempty dataset of <=400 examples and a fixed held-out panel")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = _parameters(modules)
    train_ids = {id(value) for value in params.values()}
    if not params or any(p.requires_grad != (id(p) in train_ids) for p in model.parameters()):
        raise ValueError("Only LoRA A/B parameters may be trainable")
    if any(p.dtype != torch.float32 for p in params.values()):
        raise ValueError("Training requires FP32 LoRA masters")
    if any(layer.rank != cfg["rank"] or layer.alpha != cfg["alpha"] for layer in modules.values()):
        raise ValueError("Configured rank/alpha differ from the training modules")
    orders, groups = build_groups(len(train), cfg["epochs"], cfg["accumulation"],
                                  cfg["max_updates"], cfg["seed"])
    panel = held[:cfg["validation_examples"]]
    train_manifest, validation_manifest = _example_manifest(train), _example_manifest(panel)
    invariant_config = {key: value for key, value in cfg.items() if key != "session_hours"}
    invariants = dict(config=invariant_config, config_sha256=_hash(invariant_config),
                      train_sha256=_hash(train), held_sha256=_hash(held), panel_sha256=_hash(panel),
                      train_manifest=train_manifest, train_manifest_sha256=_hash(train_manifest),
                      validation_manifest=validation_manifest, validation_manifest_sha256=_hash(validation_manifest),
                      input_identity=input_identity, input_identity_sha256=_hash(input_identity),
                      orders=orders, groups=groups, orders_sha256=_hash(orders), groups_sha256=_hash(groups),
                      modules={name: list(p.shape) for name, p in params.items()})
    optimizer = torch.optim.AdamW(list(params.values()), lr=cfg["learning_rate"], weight_decay=0.0)
    state = dict(cursor=0, history=[], epoch_adapters=[], checkpoint_seconds=[], cumulative_seconds=0.0,
                 held_out_loss_before=None, validation_runs={"before": 0, "epoch1": 0, "final": 0})
    if resume_from is not None:
        state = load_checkpoint(resume_from, modules, optimizer, invariants)
        # Kaggle attaches prior outputs under read-only /kaggle/input. Keep
        # every returned candidate writable for receipts and packaging files.
        for row in state["epoch_adapters"]:
            source = Path(row["adapter_dir"])
            target = output_dir / "epoch_adapters" / source.parent.name / source.name
            if source.resolve() != target.resolve():
                shutil.copytree(source, target, dirs_exist_ok=True)
            row["adapter_dir"] = str(target.resolve())
    prior_elapsed = state["cumulative_seconds"]
    session_deadline = session_started + cfg["session_hours"] * 3600
    global_deadline = session_started + cfg["total_hours"] * 3600 - prior_elapsed
    training_deadline = min(session_deadline - cfg["reserve_minutes"] * 60,
                            global_deadline - cfg["final_reserve_minutes"] * 60)
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    checkpoint_dirs = []
    stop_reason = "epoch_or_update_limit"

    def elapsed():
        return prior_elapsed + time.monotonic() - session_started

    def check_budget():
        if time.monotonic() >= min(session_deadline, global_deadline):
            raise RuntimeError("Cumulative/session GPU budget reached; no passing receipt will be issued")

    def progress(event="training_progress"):
        # Group timers exclude model loading, validation, export and checkpoints.
        # Require two completed measured updates; this is a coarse forecast,
        # not a guarantee about an in-flight CUDA operation or a longer example.
        recent = [row["update_seconds"] for row in state["history"][-10:]
                  if row.get("update_seconds", 0) > 0]
        seconds = sum(recent) / len(recent) if len(recent) >= 2 else None
        saves = state.get("checkpoint_seconds", [])[-3:]
        save_seconds = max(saves, default=0.0)
        now = time.monotonic()
        training_remaining = max(0.0, training_deadline - now)
        global_remaining = max(0.0, global_deadline - now)
        remaining = len(groups) - state["cursor"]
        affordable = min(remaining, math.floor(max(0, training_remaining - save_seconds) / seconds)) if seconds else None
        global_affordable = min(remaining, math.floor(max(0, global_remaining - cfg["final_reserve_minutes"] * 60
                                                        - save_seconds) / seconds)) if seconds else None
        last = state["history"][-1] if state["history"] else {}
        return dict(event=event, update=state["cursor"], epoch=last.get("epoch"),
                    loss=last.get("loss"), lr=last.get("lr"), recent_update_seconds=seconds,
                    checkpoint_estimate_seconds=save_seconds, checkpoint_estimate_measured=bool(saves),
                    estimated_remaining_seconds=remaining * seconds + math.ceil(remaining / 10) * save_seconds if seconds else None,
                    estimated_next_update_and_checkpoint_seconds=seconds + save_seconds if seconds else None,
                    estimated_updates_before_training_deadline=affordable,
                    estimated_updates_within_total_budget=global_affordable,
                    estimated_total_updates_this_session=state["cursor"] + affordable if affordable is not None else None,
                    planned_updates=len(groups), training_remaining_seconds=training_remaining,
                    session_remaining_seconds=max(0.0, session_deadline - now),
                    cumulative_remaining_seconds=global_remaining, cumulative_seconds=elapsed())

    def print_progress(metrics):
        keys = ("event", "update", "epoch", "loss", "lr", "recent_update_seconds",
                "checkpoint_estimate_seconds", "estimated_remaining_seconds",
                "estimated_next_update_and_checkpoint_seconds", "estimated_total_updates_this_session",
                "training_remaining_seconds", "cumulative_remaining_seconds")
        compact = {key: round(metrics[key], 3) if key.endswith("seconds") and metrics[key] is not None
                   else metrics[key] for key in keys}
        print(json.dumps(compact), flush=True)

    @torch.no_grad()
    def validate(label):
        rng, was_training = _rng_state(), model.training
        try:
            model.eval()
            values = []
            for example in panel:
                check_budget()
                values.append(float(completion_loss(model, example, softcap)))
                check_budget()
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite fixed-panel validation loss")
            state["validation_runs"][label] += 1
            return sum(values) / len(values)
        finally:
            _restore_rng(rng)
            model.train(was_training)

    def checkpoint():
        check_budget()
        started = time.monotonic()
        state["cumulative_seconds"] = elapsed()
        directory = save_checkpoint(output_dir / "checkpoints" / f"update_{state['cursor']:04d}",
                                    modules, optimizer, state, invariants)
        if directory not in checkpoint_dirs:
            checkpoint_dirs.append(directory)
        state.setdefault("checkpoint_seconds", []).append(time.monotonic() - started)
        check_budget()
        return directory

    def adapter_snapshot(epoch, complete, label):
        check_budget()
        directory = output_dir / "epoch_adapters" / f"epoch{epoch}{'' if complete else '_partial'}" / "main_lora"
        training.export_adapter(modules, directory, cfg["rank"], cfg["alpha"])
        check_budget()
        roundtrip = roundtrip_preserving_fp32(modules, directory, model=model, example=train[0])
        check_budget()
        loss = validate(label)
        visited = [i for g in groups[:state["cursor"]] for i in g["indices"]]
        row = dict(epoch=epoch, complete=complete, updates=state["cursor"],
                   adapter_dir=str(directory.resolve()), fixed_panel_loss=loss,
                   examples_seen=len(visited), unique_examples_seen=len(set(visited)),
                   supervised_tokens_seen=sum(len(train[i]["ids"]) - train[i]["start"] for i in visited),
                   weights_sha256=hashlib.sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest(),
                   roundtrip=roundtrip)
        check_budget()
        _write_json(directory / "training_receipt.json", dict(
            status="passed", updates=row["updates"], examples_seen=row["examples_seen"],
            unique_examples_seen=row["unique_examples_seen"], supervised_tokens_seen=row["supervised_tokens_seen"],
            config=cfg, adapter_epoch=epoch, adapter_epoch_complete=complete,
            held_out_loss_before=state["held_out_loss_before"], held_out_loss_after=loss,
            held_out_examples_evaluated=len(panel), validation_label=VALIDATION_LABEL,
            roundtrip_passed=True, roundtrip=roundtrip, weights_sha256=row["weights_sha256"],
            invariants_sha256=_hash(invariants), base_frozen=True, gradients_checked=True,
            cumulative_seconds=elapsed(), leaderboard_improvement_verified=False))
        # A resumed partial replaces the earlier partial at that epoch; complete
        # earlier epochs remain candidates and travel inside resume checkpoints.
        state["epoch_adapters"] = [r for r in state["epoch_adapters"] if r["epoch"] != epoch] + [row]
        return row

    try:
        check_budget()
        if state["held_out_loss_before"] is None:
            state["held_out_loss_before"] = validate("before")
        model.train()
        while state["cursor"] < len(groups):
            if time.monotonic() >= training_deadline:
                stop_reason = "wall_time_budget"
                break
            forecast = progress("training_forecast_stop")
            needed = forecast["estimated_next_update_and_checkpoint_seconds"]
            if needed is not None and needed > forecast["training_remaining_seconds"]:
                stop_reason = "estimated_next_update_and_checkpoint_exceed_budget"
                state["history"][-1]["forecast_stop"] = forecast
                _write_json(output_dir / "training_history.json", state["history"])
                print_progress(forecast)
                break
            group_started = time.monotonic()
            group = groups[state["cursor"]]
            indices = group["indices"]
            group_rng = _rng_state()
            lr = learning_rate(state["cursor"] + 1, len(groups), cfg["learning_rate"], cfg["min_learning_rate"])
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index in indices:
                if time.monotonic() >= training_deadline:
                    break
                loss = completion_loss(model, train[index], softcap)
                check_budget()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                if time.monotonic() >= training_deadline:
                    break
                (loss / len(indices)).backward()
                check_budget()
                losses.append(float(loss.detach()))
            if len(losses) != len(indices) or time.monotonic() >= training_deadline:
                optimizer.zero_grad(set_to_none=True)
                _restore_rng(group_rng)
                stop_reason = "wall_time_budget_partial_batch_discarded"
                break
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params.values()):
                raise ValueError("Missing/nonfinite adapter gradients")
            if any(p.grad is not None for p in model.parameters() if id(p) not in train_ids):
                raise ValueError("Frozen base received gradients")
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
            # This is the only commit point. Recheck after clipping, before AdamW.
            if time.monotonic() >= training_deadline:
                optimizer.zero_grad(set_to_none=True)
                _restore_rng(group_rng)
                stop_reason = "wall_time_budget_partial_batch_discarded"
                break
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if not any(torch.count_nonzero(layer.lora_B.weight).item() for layer in modules.values()):
                raise ValueError("Optimizer did not change the zero-initialized LoRA B weights")
            state["cursor"] += 1
            visited = [index for g in groups[:state["cursor"]] for index in g["indices"]]
            state["history"].append(dict(update=state["cursor"], epoch=group["epoch"],
                examples=len(visited), unique_examples=len(set(visited)),
                supervised_tokens=sum(len(train[i]["ids"]) - train[i]["start"] for i in visited),
                loss=sum(losses) / len(losses), lr=lr, grad_norm=float(norm), cumulative_seconds=elapsed()))
            state["history"][-1]["update_seconds"] = time.monotonic() - group_started
            epoch_end = sum(g["epoch"] == group["epoch"] for g in groups[:state["cursor"]]) == math.ceil(len(train) / 4)
            if state["cursor"] <= 3 or state["cursor"] % 10 == 0 or epoch_end:
                metrics = progress()
                state["history"][-1]["progress"] = metrics
                print_progress(metrics)
            _write_json(output_dir / "training_history.json", state["history"])
            if epoch_end and group["epoch"] == 1:
                adapter_snapshot(1, True, "epoch1")
            if state["cursor"] % 10 == 0 or epoch_end:
                checkpoint()
        # Save before validation/export too: even a late probe failure leaves a
        # complete unrounded training state available for continuation.
        checkpoint_dir = checkpoint()
        if not state["cursor"]:
            raise RuntimeError("No optimizer update completed inside the reserved training budget")
        last_epoch = groups[state["cursor"] - 1]["epoch"]
        epoch_count = sum(g["epoch"] == last_epoch for g in groups[:state["cursor"]])
        complete = epoch_count == math.ceil(len(train) / 4)
        # Epoch 1 is validated at its boundary; final always validates the final
        # adapter, including a fully completed one-epoch run.
        adapter_snapshot(last_epoch, complete, "final")
        choices = state["epoch_adapters"]
        recommended = min(choices, key=lambda row: row["fixed_panel_loss"])
        visited = [i for g in groups[:state["cursor"]] for i in g["indices"]]
        full_epochs = sum(sum(g["epoch"] == epoch for g in groups[:state["cursor"]]) == math.ceil(len(train) / 4)
                          for epoch in range(1, cfg["epochs"] + 1))
        receipt = dict(status="passed", updates=state["cursor"], planned_updates=len(groups),
                       epochs_completed=full_epochs, partial_epoch=None if complete else last_epoch,
                       examples_seen=len(visited), unique_examples_seen=len(set(visited)),
                       supervised_tokens_seen=sum(len(train[i]["ids"]) - train[i]["start"] for i in visited),
                       train_examples=len(train), held_out_examples=len(held), held_out_examples_evaluated=len(panel),
                       held_out_loss_before=state["held_out_loss_before"], held_out_loss_after=choices[-1]["fixed_panel_loss"],
                       validation_label=VALIDATION_LABEL, validation_runs=state["validation_runs"],
                       leaderboard_improvement_verified=False, base_frozen=True, gradients_checked=True,
                       roundtrip_passed=True, roundtrip=recommended["roundtrip"], weights_sha256=recommended["weights_sha256"],
                       config=cfg, history=state["history"], epoch_adapters=choices,
                       recommended_adapter=recommended["adapter_dir"], checkpoint_dir=checkpoint_dir,
                       checkpoint_dirs=checkpoint_dirs, stop_reason=stop_reason,
                       invariants_sha256=_hash(invariants), cumulative_seconds=elapsed(),
                       prior_cumulative_seconds=prior_elapsed,
                       session_seconds=time.monotonic() - session_started, elapsed_minutes=elapsed() / 60)
        check_budget()
        for row in choices:
            own = {**receipt, "weights_sha256": row["weights_sha256"], "roundtrip": row["roundtrip"],
                   "updates": row["updates"], "held_out_loss_after": row["fixed_panel_loss"],
                   "examples_seen": row["examples_seen"], "unique_examples_seen": row["unique_examples_seen"],
                   "supervised_tokens_seen": row["supervised_tokens_seen"],
                   "history": [r for r in state["history"] if r["update"] <= row["updates"]],
                   "epochs_completed": row["epoch"] if row["complete"] else row["epoch"] - 1,
                   "partial_epoch": None if row["complete"] else row["epoch"],
                   "adapter_epoch": row["epoch"], "adapter_epoch_complete": row["complete"]}
            _write_json(Path(row["adapter_dir"]) / "training_receipt.json", own)
        # Re-save after all validation, roundtrip, exports and receipt work. This
        # accounts for GPU time from before model loading through finalization.
        checkpoint_dir = checkpoint()
        receipt.update(checkpoint_dir=checkpoint_dir, cumulative_seconds=elapsed(),
                       session_seconds=time.monotonic() - session_started, elapsed_minutes=elapsed() / 60)
        check_budget()
        _write_json(output_dir / "training_result.json", receipt)
        check_budget()
        return receipt
    except BaseException as error:
        optimizer.zero_grad(set_to_none=True)
        for row in state["epoch_adapters"]:
            # Only invalidate this session's receipts, preserving prior artifacts.
            path = Path(row["adapter_dir"])
            if output_dir.resolve() in path.resolve().parents:
                (path / "training_receipt.json").unlink(missing_ok=True)
        for directory in checkpoint_dirs:
            for path in (Path(directory) / "epoch_adapters").rglob("training_receipt.json"):
                path.unlink(missing_ok=True)
        _write_json(output_dir / "training_result.json", dict(status="failed", updates=state["cursor"],
                    error=repr(error), submission_ready=False, cumulative_seconds=elapsed()))
        raise

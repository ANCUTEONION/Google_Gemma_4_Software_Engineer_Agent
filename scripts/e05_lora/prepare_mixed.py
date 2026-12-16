"""CPU-only, repository-disjoint mixed action preparation. Never execute data.

Native served IDs are immutable. External prefixes alone are encoded; the
published completion IDs are appended unchanged. Recovery is an evidence-backed
category, separate from ordinary native and source-success external actions.
"""
from collections import Counter, defaultdict
import difflib
import hashlib
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from .prepare_actions import TOOLS, _command_kind, _hash, _qualified_args, _result_ok, _stable_submission
    from .prepare_data import _canonical_repository, _summary, make_labels
else:
    from prepare_actions import TOOLS, _command_kind, _hash, _qualified_args, _result_ok, _stable_submission
    from prepare_data import _canonical_repository, _summary, make_labels


FILES = {"lora_native_resolved.jsonl": "native_resolved", "lora_external_A.jsonl": "external_A",
         **{f"lora_external_B.part{i:03d}.jsonl": "external_B" for i in range(4)}}
CATEGORIES = ("native", "external", "recovery")
ALIASES = {"tiangolo/fastapi": "fastapi/fastapi", "willmcgugan/rich": "textualize/rich",
           "kennethreitz/requests": "psf/requests", "stummjr/flake8-scrapy": "scrapy/scrapy-lint"}
WRAPPER_PREFIX = '__public_sft_output="$(cd /workspace && (\n'
WRAPPER_SUFFIX = '\n) 2>&1)"\n__public_sft_exit=$?\nprintf \'%s\' "$__public_sft_output"\nexit "$__public_sft_exit"'


def _mixed_args(name, args):
    qualified = _qualified_args(name, args)
    if qualified or name != "run_command" or not isinstance(args, dict) or set(args) != {"command"}:
        return qualified
    command = args["command"]
    if not isinstance(command, str) or not command.startswith(WRAPPER_PREFIX) or not command.endswith(WRAPPER_SUFFIX):
        return None
    payload = command[len(WRAPPER_PREFIX):-len(WRAPPER_SUFFIX)]
    if payload.startswith("cd /workspace && "):
        payload = payload[len("cd /workspace && "):]
    kind = _command_kind(payload)
    return dict(args, command_kind=kind) if kind else None


def _repo(value):
    canonical = _canonical_repository(value)
    return ALIASES.get(canonical, canonical)


def _object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _turns(record, native):
    """Pair adapted messages with their existing saved assistant-turn records."""
    examples = record.get("sft_examples", [])
    if native:
        observations = {}
        for i, ex in enumerate(examples):
            for message in ex.get("request", {}).get("messages", []):
                if message.get("role") == "tool" and message.get("tool_call_id"):
                    observations.setdefault(message["tool_call_id"], (i, _object(message.get("content"))))
        for i, ex in enumerate(examples):
            calls = ex.get("response_message", {}).get("tool_calls") or []
            call = calls[0] if len(calls) == 1 else {}
            at, result = observations.get(call.get("id"), (-1, None))
            yield i, ex, calls, result if at > i else None, ex.get("request", {}).get("tools")
    else:
        messages = record.get("messages", [])
        assistants = [(i, m) for i, m in enumerate(messages) if m.get("role") == "assistant"]
        if len(assistants) != len(examples):
            raise ValueError("External messages/sft_examples alignment mismatch")
        observations = {}
        for i, message in enumerate(messages):
            if message.get("role") == "tool" and message.get("tool_call_id"):
                observations.setdefault(message["tool_call_id"], (i, _object(message.get("content"))))
        for turn, ((position, message), ex) in enumerate(zip(assistants, examples)):
            calls = message.get("tool_calls") or []
            call = calls[0] if len(calls) == 1 else {}
            at, result = observations.get(call.get("id"), (-1, None))
            yield turn, ex, calls, result if at > position else None, record.get("tools")


def _details(result):
    return result.get("details") if isinstance(result.get("details"), dict) else result


def _error(result):
    if not isinstance(result, dict):
        return False
    return (result.get("status") in {"error", "failed", "failure"}
            or any(result.get(k) for k in ("error", "error_type", "error_message"))
            or result.get("success") is False or _details(result).get("exit_code", 0) not in (0, None)
            or result.get("occurrences") == 0)


def _full_read(args, result):
    """Only explicit, untruncated whole-file observations can prove replacement."""
    if not args or not isinstance(result, dict) or not _result_ok("read_file", result):
        return None
    content = result.get("content")
    if (not isinstance(content, str) or result.get("is_truncated") is not False
            or result.get("start_line") != 1 or type(result.get("total_lines")) is not int
            or result.get("end_line") != result["total_lines"]
            or len(content.splitlines()) != result["total_lines"]):
        return None
    if result.get("filepath") and _qualified_args("read_file", {"filepath": result["filepath"]}) != {"filepath": args["filepath"]}:
        return None
    return content


def _test_output(result, passed):
    if not isinstance(result, dict):
        return False
    details = _details(result)
    text = "\n".join(str(details.get(k, "")) for k in ("stdout", "stderr"))
    if re.search(r"ImportError|ModuleNotFoundError|SyntaxError|during collection|ERROR collecting|command not found|no tests ran", text, re.I):
        return False
    if passed:
        return details.get("exit_code") == 0 and bool(re.search(r"\b[1-9]\d* passed\b|Ran [1-9]\d* tests?[^\n]*\n\s*OK\b", text)) and not re.search(r"\b[1-9]\d* (?:failed|errors?)\b", text)
    return details.get("exit_code") == 1 and bool(re.search(r"\b[1-9]\d* failed\b|FAILED \(failures=[1-9]", text)) and not re.search(r"\b[1-9]\d* errors?\b", text)


def _error_in_conditioning(record, ex, native, evidence):
    messages = ex.get("request", {}).get("messages", []) if native else record.get("messages", [])
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") != evidence["error_call_id"]:
            continue
        content = message.get("content")
        if _hash(_object(content)) != evidence["error_observation_sha256"]:
            continue
        if native:
            return True
        raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if raw and raw in ex.get("prefix", ""):
            return True
    return False


def _recovery(name, args, result, history, file_state):
    """Return reproducible evidence, never infer recovery from task success."""
    for previous in reversed(history):
        if previous["name"] != name or previous.get("recovered") or not _error(previous["result"]):
            continue
        before, failed = previous["args"], previous["result"]
        if not isinstance(before, dict):
            continue
        evidence = {"error_call_id": previous["call_id"], "error_turn": previous["turn"],
                    "error_observation_sha256": _hash(failed), "success_observation_sha256": _hash(result)}
        if name == "read_file":
            old_path, new_path = before.get("filepath"), args["filepath"]
            if not isinstance(old_path, str):
                continue
            # A missing path with a duplicated directory or embedded schema text
            # can be linked to the same actual file, not an arbitrary later read.
            clean = old_path.split("`", 1)[0].removeprefix("/workspace/")
            parts = clean.split("/")
            unduplicated = "/".join(p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1])
            same_file = clean == new_path or unduplicated == new_path
            changed = before != args
            error_text = str(failed.get("error_message", ""))
            actual = _qualified_args("read_file", {"filepath": result.get("filepath")})
            source_range = re.fullmatch(
                r"ERROR:\s*Invalid `view_range` parameter: \[(\d+), (\d+)\]\. Its second element `(\d+)` "
                r"should be smaller than the number of lines in the file: `(\d+)`\.?\s*",
                str(failed.get("source_observation", "")))
            if (source_range and failed.get("observations_replayed") is False
                    and old_path.removeprefix("/workspace/") == new_path and actual
                    and actual["filepath"] == new_path and before.get("start_line") == int(source_range[1])
                    and before.get("end_line") == int(source_range[2]) == int(source_range[3])
                    and int(source_range[2]) > int(source_range[4]) == result.get("total_lines")
                    and type(result.get("start_line")) is int and type(result.get("end_line")) is int
                    and 1 <= result["start_line"] <= result["end_line"] <= result["total_lines"]
                    and args.get("start_line", 1) == result["start_line"]
                    and args.get("end_line", result["end_line"]) == result["end_line"]
                    and result.get("is_truncated") is False and isinstance(result.get("content"), str)
                    and len(result["content"].splitlines()) == result["end_line"] - result["start_line"] + 1):
                return dict(evidence, kind="verified_read_range_correction", scope="tool_contract",
                            filepath=new_path, total_lines=result["total_lines"],
                            captured_content_sha256=_hash(result["content"]))
            if (same_file and changed and re.search(r"not found|no such file|invalid|schema|argument", error_text, re.I)
                    and failed.get("error_type") in {"FileReadError", "ValidationError", "ToolArgumentError"}
                    and actual and actual["filepath"] == new_path and isinstance(result.get("content"), str)
                    and result["content"]):
                return dict(evidence, kind="verified_read_correction", scope="tool_contract",
                            failed_filepath=old_path, recovered_filepath=new_path,
                            captured_content_sha256=_hash(result["content"]))
        elif name == "edit_file" and isinstance(before.get("filepath"), str) and before["filepath"].removeprefix("/workspace/") == args["filepath"]:
            state = previous.get("file_state")
            if (not isinstance(state, str) or state != file_state.get(args["filepath"])
                    or not isinstance(before.get("old_string"), str) or before["old_string"] in state
                    or before.get("new_string") != args["new_string"] or state.count(args["old_string"]) != 1
                    or not re.search(r"old_string.*not found|no match|not.*found", str(failed.get("error_message", "")), re.I)):
                continue
            updated = state.replace(args["old_string"], args["new_string"], 1)
            expected = list(difflib.unified_diff(state.splitlines(), updated.splitlines(), lineterm=""))
            changes = [line for line in expected if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
            captured_diff = result.get("diff") or result.get("unified_diff")
            if isinstance(captured_diff, str) and changes and all(line in captured_diff.splitlines() for line in changes):
                return dict(evidence, kind="verified_replacement", scope="captured_file_and_diff",
                            filepath=args["filepath"], file_state_sha256=_hash(state),
                            predicted_file_sha256=_hash(updated), diff_sha256=_hash(captured_diff))
        elif (name == "run_command" and args.get("command_kind") == "verify"
              and before.get("command") == args["command"]
              and _test_output(failed, False) and _test_output(result, True)):
            return dict(evidence, kind="targeted_test_fail_then_pass", scope="recorded_targeted_tests",
                        command=args["command"])
    return None


def _coverage(examples):
    result = _summary(examples)
    result["by_category"] = {k: _summary([e for e in examples if e["category"] == k]) for k in CATEGORIES}
    result["category_ratios"] = {k: result["by_category"][k]["examples"] / len(examples) if examples else 0 for k in CATEGORIES}
    result["by_tier"] = dict(Counter(e["tier"] for e in examples))
    result["by_tool"] = dict(Counter(e["tool_name"] for e in examples))
    result["recovery_evidence"] = dict(Counter(e["evidence"]["kind"] for e in examples if e["category"] == "recovery"))
    return result


def _balanced(examples, limit, seed):
    """Round-robin tasks before taking a second action from any one task."""
    shuffled = sorted(examples, key=lambda e: (e["repo"], e["issue"], e["action_sha256"]))
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    tasks = defaultdict(list)
    for ex in shuffled:
        tasks[(ex["repo"], ex["issue"].lower())].append(ex)
    selected = []
    while tasks and len(selected) < limit:
        for key in list(tasks):
            selected.append(tasks[key].pop())
            if not tasks[key]:
                del tasks[key]
            if len(selected) == limit:
                break
    return selected


def _validation_order(examples, seed):
    """Put a deterministic diverse panel first for the trainer's held[:16]."""
    remaining = sorted(examples, key=lambda e: (e["repo"], e["issue"], e["action_sha256"]))
    random.Random(seed).shuffle(remaining)
    panel, seen = [], set()
    def features(ex):
        return (("category", ex["category"]), ("tier", ex["tier"]),
                ("tool", ex["tool_name"]), ("task", ex["repo"], ex["issue"].lower()))
    weights = (8, 4, 2, 1)
    while remaining and len(panel) < 16:
        at = max(range(len(remaining)), key=lambda i: sum(w for w, f in zip(weights, features(remaining[i])) if f not in seen))
        ex = remaining.pop(at)
        panel.append(ex)
        seen.update(features(ex))
    return panel + remaining


def prepare_dataset(kit_dir, tokenizer, output_dir, public_tasks_path, max_examples=400, seed=42,
                    max_context=8192, max_completion=1536, reserved_validation_repos=()):
    """Return train/held/report; callers MUST require report['ready'] pre-model.

    The final training selection requires >=20 verified recovery actions across
    >=8 tasks. Audits are written even when this gate is false. No oversampling.
    All six input data files must match the published lora_manifest.json.
    """
    kit_dir, output_dir = Path(kit_dir), Path(output_dir)
    if not 1 <= max_examples <= 400 or max_context < 2 or max_completion < 1:
        raise ValueError("Require 1..400 examples and positive token limits")
    manifest = json.loads((kit_dir / "lora_manifest.json").read_text(encoding="utf-8"))["files"]
    source_receipts = {}
    for name in FILES:
        path = kit_dir / name
        receipt = {"sha256": _digest_file(path), "bytes": path.stat().st_size}
        expected = manifest.get(name, {})
        if any(receipt[k] != expected.get(k) for k in receipt):
            raise ValueError(f"Published manifest mismatch: {name}")
        source_receipts[name] = receipt
    public_repos = set()
    public_path = Path(public_tasks_path)
    for line in public_path.read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        public_repos.add(_repo(task.get("repo") or task.get("repository")))
    if not public_repos:
        raise ValueError("Public evaluation tasks must contain repository exclusions")
    reserved = {_repo(r) for r in reserved_validation_repos}
    markers = {s: tokenizer.convert_tokens_to_ids(s) for s in ("<|tool_call>", "<tool_call|>", "<|tool_response>")}
    if len(set(markers.values())) != 3 or any(type(t) is not int or t < 0 or t == getattr(tokenizer, "unk_token_id", None) for t in markers.values()):
        raise ValueError("Tokenizer must provide distinct Gemma tool marker IDs")
    call_token, close_token, response_token = markers.values()
    stages, rejected, candidates = Counter(), Counter(), []
    issue_repos, identity_sources = defaultdict(set), defaultdict(list)
    for filename, tier in FILES.items():
        native = tier == "native_resolved"
        with (kit_dir / filename).open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                record = json.loads(line)
                stages[tier + "_trajectories_read"] += 1
                if (native and (record.get("tier") != tier or record.get("resolved") is not True
                               or record.get("capture_complete") is not True or record.get("incomplete_captures"))):
                    rejected["unresolved_non_native_or_incomplete"] += 1
                    continue
                if not native:
                    valid_tiers = {"external_A": {None, "external_A", "external_tierA"},
                                   "external_B": {"external_B", "external_tierB"}}
                    if record.get("source_resolved_label") is not True or record.get("tier") not in valid_tiers[tier]:
                        rejected["unresolved_or_excluded_external_tier"] += 1
                        continue
                    calls_by_turn = [m.get("tool_calls") or [] for m in record.get("messages", []) if m.get("role") == "assistant"]
                    acting = sum(len(calls) for calls in calls_by_turn)
                    terminal_submit = bool(calls_by_turn and len(calls_by_turn[-1]) == 1
                                           and calls_by_turn[-1][0].get("function", {}).get("name") == "submit_patch")
                    # The Kit appends a submission to the adapted acting trace;
                    # its published tool_calls count excludes this final call.
                    if type(record.get("tool_calls")) is not int or record["tool_calls"] not in ({acting, acting - 1} if terminal_submit else {acting}):
                        rejected["external_action_count_mismatch"] += 1
                        continue
                repo = _repo(record.get("repository") or record.get("repo"))
                if repo in public_repos:
                    rejected["public_evaluation_repository"] += 1
                    continue
                issue = record.get("task_id") or record.get("issue_id") or record.get("instance")
                if not isinstance(issue, str) or not issue:
                    rejected["missing_task_identity"] += 1
                    continue
                issue_repos[issue.lower()].add(repo)
                identity_sources[issue.lower()].append({"repository": repo, "source_file": filename,
                                                       "line": line_no, "trajectory_id": record.get("id")})
                submitted, history, file_state = False, [], {}
                turns = list(_turns(record, native))
                submission_examples = [dict(response_message={"tool_calls": item[2]}) for item in turns]
                for index, ex, calls, result, tools in turns:
                    stages[tier + "_assistant_turns"] += 1
                    if submitted:
                        rejected["after_first_submit"] += 1
                        continue
                    submitted = any(c.get("function", {}).get("name") == "submit_patch" for c in calls)
                    if len(calls) != 1 or not tools:
                        rejected["auxiliary_or_not_single_tool"] += 1
                        continue
                    call = calls[0]
                    name = call.get("function", {}).get("name")
                    raw_args = _object(call.get("function", {}).get("arguments"))
                    args = _mixed_args(name, raw_args)
                    old_state = file_state.get(args.get("filepath")) if args else None
                    evidence = _recovery(name, args, result, history, file_state) if args and _result_ok(name, result) else None
                    if evidence:
                        for previous in history:
                            if previous["call_id"] == evidence["error_call_id"]:
                                previous["recovered"] = True
                        if _error_in_conditioning(record, ex, native, evidence):
                            evidence["error_visible_in_conditioning"] = True
                        else:
                            rejected["recovery_error_absent_from_conditioning"] += 1
                            evidence = None
                    history.append({"name": name, "args": raw_args, "result": result,
                                    "call_id": call.get("id"), "turn": index, "file_state": old_state})
                    if name == "run_command":
                        # Even a test can modify repository source. A later edit
                        # needs a fresh captured whole-file state after commands.
                        file_state.clear()
                    if args and _result_ok(name, result):
                        path = args.get("filepath")
                        if name == "read_file":
                            content = _full_read(args, result)
                            if content is not None:
                                file_state[path] = content
                        elif name == "edit_file" and path in file_state:
                            old = file_state[path]
                            if old.count(args["old_string"]) == 1:
                                file_state[path] = old.replace(args["old_string"], args["new_string"], 1)
                            else:
                                del file_state[path]
                        elif name == "write_file":
                            file_state[path] = args["content"]
                    if (name not in TOOLS or (native and (ex.get("finish_reason") != "tool_calls"
                            or ex.get("native_tool_schema_violations") != []))):
                        rejected["unsupported_truncated_or_schema_invalid"] += 1
                        continue
                    if args is None:
                        rejected["unqualified_arguments_" + name] += 1
                        continue
                    if not _result_ok(name, result):
                        rejected["failed_unknown_or_missing_result_" + name] += 1
                        continue
                    if name == "submit_patch" and not _stable_submission(submission_examples, index):
                        rejected["submission_followed_by_possible_patch_change"] += 1
                        continue
                    target = ex.get("completion_token_ids")
                    prompt = ex.get("prompt_token_ids") if native else None
                    if (not isinstance(target, list) or not target or any(type(t) is not int or t < 0 for t in target)
                            or (native and (not isinstance(prompt, list) or not prompt or any(type(t) is not int or t < 0 for t in prompt)))):
                        rejected["missing_or_invalid_saved_ids"] += 1
                        continue
                    if not native:
                        # Avoid encoding prefixes already known to exceed limits.
                        if ex.get("context_tokens", max_context + 1) > max_context or len(target) > max_completion:
                            rejected["context_or_completion_too_long"] += 1
                            continue
                        prefix = ex.get("prefix")
                        if not isinstance(prefix, str) or not prefix:
                            rejected["missing_external_prefix"] += 1
                            continue
                        prompt = tokenizer.encode(prefix, add_special_tokens=False)
                    context = len(prompt) + len(target)
                    if any(ex.get(k) != v for k, v in (("prompt_tokens", len(prompt)), ("completion_tokens", len(target)), ("context_tokens", context))):
                        rejected["token_length_metadata_mismatch"] += 1
                        continue
                    if context > max_context or len(target) > max_completion:
                        rejected["context_or_completion_too_long"] += 1
                        continue
                    if target.count(call_token) != 1 or target[-2:] != [close_token, response_token]:
                        rejected["invalid_tool_token_boundary"] += 1
                        continue
                    ids, offset = list(prompt) + list(target), target.index(call_token)
                    # command_kind is derived metadata, not part of action identity.
                    normalized_args = {k: v for k, v in args.items() if k != "command_kind"}
                    if normalized_args.get("allow_multiple") is False:
                        del normalized_args["allow_multiple"]
                    category = "recovery" if evidence else ("native" if native else "external")
                    if evidence is None:
                        evidence = {"kind": "recorded_tool_success", "scope": "recorded_tool_execution",
                                    "success_observation_sha256": _hash(result)}
                        if name == "submit_patch":
                            evidence.update(kind="stable_first_submission", scope="recorded_submission_without_later_patch_mutation")
                    candidates.append({
                        "ids": ids, "start": len(prompt) + offset, "repo": repo, "issue": issue,
                        "trajectory_id": record["id"], "turn": ex.get("turn", index), "line": line_no,
                        "source_file": filename, "tier": tier, "category": category,
                        "tool_name": name, "filepath": args.get("filepath"), "command_kind": args.get("command_kind"),
                        "action_sha256": _hash([name, normalized_args]), "observation_sha256": _hash(result),
                        "supervised_tokens": len(target) - offset, "saved_ids_sha256": _hash(ids),
                        "served_ids_unchanged": ex.get("served_ids_unchanged"),
                        "canonical_target_matches": ex.get("canonical_target_matches"),
                        "source_success_label": True, "evidence": evidence,
                        "source_label_field": "resolved" if native else "source_resolved_label",
                        "source_revision": record.get("source_revision"), "source": record.get("source"),
                        "generating_model": record.get("generating_model"), "regraded": record.get("regraded", record.get("regraded_for_packaging")),
                        "repository_license": record.get("repository_license"), "license": record.get("license"),
                        "observations_replayed": record.get("observations_replayed"),
                    })
    conflicts = {issue: {"repositories": sorted(repos), "records": identity_sources[issue]}
                 for issue, repos in issue_repos.items() if len(repos) > 1}
    if conflicts:
        clean = [e for e in candidates if e["issue"].lower() not in conflicts]
        rejected["repository_identity_conflict_actions"] = len(candidates) - len(clean)
        rejected["repository_identity_conflict_tasks"] = len(conflicts)
        candidates = clean
    # Prefer actual recovery evidence, then captured native provenance. One
    # identical action/task cannot count twice through alternate tiers/attempts.
    unique = {}
    for ex in sorted(candidates, key=lambda e: (e["category"] != "recovery", e["tier"] != "native_resolved")):
        key = (ex["repo"], ex["issue"].lower(), ex["action_sha256"])
        if key in unique:
            rejected["duplicate_action_cross_tier_or_attempt"] += 1
        else:
            unique[key] = ex
    candidates = list(unique.values())
    repos = sorted({e["repo"] for e in candidates})
    forced = reserved & set(repos)
    remaining = [r for r in repos if r not in forced]
    random.Random(seed).shuffle(remaining)
    held_repos = forced | set(remaining[:max(0, max(1, math.ceil(len(repos) * .1)) - len(forced))])
    train_pool = [e for e in candidates if e["repo"] not in held_repos]
    held = _validation_order([e for e in candidates if e["repo"] in held_repos], seed)
    quotas = {"native": int(max_examples * .5), "external": int(max_examples * .3)}
    quotas["recovery"] = max_examples - sum(quotas.values())
    train = []
    for category in CATEGORIES:
        train.extend(_balanced([e for e in train_pool if e["category"] == category], quotas[category], seed))
    random.Random(seed).shuffle(train)
    recovery = [e for e in train if e["category"] == "recovery"]
    gate = {"minimum_actions": 20, "minimum_tasks": 8, "actions": len(recovery),
            "tasks": len({(e["repo"], e["issue"].lower()) for e in recovery})}
    gate["passed"] = gate["actions"] >= 20 and gate["tasks"] >= 8
    report = {
        "ready": bool(gate["passed"] and train and held), "recovery_gate": gate,
        "source_files": source_receipts, "seed": seed, "max_examples": max_examples,
        "lora_manifest_sha256": _digest_file(kit_dir / "lora_manifest.json"),
        "max_context_tokens": max_context, "max_completion_tokens": max_completion,
        "stages": dict(stages), "rejected": dict(rejected), "selected": _coverage(candidates),
        "train_pool": _coverage(train_pool), "train": _coverage(train), "validation": _coverage(held),
        "validation_panel_first_16": _coverage(held[:16]),
        "target_category_ratios": dict(zip(CATEGORIES, (.5, .3, .2))), "target_category_counts": quotas,
        "category_shortfalls": {k: quotas[k] - sum(e["category"] == k for e in train) for k in CATEGORIES},
        "public_evaluation_repositories": sorted(public_repos), "public_tasks_sha256": _digest_file(public_path),
        "reserved_validation_repositories": sorted(reserved), "train_repositories": sorted(set(repos) - held_repos),
        "validation_repositories": sorted(held_repos), "repository_aliases": ALIASES,
        "repository_identity_conflicts": conflicts,
        "tool_marker_ids": markers,
        "supervision": "one qualified saved tool-call tail plus end markers; context/reasoning/errors masked",
        "conditioning": "captured native IDs; external prefix encoded separately with saved completion IDs",
        "limitations": [
            "Source-success labels are preserved; ordinary successful tool execution is not independent semantic proof.",
            "Read corrections establish the recorded tool contract, not issue correctness or hidden-test success.",
            "Replacement evidence checks complete captured file state and recorded changed lines, without executing source code.",
            "First successful submission is admitted only without later potentially mutating actions; no independent final patch hash was available.",
            "Test recovery establishes the same recorded targeted test command failed tests then passed tests; no sandbox replay occurred.",
            "Masked original histories may contain excluded mistakes, test writes and long-budget prompt text.",
            "A/B single-action targets retain their original source episode budget (A up to 28, B up to 40); B2 and unresolved episodes are excluded.",
            "No oversampling or quota backfill: actual category shortages remain explicit.",
        ],
    }
    assert not ({e["repo"] for e in train} & {e["repo"] for e in held})
    assert not ({(e["repo"], e["issue"].lower()) for e in train} & {(e["repo"], e["issue"].lower()) for e in held})
    output_dir.mkdir(parents=True, exist_ok=True)
    split = {"seed": seed, "source_files": source_receipts, "recovery_gate": gate,
             "train_repositories": report["train_repositories"], "validation_repositories": sorted(held_repos),
             "train": [{k: v for k, v in e.items() if k != "ids"} for e in train],
             "validation": [{k: v for k, v in e.items() if k != "ids"} for e in held]}
    for name, value in (("data_report.json", report), ("split_manifest.json", split),
                        ("repository_identity_conflicts.json", conflicts)):
        (output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return train, held, report

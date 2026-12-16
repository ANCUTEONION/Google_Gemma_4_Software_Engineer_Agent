"""Select native source-edit demonstrations without re-rendering saved token IDs.

Only the edit tool-call tail is supervised. The captured reasoning and original
Budget-Fit context remain conditioning input; these are not E05 on-policy runs.
This module uses the Python standard library and never executes dataset code.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import re


def _canonical_repository(value):
    value = str(value).strip().lower().rstrip("/")
    value = re.sub(r"^(?:https?://(?:www\.)?github\.com/|git@github\.com:)", "", value)
    value = value.removesuffix(".git")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        raise ValueError(f"Cannot canonicalize repository: {value!r}")
    return value


def _source_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    if value.startswith("/workspace/"):
        value = value[len("/workspace/"):]
    if value.startswith("/") or ":" in value or ".." in value.split("/"):
        return None
    parts = PurePosixPath(value).parts
    if not parts:
        return None
    lowered = [part.lower() for part in parts]
    if any(part in {"test", "tests", "testing", "tmp", "temp", ".git", "__pycache__", "scratch", "repro"} for part in lowered[:-1]):
        return None
    name = lowered[-1]
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return None
    if re.match(r"^(?:repro(?:duce)?|scratch|verify|debug|check|demo)(?:_|\.|$)", name):
        return None
    return "/".join(parts)


def _tool_result(examples, index, call_id):
    # Tool observations are persisted in later requests, not on the response.
    for later in examples[index + 1:]:
        for message in later.get("request", {}).get("messages", []):
            if message.get("role") != "tool" or message.get("tool_call_id") != call_id:
                continue
            content = message.get("content")
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except (ValueError, TypeError):
                    return "unknown"
            if not isinstance(content, dict):
                return "unknown"
            details = content.get("details")
            details = details if isinstance(details, dict) else {}
            if (content.get("status") in {"error", "failed", "failure"}
                    or content.get("error") or content.get("error_type") or content.get("error_message")
                    or content.get("success") is False
                    or content.get("exit_code", 0) not in (0, None)
                    or details.get("exit_code", 0) not in (0, None)
                    or content.get("occurrences") == 0):
                return "failed"
            return "ok" if content.get("status") in {"ok", "success"} else "unknown"
    return "missing"


def make_labels(example):
    """Mask all context and reasoning, retaining the captured call-end markers."""
    start, ids = example["start"], example["ids"]
    if not 0 < start < len(ids):
        raise ValueError("Supervision must start after conditioning input and before its end")
    return [-100] * start + list(ids[start:])


def _summary(examples):
    return {
        "examples": len(examples),
        "tasks": len({e["issue"] for e in examples}),
        "repositories": len({e["repo"] for e in examples}),
        "context_tokens": sum(len(e["ids"]) for e in examples),
        "supervised_tokens": sum(len(e["ids"]) - e["start"] for e in examples),
    }


def prepare_dataset(data_file, tokenizer, output_dir, max_context=8192, max_completion=1536, seed=42):
    """Return ``(train, held, report)`` and write a reproducible, token-free audit.

    Each example has ``ids`` (all saved input IDs), ``start`` (absolute first
    supervised position), repo/issue/trajectory/turn/path provenance, and hashes.
    A held-out repository is never used for training, including other attempts.
    """
    data_file, output_dir = Path(data_file), Path(output_dir)
    if max_context < 2 or max_completion < 1:
        raise ValueError("Token limits must be positive")
    markers = {s: tokenizer.convert_tokens_to_ids(s) for s in ("<|tool_call>", "<tool_call|>", "<|tool_response>")}
    if (any(type(v) is not int or v < 0 or v == getattr(tokenizer, "unk_token_id", None) for v in markers.values())
            or len(set(markers.values())) != 3):
        raise ValueError("Tokenizer is missing the three distinct Gemma tool-call markers")
    call_token, close_token, response_token = markers.values()
    counts, rejected, candidates, seen, issue_repos = Counter(), Counter(), [], set(), {}
    source_hash = hashlib.sha256()
    with data_file.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            source_hash.update(line)
            record = json.loads(line)
            counts["trajectories_read"] += 1
            if (record.get("tier") != "native_resolved" or record.get("resolved") is not True
                    or record.get("capture_complete") is not True or record.get("incomplete_captures")):
                rejected["non_native_unresolved_or_incomplete_trajectory"] += 1
                continue
            counts["native_resolved_complete_trajectories"] += 1
            repo = _canonical_repository(record.get("repository", ""))
            issue = record.get("task_id") or record.get("issue_id") or record.get("instance")
            if not isinstance(issue, str) or not issue:
                raise ValueError(f"Missing issue ID at line {line_no}")
            if issue in issue_repos and issue_repos[issue] != repo:
                raise ValueError(f"Issue {issue!r} has conflicting canonical repositories")
            issue_repos[issue] = repo
            examples = record["sft_examples"]
            submitted = False
            for index, ex in enumerate(examples):
                counts["assistant_turns_read"] += 1
                calls = ex.get("response_message", {}).get("tool_calls") or []
                if submitted:
                    rejected["after_first_submit"] += 1
                    continue
                if any(c.get("function", {}).get("name") == "submit_patch" for c in calls):
                    submitted = True
                    rejected["first_submit"] += 1
                    continue
                if not ex.get("request", {}).get("tools"):
                    rejected["auxiliary_or_no_tools"] += 1
                    continue
                if len(calls) != 1 or calls[0].get("function", {}).get("name") != "edit_file":
                    rejected["not_one_edit_call"] += 1
                    continue
                counts["single_edit_before_submit"] += 1
                if ex.get("finish_reason") != "tool_calls" or ex.get("native_tool_schema_violations") != []:
                    rejected["truncated_or_schema_invalid"] += 1
                    continue
                call = calls[0]
                try:
                    args = json.loads(call["function"]["arguments"])
                except (ValueError, TypeError, KeyError):
                    rejected["malformed_arguments"] += 1
                    continue
                if (not isinstance(args, dict) or set(args) != {"filepath", "old_string", "new_string"}
                        or any(not isinstance(args[k], str) for k in ("filepath", "old_string", "new_string"))
                        or not args["old_string"] or args["old_string"] == args["new_string"]):
                    rejected["malformed_or_noop_arguments"] += 1
                    continue
                path = _source_path(args["filepath"])
                if path is None:
                    rejected["test_temporary_or_outside_path"] += 1
                    continue
                counts["source_path_edit"] += 1
                prompt, target = ex.get("prompt_token_ids"), ex.get("completion_token_ids")
                if (not isinstance(prompt, list) or not prompt or not isinstance(target, list) or not target
                        or any(type(t) is not int or t < 0 for t in prompt + target)):
                    rejected["missing_or_invalid_saved_ids"] += 1
                    continue
                context = len(prompt) + len(target)
                if any(ex.get(k) != v for k, v in (("prompt_tokens", len(prompt)), ("completion_tokens", len(target)), ("context_tokens", context))):
                    rejected["token_length_metadata_mismatch"] += 1
                    continue
                if context > max_context:
                    rejected["context_too_long"] += 1
                    continue
                counts["source_edit_within_context"] += 1
                if len(target) > max_completion:
                    rejected["completion_too_long"] += 1
                    continue
                counts["source_edit_within_completion"] += 1
                if target.count(call_token) != 1 or target[-2:] != [close_token, response_token]:
                    rejected["invalid_tool_token_boundary"] += 1
                    continue
                result = _tool_result(examples, index, call.get("id"))
                if result != "ok":
                    rejected["edit_result_" + result] += 1
                    continue
                offset = target.index(call_token)
                action = target[offset:]
                # Different sampled reasoning or histories do not make an identical
                # edit of the same task into an independent demonstration.
                edit_hash = hashlib.sha256(json.dumps([path, args["old_string"], args["new_string"]], ensure_ascii=False).encode("utf-8")).hexdigest()
                duplicate_key = (repo, issue, edit_hash)
                if duplicate_key in seen:
                    rejected["duplicate_edit_same_task"] += 1
                    continue
                seen.add(duplicate_key)
                ids = list(prompt) + list(target)
                candidates.append({
                    "ids": ids, "start": len(prompt) + offset, "repo": repo, "issue": issue,
                    "trajectory_id": record["id"], "turn": ex.get("turn", index), "filepath": path,
                    "line": line_no, "edit_sha256": edit_hash,
                    "supervised_tokens": len(action),
                    "saved_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                    "served_ids_unchanged": ex.get("served_ids_unchanged"),
                    "canonical_target_matches": ex.get("canonical_target_matches"),
                })
    repos = sorted({e["repo"] for e in candidates})
    if len(repos) < 2:
        raise ValueError(f"Need at least two eligible repositories for disjoint training/validation; found {len(repos)}")
    random.Random(seed).shuffle(repos)
    held_repos = set(repos[:max(1, math.ceil(len(repos) * 0.1))])
    train = [e for e in candidates if e["repo"] not in held_repos]
    held = [e for e in candidates if e["repo"] in held_repos]
    train_repos = {e["repo"] for e in train}
    assert train and held and train_repos.isdisjoint(held_repos)
    assert {e["issue"] for e in train}.isdisjoint({e["issue"] for e in held})
    report = {
        "source_file": data_file.name, "source_bytes": data_file.stat().st_size,
        "source_sha256": source_hash.hexdigest(), "seed": seed,
        "max_context_tokens": max_context, "max_completion_tokens": max_completion,
        "supervision": "saved edit_file tool-call tail plus original end markers only",
        "conditioning": "original native Budget-Fit prompt and sampled reasoning; not re-rendered as E05",
        "stages": dict(counts), "rejected": dict(rejected), "selected": _summary(candidates),
        "train": _summary(train), "validation": _summary(held),
        "train_repositories": sorted(train_repos), "validation_repositories": sorted(held_repos),
        "tool_marker_ids": markers,
        "limitations": [
            "Resolved is an original trajectory label, not proof that every intermediate edit is correct.",
            "Only selected edit targets are filtered; original conditioning history may contain test writes.",
            "Source paths are checked against exclusions and recorded successful edit results, not a checkout of every repository.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_sha256": source_hash.hexdigest(), "seed": seed,
        "train": [{k: v for k, v in e.items() if k != "ids"} for e in train],
        "validation": [{k: v for k, v in e.items() if k != "ids"} for e in held],
    }
    for filename, value in (("data_report.json", report), ("split_manifest.json", manifest)):
        (output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return train, held, report

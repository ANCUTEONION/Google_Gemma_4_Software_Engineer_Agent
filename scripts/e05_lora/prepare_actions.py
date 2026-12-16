"""Select qualified native tool actions; never execute or re-tokenize the data.

An accepted execution is a candidate demonstration, not semantic proof. Original
Budget-Fit history (including masked mistakes) remains conditioning input.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import shlex

if __package__:
    from .prepare_data import _canonical_repository, _source_path, _summary, make_labels
else:
    from prepare_data import _canonical_repository, _source_path, _summary, make_labels


TOOLS = {"run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"}
GIT_LONG_FLAGS = {
    "grep": {"--line-number", "--ignore-case", "--fixed-strings", "--extended-regexp",
             "--perl-regexp", "--name-only", "--files-with-matches", "--files-without-match",
             "--count", "--word-regexp", "--no-color", "--color=never"},
    "ls-files": {"--cached", "--modified", "--deleted", "--others", "--exclude-standard",
                 "--stage", "--full-name"},
    "diff": {"--stat", "--name-only", "--name-status", "--check", "--cached", "--staged",
             "--no-color", "--color=never", "--exit-code", "--quiet", "--no-ext-diff", "--no-textconv"},
    "status": {"--short", "--porcelain", "--porcelain=v1", "--porcelain=v2", "--branch",
               "--untracked-files=no", "--untracked-files=normal", "--untracked-files=all", "--ignored"},
}
GIT_SHORT_FLAGS = {"grep": r"-[niFGlLhHwocvIEPpef]+", "ls-files": r"-[cmdostuikvez]+",
                   "diff": r"-[pwubB]+", "status": r"-[sbuz]+"}


def _workspace_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    if value.startswith("/workspace/"):
        value = value[len("/workspace/"):]
    if value.startswith("/") or ":" in value or ".." in value.split("/"):
        return None
    parts = PurePosixPath(value).parts
    if not parts or ".git" in parts or "__pycache__" in parts:
        return None
    return "/".join(parts)


def _command_segment(words):
    """Classify a conservative shell segment, without interpreting its code."""
    if not words:
        return None
    if words[0] == "timeout":
        if len(words) < 3 or not re.fullmatch(r"[1-9]\d*(?:s)?", words[1]):
            return None
        if int(words[1].removesuffix("s")) > 240:
            return None
        return _command_segment(words[2:])
    if any(w.startswith("/") and w != "/workspace" and not w.startswith("/workspace/") for w in words[1:]):
        return None
    if any(".." in w.split("/") for w in words[1:]):
        return None
    command, args = words[0], words[1:]
    if command == "git":
        if not args or args[0] not in {"grep", "ls-files", "diff", "status"}:
            return None
        verb = args[0]
        for arg in args[1:]:
            if arg == "--":
                # A preceding -e/-f can consume this token as its argument.
                # Continue conservative validation even for apparent pathspecs.
                continue
            if not arg.startswith("-") or arg in GIT_LONG_FLAGS[verb]:
                continue
            if re.fullmatch(GIT_SHORT_FLAGS[verb], arg):
                continue
            if verb == "grep" and re.fullmatch(r"-[ABC]\d*", arg):
                continue
            if verb == "diff" and re.fullmatch(r"(?:-U|--unified=)\d+", arg):
                continue
            # Git accepts combined short options and abbreviated long options.
            # Unknown flags cannot inherit a read-only classification.
            return None
        return "inspect" if args[0] in {"diff", "status"} else "locate"
    if command == "find":
        forbidden = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls", "-L"}
        return None if any(a in forbidden for a in args) else "locate"
    if command == "sed":
        return "locate" if len(args) >= 3 and args[0] == "-n" and re.fullmatch(r"\d+(?:,\d+)?p", args[1]) and all(not a.startswith("-") and _workspace_path(a) for a in args[2:]) else None
    if command in {"grep", "rg", "cat", "head", "tail", "ls", "wc", "pwd"}:
        if command == "rg" and any(a.startswith(("--pre", "--hostname-bin")) or a in {"-L", "--follow"} for a in args):
            return None
        if command == "ls" and any(a == "--recursive" or (a.startswith("-") and "R" in a) for a in args):
            return None
        if command == "tail" and any(a in {"-f", "-F", "--follow"} or a.startswith("--follow=") for a in args):
            return None
        return "locate"
    if command in {"python", "python3"}:
        if len(args) < 2 or args[0] != "-m":
            return None
        module, args = args[1], args[2:]
        if module == "py_compile":
            return "verify" if args and all(_source_path(a) and a.endswith(".py") for a in args) else None
        if module == "unittest":
            return "verify" if args and all(re.fullmatch(r"tests?\.[\w.]+", a) for a in args) else None
        if module != "pytest":
            return None
    elif command != "pytest":
        return None
    # Named test files only; never a full suite or arbitrary pytest plugin flags.
    files, i = 0, 0
    while i < len(args):
        arg = args[i]
        if arg in {"-k", "-m", "--tb"}:
            if i + 1 >= len(args):
                return None
            i += 2
            continue
        if arg in {"-x", "-q", "-v", "-vv", "-s", "--disable-warnings", "--tb=short", "--maxfail=1"}:
            i += 1
            continue
        if arg.startswith("-") or not re.fullmatch(r"[^:]+\.py(?:::[\w\[\].-]+)*", arg) or not _workspace_path(arg.split("::")[0]):
            return None
        files += 1
        i += 1
    return "verify" if files else None


def _command_kind(command):
    """Allow only independent read/test segments; reject expansion and writes."""
    if not isinstance(command, str) or not command.strip() or any(c in command for c in ("$", "`", "\x00")):
        return None
    try:
        lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=";&|<>()")
        lexer.whitespace_split, lexer.commenters = True, ""
        tokens = list(lexer)
    except ValueError:
        return None
    segments, segment = [], []
    for token in tokens:
        if token in {";", "&&", "|"}:
            if not segment:
                return None
            segments.append(segment)
            segment = []
        elif token and all(c in ";&|<>()" for c in token):
            return None
        else:
            segment.append(token)
    if segment:
        segments.append(segment)
    if not segments:
        return None
    kinds = [_command_segment(s) for s in segments]
    return None if any(k is None for k in kinds) else ("verify" if "verify" in kinds else kinds[0])


def _qualified_args(name, args):
    if not isinstance(args, dict):
        return None
    if name == "run_command":
        kind = _command_kind(args.get("command")) if set(args) == {"command"} else None
        return dict(args, command_kind=kind) if kind else None
    if name in {"get_status", "submit_patch"}:
        return {} if not args else None
    if name == "read_file":
        if not {"filepath"} <= set(args) <= {"filepath", "start_line", "end_line"}:
            return None
        for key in ("start_line", "end_line"):
            if args.get(key) is not None and (type(args[key]) is not int or args[key] < 1):
                return None
        if args.get("start_line") and args.get("end_line") and args["end_line"] < args["start_line"]:
            return None
        path = _workspace_path(args["filepath"])
    elif name == "edit_file":
        if not {"filepath", "old_string", "new_string"} <= set(args) <= {"filepath", "old_string", "new_string", "allow_multiple"}:
            return None
        if any(not isinstance(args[k], str) for k in ("old_string", "new_string")) or not args["old_string"] or args["old_string"] == args["new_string"]:
            return None
        if "allow_multiple" in args and (type(args["allow_multiple"]) is not bool or args["allow_multiple"]):
            return None
        path = _source_path(args["filepath"])
    elif name == "write_file":
        if set(args) != {"filepath", "content"} or not isinstance(args["content"], str) or not args["content"]:
            return None
        path = _source_path(args["filepath"])
        # Native tasks are Python. Configuration/reproducer writes are not new source.
        if path and not path.endswith((".py", ".pyi")):
            return None
    else:
        return None
    return dict(args, filepath=path) if path else None


def _observation(examples):
    found = {}
    for index, ex in enumerate(examples):
        for message in ex.get("request", {}).get("messages", []):
            if message.get("role") != "tool" or not message.get("tool_call_id"):
                continue
            call_id = message["tool_call_id"]
            if call_id in found:
                continue
            value = message.get("content")
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = None
            found[call_id] = (index, value)
    return found


def _result_ok(name, value):
    if not isinstance(value, dict) or value.get("status") not in {"ok", "success"}:
        return False
    details = value.get("details") if isinstance(value.get("details"), dict) else {}
    if any(value.get(k) for k in ("error", "error_type", "error_message")) or value.get("success") is False:
        return False
    if any(v.get("exit_code", 0) not in (0, None) for v in (value, details)):
        return False
    if name == "edit_file" and value.get("occurrences", 0) < 1:
        return False
    if name == "submit_patch" and (value.get("patch_size", 0) <= 0 or value.get("files_changed", 0) <= 0):
        return False
    return True


def _stable_submission(examples, index):
    """Do not label a first submission positive if its patch can change later."""
    for later in examples[index + 1:]:
        for call in later.get("response_message", {}).get("tool_calls") or []:
            name = call.get("function", {}).get("name")
            if name in {"read_file", "get_status", "submit_patch"}:
                continue
            if name != "run_command":
                return False
            try:
                args = json.loads(call["function"]["arguments"])
            except (ValueError, KeyError, TypeError):
                return False
            if not isinstance(args, dict) or set(args) != {"command"} or _command_kind(args["command"]) is None:
                return False
    return True


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _coverage(examples):
    result = _summary(examples)
    result["trajectories"] = len({e["trajectory_id"] for e in examples})
    result["by_tool"] = {name: _summary([e for e in examples if e["tool_name"] == name]) for name in sorted(TOOLS)}
    result["by_command_kind"] = dict(Counter(e["command_kind"] for e in examples if e["tool_name"] == "run_command"))
    return result


def prepare_dataset(data_file, tokenizer, output_dir, max_context=8192, max_completion=1536, seed=42):
    """Return train/held/report in the existing trainer's saved-ID interface."""
    data_file, output_dir = Path(data_file), Path(output_dir)
    if max_context < 2 or max_completion < 1:
        raise ValueError("Token limits must be positive")
    markers = {s: tokenizer.convert_tokens_to_ids(s) for s in ("<|tool_call>", "<tool_call|>", "<|tool_response>")}
    if (len(set(markers.values())) != 3 or any(type(v) is not int or v < 0 or v == getattr(tokenizer, "unk_token_id", None) for v in markers.values())):
        raise ValueError("Tokenizer must provide distinct Gemma tool markers")
    call_token, close_token, response_token = markers.values()
    stages, rejected, candidates, seen, issue_repos = Counter(), Counter(), [], set(), {}
    source_hash = hashlib.sha256()
    with data_file.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            source_hash.update(line)
            record = json.loads(line)
            stages["trajectories_read"] += 1
            if record.get("tier") != "native_resolved" or record.get("resolved") is not True or record.get("capture_complete") is not True or record.get("incomplete_captures"):
                rejected["unresolved_non_native_or_incomplete"] += 1
                continue
            stages["native_resolved_complete_trajectories"] += 1
            repo = _canonical_repository(record.get("repository", ""))
            issue = record.get("task_id") or record.get("issue_id") or record.get("instance")
            if not isinstance(issue, str) or not issue or issue_repos.setdefault(issue, repo) != repo:
                raise ValueError(f"Missing or conflicting issue identity at line {line_no}")
            examples = record["sft_examples"]
            observations, submitted = _observation(examples), False
            for index, ex in enumerate(examples):
                stages["assistant_turns_read"] += 1
                calls = ex.get("response_message", {}).get("tool_calls") or []
                if submitted:
                    rejected["after_first_submit"] += 1
                    continue
                submitted = any(c.get("function", {}).get("name") == "submit_patch" for c in calls)
                if not ex.get("request", {}).get("tools") or len(calls) != 1:
                    rejected["auxiliary_or_not_single_tool"] += 1
                    continue
                call = calls[0]
                name = call.get("function", {}).get("name")
                if name not in TOOLS or ex.get("finish_reason") != "tool_calls" or ex.get("native_tool_schema_violations") != []:
                    rejected["unsupported_truncated_or_schema_invalid"] += 1
                    continue
                stages["single_valid_before_or_first_submit"] += 1
                try:
                    args = json.loads(call["function"]["arguments"])
                except (ValueError, KeyError, TypeError):
                    args = None
                args = _qualified_args(name, args)
                if args is None:
                    rejected["unqualified_arguments_" + name] += 1
                    continue
                prompt, target = ex.get("prompt_token_ids"), ex.get("completion_token_ids")
                if not isinstance(prompt, list) or not prompt or not isinstance(target, list) or not target or any(type(t) is not int or t < 0 for t in prompt + target):
                    rejected["missing_or_invalid_saved_ids"] += 1
                    continue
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
                observation_index, result = observations.get(call.get("id"), (-1, None))
                if observation_index <= index or not _result_ok(name, result):
                    rejected["failed_unknown_or_missing_result_" + name] += 1
                    continue
                if name == "submit_patch" and not _stable_submission(examples, index):
                    rejected["submission_followed_by_possible_patch_change"] += 1
                    continue
                action_hash = _hash([name, args])
                # Re-reading after a source change remains a distinct observation.
                result_hash = _hash({k: v for k, v in result.items() if k != "budget_warning"})
                key = (repo, issue, action_hash, result_hash if name in {"read_file", "run_command"} else "")
                if key in seen:
                    rejected["duplicate_action_same_task"] += 1
                    continue
                seen.add(key)
                ids, offset = list(prompt) + list(target), target.index(call_token)
                candidates.append({
                    "ids": ids, "start": len(prompt) + offset, "repo": repo, "issue": issue,
                    "trajectory_id": record["id"], "turn": ex.get("turn", index), "line": line_no,
                    "tool_name": name, "filepath": args.get("filepath"), "command_kind": args.get("command_kind"),
                    "action_sha256": action_hash, "observation_sha256": result_hash,
                    "supervised_tokens": len(target) - offset, "saved_ids_sha256": _hash(ids),
                    "served_ids_unchanged": ex.get("served_ids_unchanged"),
                    "canonical_target_matches": ex.get("canonical_target_matches"),
                })
    repos = sorted({e["repo"] for e in candidates})
    if len(repos) < 2:
        raise ValueError("Need at least two eligible repositories for validation")
    random.Random(seed).shuffle(repos)
    held_repos = set(repos[:max(1, math.ceil(len(repos) * 0.1))])
    train = [e for e in candidates if e["repo"] not in held_repos]
    held = [e for e in candidates if e["repo"] in held_repos]
    assert train and held and {e["repo"] for e in train}.isdisjoint({e["repo"] for e in held})
    assert {e["issue"] for e in train}.isdisjoint({e["issue"] for e in held})
    report = {
        "source_file": data_file.name, "source_bytes": data_file.stat().st_size,
        "source_sha256": source_hash.hexdigest(), "seed": seed,
        "max_context_tokens": max_context, "max_completion_tokens": max_completion,
        "supervision": "one qualified saved tool-call tail and end markers; context/reasoning masked",
        "conditioning": "original native Budget-Fit IDs; not E05 on-policy",
        "stages": dict(stages), "rejected": dict(rejected), "selected": _coverage(candidates),
        "train": _coverage(train), "validation": _coverage(held),
        "train_repositories": sorted({e["repo"] for e in train}), "validation_repositories": sorted(held_repos),
        "tool_marker_ids": markers,
        "limitations": [
            "Candidates have a successful recorded tool execution; semantic correctness was not independently replayed.",
            "Original masked history can contain mistakes, temporary files or test writes; its IDs are preserved.",
            "Conservative shell allowlisting omits inline Python, mutation, installation and network demonstrations.",
            "Source write candidates are limited to Python source; genuine issue-required new-file intent is not independently proven.",
            "Submission targets require no later potentially mutating action; no final patch hash was available for independent equality checks.",
            "Tools absent from the qualified pool are not newly synthesized or claimed as covered.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source_sha256": source_hash.hexdigest(), "seed": seed,
                "train": [{k: v for k, v in e.items() if k != "ids"} for e in train],
                "validation": [{k: v for k, v in e.items() if k != "ids"} for e in held]}
    for filename, value in (("data_report.json", report), ("split_manifest.json", manifest)):
        (output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return train, held, report

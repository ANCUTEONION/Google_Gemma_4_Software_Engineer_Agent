"""Official v2-pure-native (Plan 1, Mode B) dataset builder with per-task caps.

Features:
- Strictly repo-disjoint from the 75-task evaluation cohort and all 4 public eval repos.
- Zero external/converted trajectories, zero synthetic shell wrappers, zero empty-thought turns.
- Six programmatic hard cleaning rules + per-task caps (with edit_recovery cap immunity).
- Full Gemma 4 canonical chat_template re-rendering (enable_thinking=True, preserve_thinking=True)
  aligned with the E05 40-call / 6-minute v2 system prompt.
- Independent assistant_final (short native confirmation thought + <channel|>Done<turn|>)
  with exact BPE token split index for separate thought vs done validation loss tracking.
- Stratified repository-disjoint train/validation partitioning and cryptographic SHA256 manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from jinja2 import Environment
from tokenizers import Tokenizer
import yaml

ALIASES = {
    "tiangolo/fastapi": "fastapi/fastapi",
    "willmcgugan/rich": "textualize/rich",
    "kennethreitz/requests": "psf/requests",
    "stummjr/flake8-scrapy": "scrapy/scrapy-lint",
}


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def norm_repo(value: str) -> str:
    cleaned = re.sub(
        r"^(?:https?://(?:www\.)?github\.com/|git@github\.com:)",
        "",
        str(value).strip().lower(),
    ).rstrip("/").removesuffix(".git")
    return ALIASES.get(cleaned, cleaned)


def norm_task(value: str) -> str:
    match = re.search(r"(\d+)$", str(value).lower())
    return match[1] if match else str(value).lower()


def norm_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    cleaned = value.removeprefix("/workspace/").lstrip("./")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/") or ":" in cleaned:
        return None
    return cleaned


def is_protected_test_path(path: str | None) -> bool:
    if not path:
        return False
    parts = path.lower().split("/")
    name = parts[-1]
    if any(p in {"tests", "test", "testing", "__tests__"} for p in parts[:-1]):
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py") or name in {"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}:
        return True
    return False


def is_temp_or_aux_path(path: str | None) -> bool:
    if not path:
        return True
    parts = path.lower().split("/")
    name = parts[-1]
    if any(p in {"tmp", "temp", "scratch", "repro", "debug", ".git", "__pycache__"} for p in parts[:-1]):
        return True
    if re.match(
        r"^(?:repro(?:duce)?|scratch|verify|debug|check|demo|test_fix|test_bug|test_repro|tmp|final_verification)(?:_|\.|$)",
        name,
    ):
        return True
    return False


def is_source_path(path: str | None) -> bool:
    return bool(path) and (not is_protected_test_path(path)) and (not is_temp_or_aux_path(path))


def parse_obs(obs_str: str) -> dict[str, Any]:
    try:
        obj = json.loads(obs_str)
        return obj if isinstance(obj, dict) else {"raw": obs_str}
    except Exception:
        return {"raw": obs_str}


def classify_run_command(cmd: Any) -> str | None:
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    if "__public_sft_output" in cmd or "`" in cmd:
        return None
    c = cmd.strip()
    if re.search(
        r"(?:^|[;&|]\s*)(?:rm|mv|cp|touch|mkdir|chmod|git\s+(?:checkout|reset|clean|add|commit|apply|stash)|cat\s+<<|tee\s)",
        c,
    ):
        return "mutate_or_temp"
    if ">" in c and re.search(r"(?<![2&])>", c.replace("2>&1", "")):
        return "mutate_or_temp"
    if re.match(r"^(?:timeout\s+\S+\s+)?git\s+(?:diff|status)\b", c):
        return "inspect"
    if re.search(r"\b(?:pytest|unittest|py_compile)\b", c):
        if re.fullmatch(r"(?:timeout\s+\S+\s+)?(?:python3?\s+-m\s+)?pytest(?:\s+-[a-zA-Z0-9=_-]+)*(?:\s+\.)?\s*", c):
            return "bare_test_rejected"
        if "unittest discover" in c:
            return "bare_test_rejected"
        return "verify_strict"
    if re.match(r"^(?:timeout\s+\S+\s+)?python3?\s+-c\s+", c):
        if not re.search(r"\bopen\s*\([^)]*['\"][wax]", c):
            return "verify_inline_py"
        return "mutate_or_temp"
    if re.match(r"^(?:timeout\s+\S+\s+)?python3?\s+\S+\.py\b", c):
        return "run_script_temp"
    if re.match(
        r"^(?:timeout\s+\S+\s+)?(?:git\s+(?:grep|ls-files|log|show)|grep|rg|find|ls|sed\s+-n|head|tail|cat|wc|nl)\b",
        c,
    ):
        return "locate"
    return "other_cmd"


def extract_short_native_confirmation(reasoning_text: str, max_chars: int = 300) -> str | None:
    """Keep the complete first native confirmation sentence without inventing reasoning."""
    if not reasoning_text or not reasoning_text.strip():
        return None
    first_para = reasoning_text.strip().split("\n\n")[0].strip()
    sents = re.split(r"(?<=[.!])\s+", first_para.replace("\n", " "))
    out = sents[0].strip()
    if len(out) < 25 and len(sents) > 1 and len(out) + 1 + len(sents[1].strip()) <= max_chars:
        out = f"{out} {sents[1].strip()}"
    if len(out) > max_chars:
        out = out[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    return out if out else None


def load_system_prompt(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    cleaned = re.sub(r"\n+## The task statement, verbatim[\s\S]*$", "", raw).strip()
    if 'Your internal name is "swe_agent".' not in cleaned:
        cleaned += '\n\nYou are an agent. Your internal name is "swe_agent".'
    return cleaned


def load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.resolve().parent.parent
    return cfg, base_dir


def resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def normalize_messages_for_template(raw_messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for idx, message in enumerate(raw_messages):
        m = dict(message)
        if idx == 0 and m.get("role") in ("system", "developer"):
            m["role"] = "system"
            m["content"] = system_prompt
        if m.get("tool_calls"):
            new_tcs = []
            for tc in m["tool_calls"]:
                tc2 = dict(tc)
                fn = dict(tc2.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except Exception:
                        fn["arguments"] = {}
                tc2["function"] = fn
                new_tcs.append(tc2)
            m["tool_calls"] = new_tcs
        msgs.append(m)
    return msgs


def _apply_per_task_caps(records: list[dict[str, Any]], caps: dict[str, int], seed: int) -> tuple[list[dict[str, Any]], Counter]:
    """Deterministically enforce per-task caps with priority ordering and edit_recovery immunity."""
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[(rec["repo"], rec["task_id"])].append(rec)

    capped_counts: Counter = Counter()
    kept_all: list[dict[str, Any]] = []

    read_rank = {"direct_edit_hit": 0, "same_edited_file_context": 1, "related_module_or_test": 2}
    run_rank = {"run_verify_strict": 0, "run_verify_inline_py": 1, "run_locate": 2, "run_inspect": 3}

    def total_priority(r: dict[str, Any]) -> tuple[int, int, str]:
        cat = r["category"]
        if cat.startswith("edit_recovery"):
            return (0, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat == "edit_file":
            return (1, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat == "assistant_final":
            return (2, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat == "submit_patch":
            return (3, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat in ("run_verify_strict", "run_verify_inline_py"):
            return (4, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat == "read_file" and r.get("subkind") == "direct_edit_hit":
            return (5, r["turn"], sha256_json([seed, r["sample_id"]]))
        if cat == "run_locate":
            return (6, r["turn"], sha256_json([seed, r["sample_id"]]))
        return (7, r["turn"], sha256_json([seed, r["sample_id"]]))

    for task_key in sorted(by_task):
        t_recs = by_task[task_key]
        selected_task: list[dict[str, Any]] = []

        # 1. edit_file (edit_recovery immune to cap)
        rec_edits = [r for r in t_recs if r["category"].startswith("edit_recovery")]
        norm_edits = sorted(
            [r for r in t_recs if r["category"] == "edit_file"],
            key=lambda r: (r["turn"], sha256_json([seed, r["sample_id"]])),
        )
        selected_task.extend(rec_edits)
        edit_slots = max(0, caps["edit_file"] - len(rec_edits))
        selected_task.extend(norm_edits[:edit_slots])
        if len(norm_edits) > edit_slots:
            capped_counts["edit_file"] += len(norm_edits) - edit_slots

        # 2. read_file (prioritize direct_edit_hit > same_edited_file_context > related)
        reads = sorted(
            [r for r in t_recs if r["tool_name"] == "read_file"],
            key=lambda r: (read_rank.get(r.get("subkind"), 9), r["turn"], sha256_json([seed, r["sample_id"]])),
        )
        selected_task.extend(reads[: caps["read_file"]])
        if len(reads) > caps["read_file"]:
            capped_counts["read_file"] += len(reads) - caps["read_file"]

        # 3. run_command (prioritize strict verify > inline py verify > locate > inspect)
        runs = sorted(
            [r for r in t_recs if r["tool_name"] == "run_command"],
            key=lambda r: (run_rank.get(r["category"], 9), r["turn"], sha256_json([seed, r["sample_id"]])),
        )
        selected_task.extend(runs[: caps["run_command"]])
        if len(runs) > caps["run_command"]:
            capped_counts["run_command"] += len(runs) - caps["run_command"]

        # 4. submit_patch & assistant_final
        for single_tool in ("submit_patch", "assistant_final"):
            items = sorted(
                [r for r in t_recs if r["tool_name"] == single_tool],
                key=lambda r: (r["turn"], sha256_json([seed, r["sample_id"]])),
            )
            limit = caps[single_tool]
            selected_task.extend(items[:limit])
            if len(items) > limit:
                capped_counts[single_tool] += len(items) - limit

        # 5. total_per_task cap (edit_recovery always kept)
        total_cap = caps["total_per_task"]
        if len(selected_task) > total_cap:
            ordered = sorted(selected_task, key=total_priority)
            kept = ordered[:total_cap]
            # Guarantee no edit_recovery ever dropped
            kept_ids = {r["sample_id"] for r in kept}
            for r in ordered[total_cap:]:
                if r["category"].startswith("edit_recovery") and r["sample_id"] not in kept_ids:
                    kept.append(r)
                    kept_ids.add(r["sample_id"])
            capped_counts["total_per_task"] += len(selected_task) - len(kept)
            selected_task = kept

        kept_all.extend(selected_task)

    return kept_all, capped_counts


def _stratified_repo_split(records: list[dict[str, Any]], val_repo_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    """Select ~val_repo_ratio repos for validation while covering all tool types and keeping >=80% edit_recovery in train."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_repo[r["repo"]].append(r)

    all_repos = sorted(by_repo.keys(), key=lambda rp: sha256_json([seed, "repo_split", rp]))
    target_val_repos = max(1, round(len(all_repos) * val_repo_ratio))

    repo_tools = {rp: {r["tool_name"] for r in rows} for rp, rows in by_repo.items()}
    repo_has_rec = {rp: any(r["category"].startswith("edit_recovery") for r in rows) for rp, rows in by_repo.items()}
    repo_rec_cnt = {rp: sum(1 for r in rows if r["category"].startswith("edit_recovery")) for rp, rows in by_repo.items()}
    required_tools = {"edit_file", "read_file", "run_command", "submit_patch", "assistant_final"}

    val_repos: set[str] = set()
    covered_tools: set[str] = set()
    val_rec_total = 0
    total_rec = sum(repo_rec_cnt.values())
    max_val_rec = max(1, total_rec // 5) if total_rec >= 3 else 0

    # First pick at most 1 small recovery repo (with 1-2 recoveries) so validation can also observe recovery
    if max_val_rec > 0:
        rec_candidates = [rp for rp in all_repos if repo_has_rec[rp] and repo_rec_cnt[rp] <= max_val_rec]
        if rec_candidates:
            # Prefer one that also has assistant_final and edit_file
            rec_candidates.sort(key=lambda rp: (-len(repo_tools[rp] & required_tools), len(by_repo[rp]), sha256_json([seed, rp])))
            pick = rec_candidates[0]
            val_repos.add(pick)
            covered_tools |= repo_tools[pick]
            val_rec_total += repo_rec_cnt[pick]

    # Next ensure all required tools are covered using non-recovery repos
    while len(val_repos) < target_val_repos and (required_tools - covered_tools):
        missing = required_tools - covered_tools
        cands = [rp for rp in all_repos if rp not in val_repos and not repo_has_rec[rp]]
        if not cands:
            break
        cands.sort(key=lambda rp: (-len(repo_tools[rp] & missing), -len(repo_tools[rp]), sha256_json([seed, rp])))
        pick = cands[0]
        val_repos.add(pick)
        covered_tools |= repo_tools[pick]

    # Fill remaining validation repo slots deterministically from non-recovery repos with balanced sizes
    for rp in all_repos:
        if len(val_repos) >= target_val_repos:
            break
        if rp in val_repos or repo_has_rec[rp]:
            continue
        val_repos.add(rp)

    train_repos = set(all_repos) - val_repos
    assert not (train_repos & val_repos), "Train/val repository overlap"
    return train_repos, val_repos


def build_dataset(config_path: Path) -> dict[str, Any]:
    cfg, base_dir = load_config(config_path)
    p = cfg["paths"]
    opts = cfg["data"]
    seed = int(opts["seed"])
    max_ctx = int(opts["max_context_tokens"])
    max_final_th_chars = int(opts.get("max_final_thought_chars", 180))
    weights_map: dict[str, float] = {k: float(v) for k, v in opts["sample_weights"].items()}

    merged_cand_path = resolve_path(base_dir, p["merged_candidates"])
    raw_native_path = resolve_path(base_dir, p["raw_native_resolved"])
    edit_reviews_path = resolve_path(base_dir, p["edit_reviews"])
    eval_ids_path = resolve_path(base_dir, p["eval_task_ids"])
    eval_tasks_path = resolve_path(base_dir, p["eval_tasks"])
    tokenizer_path = resolve_path(base_dir, p["tokenizer_json"])
    template_path = resolve_path(base_dir, p["chat_template"])
    tools_path = resolve_path(base_dir, p["tools_json"])
    sys_prompt_path = resolve_path(base_dir, p["system_prompt"])
    output_dir = resolve_path(base_dir, p["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load evaluation exclusion sets
    eval_ids = {ln.strip() for ln in eval_ids_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()}
    eval_meta = {}
    for ln in eval_tasks_path.read_text(encoding="utf-8-sig").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            eval_meta[obj.get("instance_id", obj.get("task_id"))] = obj
    held_tasks = {(norm_repo(eval_meta[t]["repo"]), norm_task(t)) for t in eval_ids if t in eval_meta}
    held_bases = {
        (norm_repo(eval_meta[t]["repo"]), eval_meta[t]["base_commit"].lower())
        for t in eval_ids
        if t in eval_meta and eval_meta[t].get("base_commit")
    }
    held_repos = {norm_repo(eval_meta[t]["repo"]) for t in eval_ids if t in eval_meta}

    # Load edit reviews
    reviews = {}
    for ln in edit_reviews_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            reviews[r["sample_id"]] = r

    # Load merged candidates native_resolved cross-check index
    merged_native_keys = set()
    merged_total = 0
    with merged_cand_path.open(encoding="utf-8") as stream:
        for ln in stream:
            if not ln.strip():
                continue
            merged_total += 1
            if '"native_resolved"' in ln:
                row = json.loads(ln)
                if row.get("tier") == "native_resolved":
                    merged_native_keys.add((row.get("line"), row.get("turn")))

    # Load tokenizer, canonical chat_template, tools, aligned E05 40c6m v2 system prompt
    tok = Tokenizer.from_file(str(tokenizer_path))
    tpl_src = template_path.read_text(encoding="utf-8")
    env = Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    chat_tpl = env.from_string(tpl_src)
    official_tools = json.loads(tools_path.read_text(encoding="utf-8"))
    system_prompt = load_system_prompt(sys_prompt_path)

    sys_prompt_sha = sha256_json(system_prompt)
    tpl_sha = sha256_file(template_path)
    tok_sha = sha256_file(tokenizer_path)

    # Step 1: Parse raw 103 native_resolved trajectories and apply the 6 hard rules (Mode B)
    traj_funnel: Counter = Counter()
    action_funnel: dict[str, Counter] = defaultdict(Counter)
    unescaped_stats: Counter = Counter()
    raw_kept: list[dict[str, Any]] = []

    with raw_native_path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            traj = json.loads(line)
            traj_funnel["total_trajs"] += 1
            repo = norm_repo(traj["repository"])
            task_id = traj["task_id"]
            traj_id = traj["id"]
            base_commit = (traj.get("base_commit") or "").lower()

            # Fail-closed evaluation isolation (task + base_commit + repo)
            if (repo, norm_task(task_id)) in held_tasks or (base_commit and (repo, base_commit) in held_bases):
                traj_funnel["rejected_eval_task_or_base"] += 1
                continue
            if opts.get("strict_repo_disjoint_from_eval", True) and repo in held_repos:
                traj_funnel["rejected_eval_public_repo"] += 1
                continue

            exs = traj.get("sft_examples") or []
            parsed_turns = []
            modified_repo_test = False

            for idx, ex in enumerate(exs):
                rm = ex.get("response_message") or {}
                tcs = rm.get("tool_calls") or []
                reasoning = rm.get("reasoning") or rm.get("reasoning_content") or ""
                if not reasoning and "<|channel>thought" in str(ex.get("completion", "")):
                    comp = str(ex.get("completion", ""))
                    if "<channel|>" in comp:
                        reasoning = comp.split("<|channel>thought", 1)[-1].split("<channel|>", 1)[0].strip()

                obs_str = ""
                if idx + 1 < len(exs):
                    nmsgs = (exs[idx + 1].get("request") or {}).get("messages") or []
                    if nmsgs and nmsgs[-1].get("role") == "tool":
                        obs_str = str(nmsgs[-1].get("content", ""))
                obs = parse_obs(obs_str)

                fname = "<final_text>"
                fargs: dict[str, Any] = {}
                if len(tcs) == 1:
                    fname = tcs[0].get("function", {}).get("name", "unknown")
                    raw_a = tcs[0].get("function", {}).get("arguments")
                    try:
                        fargs = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                    except Exception:
                        fargs = {"_malformed": True}
                elif len(tcs) > 1:
                    fname = "<multi_call>"

                if fname in {"edit_file", "write_file"} and isinstance(fargs, dict):
                    fp = norm_path(fargs.get("filepath"))
                    if fp and is_protected_test_path(fp) and not is_temp_or_aux_path(fp) and obs.get("status") == "ok":
                        modified_repo_test = True

                parsed_turns.append({
                    "idx": idx,
                    "ex": ex,
                    "fname": fname,
                    "fargs": fargs,
                    "reasoning": reasoning,
                    "obs_str": obs_str,
                    "obs": obs,
                    "in_merged": (line_no, idx) in merged_native_keys,
                })

            if modified_repo_test:
                traj_funnel["rejected_modified_repo_test"] += 1
                continue
            traj_funnel["clean_trajs"] += 1

            # Identify surviving valid source edits and last source mutation
            last_source_mut_idx = -1
            surviving_edit_turns: set[int] = set()
            edited_files_info: dict[str, list[tuple[int, str, str]]] = defaultdict(list)

            for pt in parsed_turns:
                idx, fname, fargs, obs = pt["idx"], pt["fname"], pt["fargs"], pt["obs"]
                if fname in {"edit_file", "write_file"} and isinstance(fargs, dict):
                    fp = norm_path(fargs.get("filepath"))
                    if fp and is_source_path(fp) and obs.get("status") == "ok":
                        last_source_mut_idx = max(last_source_mut_idx, idx)
                        if fname == "edit_file":
                            old_sid = f"lora_native_resolved.jsonl:{line_no}:{idx}"
                            rev = reviews.get(old_sid)
                            ok_args = (
                                isinstance(fargs.get("old_string"), str)
                                and len(fargs["old_string"]) > 0
                                and isinstance(fargs.get("new_string"), str)
                                and fargs["old_string"] != fargs["new_string"]
                                and not fargs.get("allow_multiple", False)
                            )
                            rev_rejected = rev is not None and rev.get("decision") == "rejected"
                            if ok_args and not rev_rejected:
                                strat = obs.get("strategy") or (rev or {}).get("observation_strategy") or "unknown"
                                has_lit_nl = "\\n" in fargs["new_string"] and "\n" not in fargs["new_string"]
                                unescaped_stats[f"strat={strat}|lit_nl={has_lit_nl}"] += 1
                                if not (strat == "unescaped" and has_lit_nl):
                                    surviving_edit_turns.add(idx)
                                    edited_files_info[fp].append((idx, fargs["old_string"], fargs["new_string"]))

            # Stable first nonempty submit_patch after last source mutation
            stable_submit_idx = None
            for pt in parsed_turns:
                if pt["idx"] > last_source_mut_idx and pt["fname"] == "submit_patch":
                    obs = pt["obs"]
                    if obs.get("status") == "ok" and (obs.get("patch_size") or 0) > 0 and (obs.get("files_changed") or 0) > 0:
                        stable_submit_idx = pt["idx"]
                        break

            if stable_submit_idx is None:
                traj_funnel["no_stable_nonempty_submit"] += 1
                cutoff_idx = next((pt["idx"] for pt in parsed_turns if pt["fname"] == "submit_patch"), len(parsed_turns) - 1)
            else:
                traj_funnel["has_stable_nonempty_submit"] += 1
                cutoff_idx = stable_submit_idx

            clean_final_after_submit = False
            if stable_submit_idx is not None and stable_submit_idx + 1 < len(parsed_turns):
                nxt = parsed_turns[stable_submit_idx + 1]
                if nxt["fname"] == "<final_text>":
                    clean_final_after_submit = True
                    traj_funnel["clean_final_immediately_after_submit"] += 1
                else:
                    traj_funnel[f"dirty_after_submit:{nxt['fname']}"] += 1

            # Future files read/edited for locate causal link
            future_files_by_idx: dict[int, set[str]] = {}
            acc_files = set(edited_files_info.keys())
            for pt in reversed(parsed_turns[: cutoff_idx + 1]):
                future_files_by_idx[pt["idx"]] = set(acc_files)
                if pt["fname"] in {"read_file", "edit_file"} and isinstance(pt["fargs"], dict):
                    fp = norm_path(pt["fargs"].get("filepath"))
                    if fp:
                        acc_files.add(fp)

            # Edit error turns for edit_recovery detection
            edit_err_turns: dict[int, str] = {}
            for pt in parsed_turns[:cutoff_idx]:
                if pt["fname"] == "edit_file":
                    s_obs = pt["obs_str"]
                    if "mandatory input parameters are not present" in s_obs:
                        edit_err_turns[pt["idx"]] = "missing_arg"
                    elif "FileEditError" in s_obs or "old_string not found" in s_obs or pt["obs"].get("status") == "error":
                        edit_err_turns[pt["idx"]] = "match_fail"

            prev_reads: dict[str, list[tuple[int, int]]] = defaultdict(list)
            consec_narrow_file = None
            consec_narrow_cnt = 0
            seen_cmds: set[str] = set()
            inspect_kept = 0

            for pt in parsed_turns[: cutoff_idx + 1]:
                idx, fname, fargs, obs = pt["idx"], pt["fname"], pt["fargs"], pt["obs"]
                if not pt["reasoning"].strip():
                    action_funnel[fname]["rejected_empty_thought"] += 1
                    continue

                if fname == "edit_file":
                    action_funnel["edit_file"]["seen"] += 1
                    if idx not in surviving_edit_turns:
                        action_funnel["edit_file"]["rejected_not_surviving_or_failed"] += 1
                        continue
                    rec_kind = None
                    for eidx, ekind in edit_err_turns.items():
                        if 0 < idx - eidx <= 6:
                            rec_kind = ekind
                    cat = f"edit_recovery_{rec_kind}" if rec_kind else "edit_file"
                    action_funnel["edit_file"][f"kept_{cat}"] += 1
                    raw_kept.append({
                        "sample_id": f"v2:native:{line_no}:{idx}:edit_file",
                        "repo": repo, "task_id": task_id, "trajectory_id": traj_id,
                        "source_file": "lora_native_resolved.jsonl", "source_line": line_no, "turn": idx,
                        "in_merged_candidates": pt["in_merged"],
                        "tool_name": "edit_file", "category": cat, "subkind": rec_kind,
                        "pt": pt,
                    })
                    consec_narrow_file, consec_narrow_cnt = None, 0
                    continue

                if fname == "read_file":
                    action_funnel["read_file"]["seen"] += 1
                    if obs.get("status") != "ok":
                        action_funnel["read_file"]["rejected_failed"] += 1
                        continue
                    fp = norm_path(fargs.get("filepath")) if isinstance(fargs, dict) else None
                    if not fp or is_temp_or_aux_path(fp):
                        action_funnel["read_file"]["rejected_bad_path"] += 1
                        continue
                    s_line = obs.get("start_line") or (fargs.get("start_line") if isinstance(fargs, dict) else 1) or 1
                    e_line = obs.get("end_line") or (fargs.get("end_line") if isinstance(fargs, dict) else 150) or (s_line + 149)
                    span = max(1, e_line - s_line + 1)

                    if fp == consec_narrow_file and span < 25:
                        consec_narrow_cnt += 1
                    elif span < 25:
                        consec_narrow_file, consec_narrow_cnt = fp, 1
                    else:
                        consec_narrow_file, consec_narrow_cnt = None, 0
                    if consec_narrow_cnt >= 3:
                        action_funnel["read_file"]["rejected_consec_narrow_slice"] += 1
                        continue

                    redundant = False
                    for ps, pe in prev_reads[fp]:
                        inter = max(0, min(e_line, pe) - max(s_line, ps) + 1)
                        if inter / span > 0.80:
                            redundant = True
                            break
                    prev_reads[fp].append((s_line, e_line))
                    if redundant:
                        action_funnel["read_file"]["rejected_redundant_overlap"] += 1
                        continue

                    content = str(obs.get("content") or "")
                    causal_kind = None
                    if fp in edited_files_info:
                        for eidx, old_s, _ in edited_files_info[fp]:
                            if eidx > idx:
                                old_lines = [ln.strip() for ln in old_s.splitlines() if len(ln.strip()) >= 6]
                                if not old_lines or any(ln in content for ln in old_lines[:4]):
                                    causal_kind = "direct_edit_hit"
                                    break
                        if causal_kind is None and any(eidx > idx for eidx, _, _ in edited_files_info[fp]):
                            causal_kind = "same_edited_file_context"
                    elif idx < last_source_mut_idx:
                        edited_pkgs = {efp.split("/")[0] for efp in edited_files_info}
                        if is_protected_test_path(fp) or fp.split("/")[0] in edited_pkgs:
                            causal_kind = "related_module_or_test"

                    if causal_kind is None:
                        action_funnel["read_file"]["rejected_no_causal_link"] += 1
                        continue

                    action_funnel["read_file"][f"kept_{causal_kind}"] += 1
                    raw_kept.append({
                        "sample_id": f"v2:native:{line_no}:{idx}:read_file",
                        "repo": repo, "task_id": task_id, "trajectory_id": traj_id,
                        "source_file": "lora_native_resolved.jsonl", "source_line": line_no, "turn": idx,
                        "in_merged_candidates": pt["in_merged"],
                        "tool_name": "read_file", "category": "read_file", "subkind": causal_kind,
                        "pt": pt,
                    })
                    continue

                consec_narrow_file, consec_narrow_cnt = None, 0

                if fname == "run_command":
                    action_funnel["run_command"]["seen"] += 1
                    cmd = str((fargs or {}).get("command") or "").strip()
                    ckind = classify_run_command(cmd)
                    if ckind in {None, "mutate_or_temp", "bare_test_rejected", "run_script_temp", "other_cmd"}:
                        action_funnel["run_command"][f"rejected_{ckind}"] += 1
                        continue
                    if cmd in seen_cmds:
                        action_funnel["run_command"]["rejected_duplicate_cmd"] += 1
                        continue
                    seen_cmds.add(cmd)
                    exit_code = obs.get("exit_code")
                    stdout = str(obs.get("stdout") or "")
                    if ckind == "inspect":
                        if last_source_mut_idx < 0 or idx <= last_source_mut_idx or idx >= cutoff_idx or inspect_kept >= 1 or exit_code != 0:
                            action_funnel["run_command"]["rejected_inspect_redundant"] += 1
                            continue
                        inspect_kept += 1
                    elif ckind == "locate":
                        if exit_code != 0 or not stdout.strip():
                            action_funnel["run_command"]["rejected_locate_empty_or_fail"] += 1
                            continue
                        fut = future_files_by_idx.get(idx, set())
                        if not any((f in stdout) or (f.rsplit("/", 1)[-1] in stdout) for f in fut):
                            action_funnel["run_command"]["rejected_locate_no_causal_hit"] += 1
                            continue
                    elif ckind in {"verify_strict", "verify_inline_py"}:
                        if exit_code != 0:
                            action_funnel["run_command"][f"rejected_{ckind}_nonzero_exit"] += 1
                            continue

                    action_funnel["run_command"][f"kept_{ckind}"] += 1
                    raw_kept.append({
                        "sample_id": f"v2:native:{line_no}:{idx}:run_command",
                        "repo": repo, "task_id": task_id, "trajectory_id": traj_id,
                        "source_file": "lora_native_resolved.jsonl", "source_line": line_no, "turn": idx,
                        "in_merged_candidates": pt["in_merged"],
                        "tool_name": "run_command", "category": f"run_{ckind}", "subkind": ckind,
                        "pt": pt,
                    })
                    continue

                if fname == "submit_patch":
                    action_funnel["submit_patch"]["seen"] += 1
                    if idx != stable_submit_idx:
                        action_funnel["submit_patch"]["rejected_not_stable_first"] += 1
                        continue
                    action_funnel["submit_patch"]["kept_stable_nonempty"] += 1
                    raw_kept.append({
                        "sample_id": f"v2:native:{line_no}:{idx}:submit_patch",
                        "repo": repo, "task_id": task_id, "trajectory_id": traj_id,
                        "source_file": "lora_native_resolved.jsonl", "source_line": line_no, "turn": idx,
                        "in_merged_candidates": pt["in_merged"],
                        "tool_name": "submit_patch", "category": "submit_patch", "subkind": None,
                        "pt": pt,
                    })

                    if clean_final_after_submit:
                        fin_pt = parsed_turns[stable_submit_idx + 1]
                        short_th = extract_short_native_confirmation(fin_pt["reasoning"], max_final_th_chars)
                        if short_th:
                            action_funnel["assistant_final"]["kept_clean_done"] += 1
                            raw_kept.append({
                                "sample_id": f"v2:native:{line_no}:{fin_pt['idx']}:assistant_final",
                                "repo": repo, "task_id": task_id, "trajectory_id": traj_id,
                                "source_file": "lora_native_resolved.jsonl", "source_line": line_no, "turn": fin_pt["idx"],
                                "in_merged_candidates": False,
                                "tool_name": "assistant_final", "category": "assistant_final", "subkind": "nonempty_submit_done",
                                "short_thought": short_th,
                                "pt": fin_pt,
                            })
                        else:
                            action_funnel["assistant_final"]["rejected_no_thought"] += 1

    # Step 2: Deduplicate per (repo, task_id, tool_name, canonical_args)
    dedup_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for rec in raw_kept:
        canon = "Done" if rec["tool_name"] == "assistant_final" else json.dumps(rec["pt"]["fargs"], sort_keys=True)
        dkey = (rec["repo"], rec["task_id"], rec["tool_name"], canon)
        if dkey not in dedup_map or rec["category"].startswith("edit_recovery"):
            dedup_map[dkey] = rec
    dedup_recs = list(dedup_map.values())

    # Step 3: Enforce per-task caps
    capped_recs, capped_counts = _apply_per_task_caps(dedup_recs, opts["per_task_caps"], seed)

    # Step 4: Render with canonical Gemma 4 template + verify exact BPE token boundaries
    rendered_rows: list[dict[str, Any]] = []
    render_errors: Counter = Counter()

    for rec in capped_recs:
        pt = rec["pt"]
        req = pt["ex"].get("request") or {}
        msgs = normalize_messages_for_template(req.get("messages") or [], system_prompt)
        tools = req.get("tools") or official_tools
        bos = "<bos>"

        final_split_idx: int | None = None
        if rec["tool_name"] == "assistant_final":
            prefix_text = chat_tpl.render(
                messages=msgs, tools=tools, bos_token=bos,
                enable_thinking=True, preserve_thinking=True, add_generation_prompt=True,
            )
            final_msg = {"role": "assistant", "reasoning": rec["short_thought"], "content": "Done"}
            full_text = chat_tpl.render(
                messages=msgs + [final_msg], tools=tools, bos_token=bos,
                enable_thinking=True, preserve_thinking=True, add_generation_prompt=False,
            )
            done_suffix = "Done<turn|>\n"
            if not full_text.endswith("<channel|>" + done_suffix):
                render_errors["bad_final_ending"] += 1
                continue
            pre_done_text = full_text[: -len(done_suffix)]
            pre_done_ids = tok.encode(pre_done_text, add_special_tokens=False).ids
        else:
            rm = pt["ex"].get("response_message") or {}
            tcs = rm.get("tool_calls") or []
            tc_norm = []
            for tc in tcs:
                tc2 = dict(tc)
                fn = dict(tc2.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                tc2["function"] = fn
                tc_norm.append(tc2)
            target_msg = {"role": "assistant", "reasoning": pt["reasoning"], "content": "", "tool_calls": tc_norm}
            full_text = chat_tpl.render(
                messages=msgs + [target_msg], tools=tools, bos_token=bos,
                enable_thinking=True, preserve_thinking=True, add_generation_prompt=False,
            )
            idx_tc = full_text.rfind("<|tool_call>")
            if idx_tc <= 0:
                render_errors["missing_tool_call_marker"] += 1
                continue
            prefix_text = full_text[:idx_tc]
            pre_done_ids = None

        if not full_text.startswith(prefix_text):
            render_errors["prefix_mismatch"] += 1
            continue
        target_text = full_text[len(prefix_text):]
        if rec["tool_name"] != "assistant_final" and prefix_text.endswith("<|channel>thought\n<channel|>"):
            render_errors["empty_thought_conditioning"] += 1
            continue
        if "<|tool_response>response:" in target_text:
            render_errors["tool_response_in_target"] += 1
            continue

        p_ids = tok.encode(prefix_text, add_special_tokens=False).ids
        f_ids = tok.encode(full_text, add_special_tokens=False).ids
        if f_ids[: len(p_ids)] != p_ids:
            render_errors["bpe_prefix_mismatch"] += 1
            continue
        if len(f_ids) > max_ctx:
            render_errors["context_over_limit"] += 1
            continue

        start = len(p_ids)
        if pre_done_ids is not None:
            if f_ids[: len(pre_done_ids)] != pre_done_ids or len(pre_done_ids) <= start or len(pre_done_ids) >= len(f_ids):
                render_errors["bpe_final_split_mismatch"] += 1
                continue
            final_split_idx = len(pre_done_ids)
            thought_toks = final_split_idx - start
            action_done_toks = len(f_ids) - final_split_idx
        else:
            thought_toks = 0
            action_done_toks = len(f_ids) - start

        weight = weights_map[rec["category"]]
        labels = [-100] * start + f_ids[start:]
        row = {
            "schema_version": 2,
            "sample_id": rec["sample_id"],
            "repo": rec["repo"],
            "task_id": rec["task_id"],
            "trajectory_id": rec["trajectory_id"],
            "source_file": rec["source_file"],
            "source_line": rec["source_line"],
            "turn": rec["turn"],
            "in_merged_candidates": rec["in_merged_candidates"],
            "tool_name": rec["tool_name"],
            "category": rec["category"],
            "subkind": rec["subkind"],
            "sample_weight": weight,
            "input_ids": f_ids,
            "attention_mask": [1] * len(f_ids),
            "labels": labels,
            "supervised_start": start,
            "final_split_idx": final_split_idx,
            "context_tokens": len(f_ids),
            "supervised_tokens": len(f_ids) - start,
            "thought_tokens": thought_toks,
            "action_or_done_tokens": action_done_toks,
            "input_ids_sha256": sha256_json(f_ids),
            "system_prompt_sha256": sys_prompt_sha,
            "chat_template_sha256": tpl_sha,
            "tokenizer_sha256": tok_sha,
        }
        rendered_rows.append(row)

    if render_errors:
        raise RuntimeError(f"Non-zero render/alignment errors encountered: {dict(render_errors)}")

    # Step 5: Stratified repository-disjoint train/validation split
    train_repos, val_repos = _stratified_repo_split(rendered_rows, float(opts["validation_repo_ratio"]), seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for row in sorted(rendered_rows, key=lambda r: (r["repo"], r["task_id"], r["turn"], r["sample_id"])):
        split_name = "validation" if row["repo"] in val_repos else "train"
        row["split"] = split_name
        splits[split_name].append(row)

    # Write gzipped partitions deterministically (mtime=0)
    output_hashes = {}
    for split_name, rows in splits.items():
        target = output_dir / f"{split_name}.jsonl.gz"
        tmp = output_dir / f"{split_name}.jsonl.gz.tmp"
        with tmp.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0, compresslevel=6) as gz:
                for row in rows:
                    gz.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp.replace(target)
        output_hashes[target.name] = {"bytes": target.stat().st_size, "sha256": sha256_file(target), "examples": len(rows)}

    def split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_tool = Counter(r["tool_name"] for r in rows)
        by_cat = Counter(r["category"] for r in rows)
        weight_by_tool: dict[str, float] = defaultdict(float)
        for r in rows:
            weight_by_tool[r["tool_name"]] += r["sample_weight"]
        tot_w = sum(weight_by_tool.values()) or 1.0
        ctx_s = sorted(r["context_tokens"] for r in rows)
        return {
            "examples": len(rows),
            "tasks": len({(r["repo"], r["task_id"]) for r in rows}),
            "repositories": len({r["repo"] for r in rows}),
            "by_tool": dict(sorted(by_tool.items())),
            "by_category": dict(sorted(by_cat.items())),
            "effective_weight_share_by_tool": {k: round(v / tot_w, 4) for k, v in sorted(weight_by_tool.items())},
            "context_tokens": {
                "median": ctx_s[len(ctx_s) // 2] if ctx_s else 0,
                "p90": ctx_s[int(len(ctx_s) * 0.9)] if ctx_s else 0,
                "max": ctx_s[-1] if ctx_s else 0,
            },
            "supervised_tokens_total": sum(r["supervised_tokens"] for r in rows),
            "supervised_tokens_by_tool": {
                t: sum(r["supervised_tokens"] for r in rows if r["tool_name"] == t)
                for t in sorted(by_tool)
            },
        }

    manifest = {
        "schema_version": 2,
        "name": cfg["name"],
        "config_sha256": sha256_json(opts),
        "inputs": {
            "merged_candidates": {"bytes": merged_cand_path.stat().st_size, "sha256": sha256_file(merged_cand_path), "total_rows": merged_total, "native_resolved_rows": len(merged_native_keys)},
            "raw_native_resolved": {"bytes": raw_native_path.stat().st_size, "sha256": sha256_file(raw_native_path)},
            "edit_reviews": {"bytes": edit_reviews_path.stat().st_size, "sha256": sha256_file(edit_reviews_path)},
            "eval_task_ids": {"bytes": eval_ids_path.stat().st_size, "sha256": sha256_file(eval_ids_path)},
            "eval_tasks": {"bytes": eval_tasks_path.stat().st_size, "sha256": sha256_file(eval_tasks_path)},
            "tokenizer_json": {"bytes": tokenizer_path.stat().st_size, "sha256": tok_sha},
            "chat_template": {"bytes": template_path.stat().st_size, "sha256": tpl_sha},
            "system_prompt": {"bytes": sys_prompt_path.stat().st_size, "sha256": sha256_file(sys_prompt_path), "normalized_sha256": sys_prompt_sha},
        },
        "repositories": {
            "train": sorted(train_repos),
            "validation": sorted(val_repos),
            "excluded_public_eval": sorted(held_repos),
        },
        "outputs": output_hashes,
        "selection": {
            split_name: [
                {k: v for k, v in row.items() if k not in {"input_ids", "attention_mask", "labels"}}
                for row in rows
            ]
            for split_name, rows in splits.items()
        },
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": 2,
        "status": "ready",
        "train_ready": True,
        "policy": {
            "mode": opts["mode"],
            "strict_repo_disjoint_from_eval": True,
            "train_val_repo_disjoint": True,
            "external_data_included": False,
            "synthetic_shell_wrappers_allowed": False,
            "empty_thought_conditioning_allowed": False,
            "truncation": False,
            "max_context_tokens": max_ctx,
            "per_task_caps": opts["per_task_caps"],
            "sample_weights": weights_map,
        },
        "trajectory_funnel": dict(sorted(traj_funnel.items())),
        "action_funnel": {k: dict(sorted(v.items())) for k, v in sorted(action_funnel.items())},
        "unescaped_edit_audit": dict(sorted(unescaped_stats.items())),
        "counts": {
            "raw_kept_before_dedup": len(raw_kept),
            "after_dedup": len(dedup_recs),
            "capped_out": dict(sorted(capped_counts.items())),
            "after_caps_and_render": len(rendered_rows),
        },
        "splits": {s: split_summary(rows) for s, rows in splits.items()},
        "manifest_sha256": sha256_file(manifest_path),
    }
    receipt_path = output_dir / "preparation_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build E05 v2 pure-native dataset (Plan 1, Mode B)")
    parser.add_argument("--config", required=True, help="Path to dataset_v2.yaml")
    args = parser.parse_args(argv)
    receipt = build_dataset(Path(args.config))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

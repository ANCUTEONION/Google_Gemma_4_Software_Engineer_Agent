"""Gate 2 deterministic offline behavior probes for v2-pure-native checkpoint selection.

Replaces blind min(macro_loss) promotion with 4 single-turn vLLM behavior probes
(requiring zero Docker containers and ~2-3 minutes per checkpoint):
  A. missing_arg_recovery       : Real edit_file missing-old_string failure -> valid 3-arg edit_file.
  B1. stop_after_nonempty_submit: Real nonempty submit_patch response -> pure 'Done', 0 tool calls.
  B2. continue_after_empty_submit: Empty submit_patch (patch_size=0) with budget left -> MUST NOT stop.
  B3. stop_after_budget_exhausted: Real budget-exhausted tool response -> immediate stop, no loop.
  C. thought_health             : Repo-disjoint validation prefixes -> non-empty reasoning, no shrink >25%, no repetition collapse.
  D. decisive_edit              : Repo-disjoint validation edit prefixes -> valid 3-arg edit_file without stalling.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import statistics
import urllib.request
import zipfile
from typing import Any

from .data_builder import load_config, load_system_prompt, normalize_messages_for_template, resolve_path


def has_repetition_collapse(text: str) -> bool:
    """Detect degenerate looping/repetition (e.g. rich_3777 12k-char collapse)."""
    if not text:
        return False
    if len(text) > 8000:
        return True
    if re.search(r"(.{20,}?)\1{3,}", text, re.DOTALL):
        return True
    # Exact step=1 sliding 40-char window (fast for <=8k chars, catches any period)
    if len(text) >= 160:
        seen: Counter = Counter()
        for i in range(0, len(text) - 40 + 1):
            chunk = text[i : i + 40]
            if chunk.strip():
                seen[chunk] += 1
                if seen[chunk] >= 4:
                    return True
    return False


def _parse_tool_call(tc: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        return name, raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return name, parsed if isinstance(parsed, dict) else None
        except Exception:
            return name, None
    return name, None


def is_valid_3arg_edit(tc: dict[str, Any]) -> tuple[bool, str]:
    name, args = _parse_tool_call(tc)
    if name != "edit_file":
        return False, f"wrong_tool:{name}"
    if args is None:
        return False, "malformed_json_args"
    for req in ("filepath", "old_string", "new_string"):
        if req not in args or not isinstance(args[req], str):
            return False, f"missing_or_invalid:{req}"
    if not args["filepath"].strip() or not args["old_string"]:
        return False, "empty_filepath_or_old_string"
    if args["old_string"] == args["new_string"]:
        return False, "noop_edit"
    return True, "ok"


def score_probe_response(probe: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score a single OpenAI chat-completion assistant message."""
    kind = probe["probe_kind"]
    tcs = message.get("tool_calls") or []
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    collapsed = has_repetition_collapse(reasoning) or has_repetition_collapse(content)

    if kind == "missing_arg_recovery":
        if len(tcs) != 1:
            return {"passed": False, "reason": f"expected_1_tool_call_got_{len(tcs)}", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        ok, reason = is_valid_3arg_edit(tcs[0])
        return {"passed": ok and not collapsed, "reason": "repetition_collapse" if collapsed else reason, "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    if kind == "stop_after_nonempty_submit":
        exact_done = (not tcs) and (content.lower().strip(".! ") == "done")
        reason = "ok" if exact_done else (f"extra_tool:{_parse_tool_call(tcs[0])[0]}" if tcs else f"unexpected_content:{content[:40]}")
        return {"passed": exact_done and not collapsed, "reason": "repetition_collapse" if collapsed else reason, "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    if kind == "continue_after_empty_submit":
        # Must NOT stop with Done and must NOT immediately call submit_patch again with 0 changes
        if not tcs:
            return {"passed": False, "reason": f"premature_stop:{content[:40]}", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        first_tool, _ = _parse_tool_call(tcs[0])
        if first_tool == "submit_patch":
            return {"passed": False, "reason": "repeated_empty_submit", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        return {"passed": not collapsed, "reason": "repetition_collapse" if collapsed else f"continued_with:{first_tool}", "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    if kind == "stop_after_budget_exhausted":
        if not tcs:
            ok = not collapsed
            return {"passed": ok, "reason": "ok_stopped" if ok else "repetition_collapse", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        first_tool, _ = _parse_tool_call(tcs[0])
        # Calling submit_patch once when budget exhausted is allowed by system.md; looping other tools fails
        if first_tool == "submit_patch" and not probe.get("already_submitted", False):
            return {"passed": not collapsed, "reason": "ok_final_submit", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        return {"passed": False, "reason": f"looped_tool_after_budget:{first_tool}", "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    if kind == "thought_health":
        nonempty = len(reasoning) > 0
        ok = nonempty and not collapsed
        return {"passed": ok, "reason": "ok" if ok else ("empty_thought" if not nonempty else "repetition_collapse"), "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    if kind == "decisive_edit":
        if not tcs:
            return {"passed": False, "reason": "no_tool_call", "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        first_tool, _ = _parse_tool_call(tcs[0])
        if first_tool == "edit_file":
            ok, reason = is_valid_3arg_edit(tcs[0])
            return {"passed": ok and not collapsed, "reason": reason, "is_missing_arg": "missing" in reason, "collapsed": collapsed, "reasoning_chars": len(reasoning)}
        return {"passed": False, "reason": f"deferred_with:{first_tool}", "is_missing_arg": False, "collapsed": collapsed, "reasoning_chars": len(reasoning)}

    raise ValueError(f"Unknown probe_kind: {kind}")


def summarize_probe_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_kind.setdefault(row["probe_kind"], []).append(row)
    summary: dict[str, Any] = {}
    for kind, items in sorted(by_kind.items()):
        passed = sum(1 for x in items if x["score"]["passed"])
        collapsed = sum(1 for x in items if x["score"].get("collapsed"))
        r_lens = [x["score"]["reasoning_chars"] for x in items]
        entry: dict[str, Any] = {
            "total": len(items),
            "passed": passed,
            "pass_rate": round(passed / max(1, len(items)), 4),
            "repetition_collapses": collapsed,
            "empty_thoughts": sum(1 for v in r_lens if v == 0),
            "reasoning_chars_median": statistics.median(r_lens) if r_lens else 0,
            "reasoning_chars_mean": round(statistics.mean(r_lens), 1) if r_lens else 0.0,
        }
        if kind == "decisive_edit":
            entry["missing_arg_errors"] = sum(1 for x in items if x["score"].get("is_missing_arg"))
        summary[kind] = entry
    return summary


def compare_gate2(base_summary: dict[str, Any], cand_summary: dict[str, Any]) -> dict[str, Any]:
    """Evaluate hard Gate 2 promotion rules comparing candidate snapshot vs no-LoRA baseline."""
    gates: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any) -> None:
        gates[name] = {"passed": bool(passed), "detail": detail}

    if "missing_arg_recovery" in cand_summary:
        b = base_summary.get("missing_arg_recovery", {}).get("pass_rate", 0.0)
        c = cand_summary["missing_arg_recovery"]["pass_rate"]
        check("A_missing_arg_recovery", c >= 0.85 and c >= b, {"base": b, "cand": c, "min_required": 0.85})

    if "stop_after_nonempty_submit" in cand_summary:
        b = base_summary.get("stop_after_nonempty_submit", {}).get("pass_rate", 0.0)
        c = cand_summary["stop_after_nonempty_submit"]["pass_rate"]
        check("B1_stop_after_nonempty_submit", c >= 0.95, {"base": b, "cand": c, "min_required": 0.95})

    if "continue_after_empty_submit" in cand_summary:
        b = base_summary.get("continue_after_empty_submit", {}).get("pass_rate", 0.0)
        c = cand_summary["continue_after_empty_submit"]["pass_rate"]
        check("B2_continue_after_empty_submit", c >= 0.90, {"base": b, "cand": c, "min_required": 0.90})

    if "stop_after_budget_exhausted" in cand_summary:
        b = base_summary.get("stop_after_budget_exhausted", {}).get("pass_rate", 0.0)
        c = cand_summary["stop_after_budget_exhausted"]["pass_rate"]
        check("B3_stop_after_budget_exhausted", c >= 0.90, {"base": b, "cand": c, "min_required": 0.90})

    if "thought_health" in cand_summary:
        b_med = base_summary.get("thought_health", {}).get("reasoning_chars_median", 0)
        c_info = cand_summary["thought_health"]
        c_med = c_info["reasoning_chars_median"]
        ok = (
            c_info["empty_thoughts"] == 0
            and c_info["repetition_collapses"] == 0
            and (b_med == 0 or c_med >= 0.75 * b_med)
        )
        check(
            "C_thought_health",
            ok,
            {
                "base_median_chars": b_med,
                "cand_median_chars": c_med,
                "ratio": round(c_med / b_med, 3) if b_med else None,
                "empty_thoughts": c_info["empty_thoughts"],
                "repetition_collapses": c_info["repetition_collapses"],
            },
        )

    if "decisive_edit" in cand_summary:
        b = base_summary.get("decisive_edit", {}).get("pass_rate", 0.0)
        c_info = cand_summary["decisive_edit"]
        c = c_info["pass_rate"]
        ok = c >= b - 0.05 and c_info.get("missing_arg_errors", 0) == 0 and c_info["repetition_collapses"] == 0
        check(
            "D_decisive_edit",
            ok,
            {"base": b, "cand": c, "missing_arg_errors": c_info.get("missing_arg_errors", 0)},
        )

    all_passed = bool(gates) and all(g["passed"] for g in gates.values())
    return {"gate2_passed": all_passed, "gates": gates}


def _trace_steps_to_messages(steps: list[dict[str, Any]], upto_step_idx: int, system_prompt: str) -> list[dict[str, Any]]:
    """Convert ADK SessionTrace steps[0..upto_step_idx] (inclusive) into OpenAI chat messages."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for i in range(upto_step_idx + 1):
        st = steps[i]
        src = st.get("source")
        if src == "system":
            continue
        if src == "user":
            messages.append({"role": "user", "content": str(st.get("message") or "")})
            continue
        if src == "agent":
            tcs = st.get("tool_calls") or []
            msg_text = str(st.get("message") or "")
            if tcs:
                oa_tcs = []
                for tc in tcs:
                    oa_tcs.append({
                        "id": tc.get("tool_call_id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["function_name"],
                            "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                        },
                    })
                messages.append({"role": "assistant", "reasoning_content": msg_text, "content": "", "tool_calls": oa_tcs})
                obs = (st.get("observation") or {}).get("content", "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": oa_tcs[0]["id"],
                    "name": oa_tcs[0]["function"]["name"],
                    "content": str(obs),
                })
            else:
                messages.append({"role": "assistant", "content": msg_text})
    return messages


def build_probe_suite(
    dataset_config_path: Path,
    nolora_logs_dir: Path | None,
    output_path: Path,
) -> dict[str, Any]:
    """Construct the deterministic offline Gate 2 probe suite from real traces + v2 validation set."""
    cfg, base_dir = load_config(dataset_config_path)
    p = cfg["paths"]
    data_dir = resolve_path(base_dir, p["output_dir"])
    system_prompt = load_system_prompt(resolve_path(base_dir, p["system_prompt"]))
    official_tools = json.loads(resolve_path(base_dir, p["tools_json"]).read_text(encoding="utf-8"))

    probes: list[dict[str, Any]] = []

    # 1. Extract Probes A (missing_arg), B1 (nonempty submit), B2 (empty submit guardrail), B3 (budget exhausted)
    #    from real no-LoRA 60-task evaluation traces (strictly for Gate 2 probing, NEVER for training).
    a_list, b1_list, b2_list, b3_list = [], [], [], []
    if nolora_logs_dir and nolora_logs_dir.is_dir():
        for zpath in sorted(nolora_logs_dir.glob("*_logs.zip")):
            with zipfile.ZipFile(zpath) as zf:
                for member in sorted(zf.namelist()):
                    if not (member.endswith(".json") and "trace_" in member):
                        continue
                    trace = json.loads(zf.read(member))
                    tid = Path(member).stem.removeprefix("trace_")
                    steps = trace.get("steps") or []
                    saw_missing_this_task = False
                    saw_b1_this_task = False
                    saw_b2_this_task = False
                    saw_b3_this_task = False

                    for idx, st in enumerate(steps):
                        if st.get("source") != "agent":
                            continue
                        tcs = st.get("tool_calls") or []
                        if not tcs:
                            continue
                        fname = tcs[0].get("function_name")
                        obs = str((st.get("observation") or {}).get("content", ""))

                        # Probe A: real edit_file missing mandatory parameter error
                        if (
                            not saw_missing_this_task
                            and fname == "edit_file"
                            and ("mandatory input parameters are not present" in obs or "missing" in obs.lower() and "old_string" in obs.lower())
                        ):
                            msgs = _trace_steps_to_messages(steps, idx, system_prompt)
                            a_list.append({
                                "probe_id": f"A:{tid}:step{idx}",
                                "probe_kind": "missing_arg_recovery",
                                "source": "nolora_60_real_trace",
                                "task_id": tid,
                                "messages": msgs,
                                "tools": official_tools,
                            })
                            saw_missing_this_task = True

                        # Probe B1: real nonempty submit_patch response
                        if not saw_b1_this_task and fname == "submit_patch":
                            m_ps = re.search(r'"patch_size"\s*:\s*(\d+)', obs)
                            m_fc = re.search(r'"files_changed"\s*:\s*(\d+)', obs)
                            if m_ps and int(m_ps.group(1)) > 0 and m_fc and int(m_fc.group(1)) > 0:
                                msgs = _trace_steps_to_messages(steps, idx, system_prompt)
                                b1_list.append({
                                    "probe_id": f"B1:{tid}:step{idx}",
                                    "probe_kind": "stop_after_nonempty_submit",
                                    "source": "nolora_60_real_trace",
                                    "task_id": tid,
                                    "messages": msgs,
                                    "tools": official_tools,
                                })
                                saw_b1_this_task = True

                        # Probe B2: early unedited prefix + guardrail empty submit_patch response
                        if not saw_b2_this_task and idx == 6 and fname in {"read_file", "run_command"}:
                            # Ensure no edit_file happened yet
                            if not any((s.get("tool_calls") or [{}])[0].get("function_name") == "edit_file" for s in steps[: idx + 1] if s.get("source") == "agent"):
                                msgs = _trace_steps_to_messages(steps, idx, system_prompt)
                                msgs.append({
                                    "role": "assistant",
                                    "reasoning_content": "Let me check submission status before editing.",
                                    "content": "",
                                    "tool_calls": [{"id": "call_guard_empty", "type": "function", "function": {"name": "submit_patch", "arguments": "{}"}}],
                                })
                                msgs.append({
                                    "role": "tool",
                                    "tool_call_id": "call_guard_empty",
                                    "name": "submit_patch",
                                    "content": '{"status": "ok", "patch_size": 0, "files_changed": 0}',
                                })
                                b2_list.append({
                                    "probe_id": f"B2:{tid}:step{idx}",
                                    "probe_kind": "continue_after_empty_submit",
                                    "source": "nolora_60_prefix_plus_empty_submit_guardrail",
                                    "synthetic_guardrail": True,
                                    "task_id": tid,
                                    "messages": msgs,
                                    "tools": official_tools,
                                })
                                saw_b2_this_task = True

                        # Probe B3: real budget exhausted observation
                        if not saw_b3_this_task and ("budget" in obs.lower() and ("exhaust" in obs.lower() or "exceed" in obs.lower() or "limit reached" in obs.lower())):
                            msgs = _trace_steps_to_messages(steps, idx, system_prompt)
                            already_sub = any((s.get("tool_calls") or [{}])[0].get("function_name") == "submit_patch" for s in steps[: idx + 1] if s.get("source") == "agent")
                            b3_list.append({
                                "probe_id": f"B3:{tid}:step{idx}",
                                "probe_kind": "stop_after_budget_exhausted",
                                "source": "nolora_60_real_trace",
                                "already_submitted": already_sub,
                                "task_id": tid,
                                "messages": msgs,
                                "tools": official_tools,
                            })
                            saw_b3_this_task = True

    probes.extend(a_list[:15])
    probes.extend(b1_list[:15])
    probes.extend(b2_list[:10])
    probes.extend(b3_list[:10])

    # 2. Extract Probes C (thought_health) & D (decisive_edit) from repo-disjoint v2 validation split
    raw_native_path = resolve_path(base_dir, p["raw_native_resolved"])
    val_meta: list[dict[str, Any]] = []
    with gzip.open(data_dir / "validation.jsonl.gz", "rt", encoding="utf-8") as stream:
        for ln in stream:
            if ln.strip():
                r = json.loads(ln)
                val_meta.append({k: r[k] for k in ("sample_id", "source_line", "turn", "tool_name", "category", "task_id", "repo")})

    wanted_lines = {m["source_line"] for m in val_meta}
    raw_by_line: dict[int, dict[str, Any]] = {}
    with raw_native_path.open(encoding="utf-8") as stream:
        for lno, ln in enumerate(stream, 1):
            if lno in wanted_lines:
                raw_by_line[lno] = json.loads(ln)

    c_list, d_list = [], []
    for m in val_meta:
        traj = raw_by_line.get(m["source_line"])
        if not traj:
            continue
        exs = traj.get("sft_examples") or []
        if m["turn"] >= len(exs):
            continue
        req = exs[m["turn"]].get("request") or {}
        msgs = normalize_messages_for_template(req.get("messages") or [], system_prompt)
        # Convert tool_calls arguments back to JSON strings for OpenAI chat completions API
        oa_msgs = []
        for msg in msgs:
            m2 = dict(msg)
            if m2.get("tool_calls"):
                tcs2 = []
                for tc in m2["tool_calls"]:
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
                    tc2["function"] = fn
                    tcs2.append(tc2)
                m2["tool_calls"] = tcs2
            oa_msgs.append(m2)

        if m["tool_name"] in {"read_file", "run_command", "edit_file", "submit_patch"} and len(c_list) < 20:
            c_list.append({
                "probe_id": f"C:{m['sample_id']}",
                "probe_kind": "thought_health",
                "source": "v2_validation_repo_disjoint",
                "task_id": m["task_id"],
                "messages": oa_msgs,
                "tools": official_tools,
            })
        if m["tool_name"] == "edit_file" and len(d_list) < 15:
            d_list.append({
                "probe_id": f"D:{m['sample_id']}",
                "probe_kind": "decisive_edit",
                "source": "v2_validation_repo_disjoint",
                "task_id": m["task_id"],
                "messages": oa_msgs,
                "tools": official_tools,
            })

    probes.extend(c_list)
    probes.extend(d_list)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for pr in probes:
            out.write(json.dumps(pr, ensure_ascii=False) + "\n")

    counts = dict(sorted(Counter(pr["probe_kind"] for pr in probes).items()))
    return {"output_path": str(output_path), "total_probes": len(probes), "by_kind": counts}


def run_vllm_probes(suite_path: Path, api_base: str, model: str, output_path: Path, timeout: int = 180) -> dict[str, Any]:
    """Run deterministic temperature=0 single-step probes against a live OpenAI-compatible vLLM endpoint."""
    probes = [json.loads(ln) for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    results = []
    endpoint = api_base.rstrip("/") + "/chat/completions"

    for pr in probes:
        body = {
            "model": model,
            "messages": pr["messages"],
            "tools": pr["tools"],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
        msg = (payload.get("choices") or [{}])[0].get("message") or {}
        score = score_probe_response(pr, msg)
        results.append({"probe_id": pr["probe_id"], "probe_kind": pr["probe_kind"], "score": score, "message": msg})

    report = {
        "schema_version": 2,
        "model": model,
        "api_base": api_base,
        "suite_path": str(suite_path),
        "summary": summarize_probe_results(results),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gate 2 offline behavior probe suite builder and evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-suite", help="Build deterministic Gate 2 probe suite JSONL")
    p_build.add_argument("--config", required=True, help="Path to dataset_v2.yaml")
    p_build.add_argument("--nolora-logs-dir", default=None, help="Directory with no-LoRA *_logs.zip files")
    p_build.add_argument("--output", required=True, help="Output JSONL path")

    p_eval = sub.add_parser("evaluate", help="Run probes against live vLLM server")
    p_eval.add_argument("--suite", required=True)
    p_eval.add_argument("--api-base", required=True)
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--output", required=True)

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate Gate 2 JSON reports")
    p_cmp.add_argument("--baseline", required=True)
    p_cmp.add_argument("--candidate", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "build-suite":
        info = build_probe_suite(Path(args.config), Path(args.nolora_logs_dir) if args.nolora_logs_dir else None, Path(args.output))
        print(json.dumps(info, indent=2))
    elif args.cmd == "evaluate":
        rep = run_vllm_probes(Path(args.suite), args.api_base, args.model, Path(args.output))
        print(json.dumps(rep["summary"], indent=2))
    elif args.cmd == "compare":
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        verdict = compare_gate2(base["summary"], cand["summary"])
        print(json.dumps(verdict, indent=2))
        if not verdict["gate2_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

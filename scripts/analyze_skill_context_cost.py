"""Inspect ADK request logs and compare completed runs; never invokes a model.

Example:
    python scripts/analyze_skill_context_cost.py RUN_A RUN_B --output tmp/contract_ab.json

Character counts describe visible payload residence, not tokenizer counts or GPU
cache hits. Actual token usage is taken separately from the saved ATIF traces.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re


REQUEST = re.compile(
    r"\nLLM Request:\n-+\nSystem Instruction:\n(.*?)\n-+\nContents:\n(.*?)\n-+\nFunctions:",
    re.DOTALL,
)


def analyze_log(path: Path) -> dict:
    rows, skills, other_requests = [], collections.defaultdict(collections.Counter), 0
    raw = path.read_text(encoding="utf8")
    for system, content in REQUEST.findall(raw):
        if 'Your internal name is "swe_single_agent"' not in system:
            other_requests += 1
            continue
        carried, messages = collections.Counter(), 0
        for line in content.splitlines():
            if not line.startswith("{"):
                continue
            message = json.loads(line)
            messages += 1
            for part in message.get("parts", []):
                response = part.get("function_response") or {}
                if response.get("name") != "load_skill":
                    continue
                payload = response.get("response") or {}
                name, body = payload.get("skill_name"), payload.get("instructions")
                if name and isinstance(body, str):
                    carried[name] += len(body)
                    skills[name]["instruction_occurrences"] += 1
                    skills[name]["carried_characters"] += len(body)
        for name in carried:
            skills[name]["requests_containing_instructions"] += 1
        rows.append({"agent_request": len(rows) + 1, "system_characters": len(system),
                     "message_count": messages, "skill_instruction_characters": dict(carried)})
    return {"agent_requests": len(rows), "other_logged_requests": other_requests,
            "system_characters_per_request": sorted({r["system_characters"] for r in rows}),
            "system_character_exposure": sum(r["system_characters"] for r in rows),
            "skill_instruction_character_exposure": sum(sum(r["skill_instruction_characters"].values()) for r in rows),
            "skills": dict(skills), "requests": rows}


def analyze_run(root: Path) -> dict:
    root = root.resolve()
    summary = json.loads((root / "results/summary.json").read_text(encoding="utf8"))
    tasks = {}
    for path in sorted((root / "agent_logs").glob("*.log")):
        item = analyze_log(path)
        trace_path = root / "results/traces" / f"trace_{path.stem}.json"
        if trace_path.exists():
            trace = json.loads(trace_path.read_text(encoding="utf8"))
            item["trace_reported_token_usage"] = trace.get("final_metrics", {})
            prompts = [(s.get("metrics") or {}).get("prompt_tokens") for s in trace.get("steps", [])]
            item["trace_peak_prompt_tokens"] = max((p for p in prompts if isinstance(p, int)), default=None)
        tasks[path.stem] = item
    config = summary.get("configuration", {})
    return {"root": str(root), "task_contract_mode": config.get("task_contract_mode", "legacy"),
            "configuration": config, "summary": summary,
            "agent_requests": sum(t["agent_requests"] for t in tasks.values()),
            "system_character_exposure": sum(t["system_character_exposure"] for t in tasks.values()),
            "skill_instruction_character_exposure": sum(t["skill_instruction_character_exposure"] for t in tasks.values()),
            "tasks": tasks}


def compare_inputs(runs: list[dict]) -> dict:
    if len(runs) < 2:
        return {"status": "single_run_only"}
    roots = [Path(r["root"]) for r in runs]
    settings = ("max_tool_calls", "max_time_minutes", "max_turns", "timeout_seconds", "selected_task_ids")
    checks = {
        k: all(r["configuration"].get(k) is not None for r in runs)
        and all(r["configuration"][k] == runs[0]["configuration"][k] for r in runs[1:])
        for k in settings
    }
    for name in ("configs/sampling.yaml", "eval_config.yaml",
                 *(f"skills/{skill}/SKILL.md" for skill in (
                     "evidence-search", "python-edit-verify", "patch-review", "check-and-submit"))):
        paths = [root / "sample_submission" / name for root in roots]
        checks[name] = all(p.is_file() for p in paths) and len({p.read_bytes() for p in paths}) == 1
    return {"status": "matched_observed_inputs" if all(checks.values()) else "inputs_differ",
            "checks": checks,
            "unverified": "GPU/cache state, mounted data versions, dependency environment and model identity still require run metadata checks"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = [analyze_run(root) for root in args.runs]
    result = {"method": "logged ADK main-agent requests; skill bodies in function responses only",
              "units": "characters are NOT tokens; trace token totals are reported separately",
              "input_comparison": compare_inputs(runs), "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for run in runs:
        print(json.dumps({k: run[k] for k in ("root", "task_contract_mode", "agent_requests",
              "system_character_exposure", "skill_instruction_character_exposure")}, ensure_ascii=False))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()

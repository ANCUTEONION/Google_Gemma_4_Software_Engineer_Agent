"""Independent 15-point read-only deep audit for the v2-pure-native dataset.

Verifies directly from the serialized train.jsonl.gz / validation.jsonl.gz tensors
using the actual Gemma 4 tokenizer that EVERY historical defect from A/B v1 has been
eliminated and EVERY new v2 correction holds with zero exceptions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from typing import Any

from tokenizers import Tokenizer

from .data_builder import (
    is_protected_test_path,
    load_config,
    norm_repo,
    norm_task,
    resolve_path,
    sha256_file,
    sha256_json,
)


def deep_audit(config_path: Path) -> dict[str, Any]:
    cfg, base_dir = load_config(config_path)
    p = cfg["paths"]
    opts = cfg["data"]
    data_dir = resolve_path(base_dir, p["output_dir"])
    tok = Tokenizer.from_file(str(resolve_path(base_dir, p["tokenizer_json"])))

    eval_ids = {
        ln.strip()
        for ln in resolve_path(base_dir, p["eval_task_ids"]).read_text(encoding="utf-8-sig").splitlines()
        if ln.strip()
    }
    eval_meta = {}
    for ln in resolve_path(base_dir, p["eval_tasks"]).read_text(encoding="utf-8-sig").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            eval_meta[obj.get("instance_id", obj.get("task_id"))] = obj
    held_tasks = {(norm_repo(eval_meta[t]["repo"]), norm_task(t)) for t in eval_ids if t in eval_meta}
    held_repos = {norm_repo(eval_meta[t]["repo"]) for t in eval_ids if t in eval_meta}

    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads((data_dir / "preparation_receipt.json").read_text(encoding="utf-8"))

    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(f"{name}: {detail}")

    # 1. Manifest & file SHA256 integrity
    hash_mismatches = []
    if sha256_file(data_dir / "dataset_manifest.json") != receipt.get("manifest_sha256"):
        hash_mismatches.append("manifest_sha256_mismatch")
    for fname, meta in manifest["outputs"].items():
        fp = data_dir / fname
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            hash_mismatches.append(fname)
    record("manifest_sha256_integrity", not hash_mismatches, {"mismatches": hash_mismatches})

    # Load all rows from serialized gzip files
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for split_name in ("train", "validation"):
        with gzip.open(data_dir / f"{split_name}.jsonl.gz", "rt", encoding="utf-8") as stream:
            for ln in stream:
                if ln.strip():
                    rows_by_split[split_name].append(json.loads(ln))

    all_rows = rows_by_split["train"] + rows_by_split["validation"]

    # 2. Eval task & repo isolation + train/val repo isolation
    eval_task_hits = [r["sample_id"] for r in all_rows if (norm_repo(r["repo"]), norm_task(r["task_id"])) in held_tasks]
    eval_repo_hits = [r["sample_id"] for r in all_rows if norm_repo(r["repo"]) in held_repos]
    tr_repos = {norm_repo(r["repo"]) for r in rows_by_split["train"]}
    va_repos = {norm_repo(r["repo"]) for r in rows_by_split["validation"]}
    overlap_repos = sorted(tr_repos & va_repos)

    record("zero_eval_task_leakage", not eval_task_hits, {"hits": len(eval_task_hits)})
    record("zero_eval_repo_leakage", not eval_repo_hits, {"hits": len(eval_repo_hits), "excluded_repos": sorted(held_repos)})
    record(
        "zero_train_val_repo_overlap",
        not overlap_repos,
        {"train_repos": len(tr_repos), "val_repos": len(va_repos), "overlap": overlap_repos},
    )

    # Decode and verify every single example
    wrapper_hits = []
    over_ctx = []
    empty_thought_hits = []
    no_think_sys_hits = []
    budgetfit_remnants = []
    protected_edit_hits = []
    bad_edit_args_or_lit_nl = []
    tool_resp_in_target_hits = []
    bad_final_format = []
    label_integrity_errors = []
    inspect_count = 0
    per_task_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    per_task_rec_edits: dict[tuple[str, str], int] = defaultdict(int)
    decoded_previews: dict[str, dict[str, Any]] = {}
    tool_token_stats: dict[str, list[int]] = defaultdict(list)
    final_thought_toks: list[int] = []
    final_done_toks: list[int] = []

    for r in all_rows:
        sid = r["sample_id"]
        ids = r["input_ids"]
        labels = r["labels"]
        mask = r["attention_mask"]
        start = r["supervised_start"]
        tname = r["tool_name"]
        cat = r["category"]

        # Basic tensor integrity
        if (
            len(ids) != len(labels)
            or len(ids) != len(mask)
            or any(v != 1 for v in mask)
            or not (0 < start < len(ids))
            or any(v != -100 for v in labels[:start])
            or labels[start:] != ids[start:]
            or sha256_json(ids) != r["input_ids_sha256"]
        ):
            label_integrity_errors.append(sid)
            continue

        if len(ids) > int(opts["max_context_tokens"]):
            over_ctx.append((sid, len(ids)))

        sys_head = tok.decode(ids[:350], skip_special_tokens=False)
        prefix_tail = tok.decode(ids[max(0, start - 220) : start], skip_special_tokens=False)
        target_text = tok.decode(ids[start:], skip_special_tokens=False)

        # Wrapper check across full target & prefix tail
        if "__public_sft_output" in target_text or "__public_sft_output" in prefix_tail:
            wrapper_hits.append(sid)

        # System prompt alignment check
        if "<|think|>" not in sys_head:
            no_think_sys_hits.append(sid)
        if (
            "Budget-Fit" in sys_head
            or "Output a short summary" in sys_head
            or "8 minutes in total" in sys_head
            or "40 tool calls and 6 minutes in total." not in sys_head
        ):
            budgetfit_remnants.append(sid)

        # Target must never supervise tool_response body
        if "<|tool_response>response:" in target_text:
            tool_resp_in_target_hits.append(sid)

        # Tool-specific checks
        if tname == "assistant_final":
            fsplit = r.get("final_split_idx")
            if not isinstance(fsplit, int) or not (start < fsplit < len(ids)):
                bad_final_format.append((sid, "invalid_final_split_idx"))
            else:
                th_dec = tok.decode(ids[start:fsplit], skip_special_tokens=False)
                done_dec = tok.decode(ids[fsplit:], skip_special_tokens=False)
                final_thought_toks.append(fsplit - start)
                final_done_toks.append(len(ids) - fsplit)
                # Verify real nonempty submit_patch response immediately before thought
                m_ps = re.search(r'"patch_size"\s*:\s*(\d+)', prefix_tail)
                m_fc = re.search(r'"files_changed"\s*:\s*(\d+)', prefix_tail)
                nonempty_ok = bool(m_ps and int(m_ps.group(1)) > 0 and m_fc and int(m_fc.group(1)) > 0)
                th_body = th_dec.replace("<channel|>", "").strip()
                dangling_trunc = bool(
                    re.search(r"\b(?:in|of|within|for|to|with|by|from|into|onto|on|at|the|a|an|and|or)\.$", th_body, re.I)
                )
                if (
                    not prefix_tail.endswith("<tool_response|><|channel>thought\n")
                    or not nonempty_ok
                    or not th_dec.endswith("<channel|>")
                    or len(th_body) == 0
                    or dangling_trunc
                    or done_dec != "Done<turn|>\n"
                    or "<eos>" in target_text
                ):
                    bad_final_format.append(
                        (sid, {"nonempty_ok": nonempty_ok, "dangling_trunc": dangling_trunc, "done_dec": done_dec, "th_tail": th_dec[-40:]})
                    )
        else:
            # Must end prefix with non-empty native thought closed by <channel|>
            if prefix_tail.endswith("<|channel>thought\n<channel|>") or not prefix_tail.endswith("<channel|>"):
                empty_thought_hits.append(sid)
            if not target_text.startswith(f"<|tool_call>call:{tname}{{") or not target_text.endswith("<tool_call|><|tool_response>"):
                label_integrity_errors.append(f"{sid}:bad_tool_envelope")

        if tname == "edit_file":
            # Verify filepath, old_string, new_string all present & non-test & no malformed literal \n
            for req_key in ("filepath:", "new_string:", "old_string:"):
                if req_key not in target_text:
                    bad_edit_args_or_lit_nl.append((sid, f"missing_{req_key}"))
            m_fp = re.search(r'filepath:<\|"\|>([^<]+)<\|"\|>', target_text)
            if m_fp and is_protected_test_path(m_fp.group(1)):
                protected_edit_hits.append((sid, m_fp.group(1)))
            m_ns = re.search(r'new_string:<\|"\|>([\s\S]*?)<\|"\|>(?:,old_string:|}<tool_call\|>)', target_text)
            if m_ns:
                ns_val = m_ns.group(1)
                if "\\n" in ns_val and "\n" not in ns_val:
                    bad_edit_args_or_lit_nl.append((sid, "literal_newline_only"))

        if cat == "run_inspect":
            inspect_count += 1

        tkey = (r["repo"], r["task_id"])
        per_task_counts[tkey][tname] += 1
        per_task_counts[tkey]["_total"] += 1
        if cat.startswith("edit_recovery"):
            per_task_rec_edits[tkey] += 1

        tool_token_stats[tname].append(r["supervised_tokens"])
        if cat not in decoded_previews:
            decoded_previews[cat] = {
                "sample_id": sid,
                "split": r["split"],
                "context_tokens": r["context_tokens"],
                "supervised_tokens": r["supervised_tokens"],
                "sample_weight": r["sample_weight"],
                "prefix_tail": prefix_tail[-180:],
                "target_text": target_text[:240],
            }

    # Check per-task caps
    caps = opts["per_task_caps"]
    cap_violations = []
    for tkey, cnt in per_task_counts.items():
        if cnt["read_file"] > caps["read_file"]:
            cap_violations.append((tkey, "read_file", cnt["read_file"]))
        if cnt["run_command"] > caps["run_command"]:
            cap_violations.append((tkey, "run_command", cnt["run_command"]))
        if cnt["submit_patch"] > caps["submit_patch"]:
            cap_violations.append((tkey, "submit_patch", cnt["submit_patch"]))
        if cnt["assistant_final"] > caps["assistant_final"]:
            cap_violations.append((tkey, "assistant_final", cnt["assistant_final"]))
        allowed_edit = max(caps["edit_file"], per_task_rec_edits[tkey])
        if cnt["edit_file"] > allowed_edit:
            cap_violations.append((tkey, "edit_file", cnt["edit_file"]))
        allowed_total = max(caps["total_per_task"], per_task_rec_edits[tkey])
        if cnt["_total"] > allowed_total:
            cap_violations.append((tkey, "total", cnt["_total"]))

    record("tensor_and_label_integrity", not label_integrity_errors, {"errors": label_integrity_errors[:10]})
    record("zero_external_wrapper", not wrapper_hits, {"hits": len(wrapper_hits)})
    record("zero_context_truncation", not over_ctx, {"over_limit": len(over_ctx), "max_allowed": opts["max_context_tokens"]})
    record(
        "zero_empty_thought_conditioning",
        not empty_thought_hits and not no_think_sys_hits,
        {"empty_thought_hits": len(empty_thought_hits), "no_think_sys_hits": len(no_think_sys_hits)},
    )
    record("zero_budgetfit_prompt_remnant", not budgetfit_remnants, {"remnants": len(budgetfit_remnants)})
    record("zero_protected_test_edits", not protected_edit_hits, {"hits": protected_edit_hits})
    record("zero_malformed_or_lit_nl_edits", not bad_edit_args_or_lit_nl, {"hits": bad_edit_args_or_lit_nl})
    record(
        "zero_redundant_git_diff_oversampling",
        (inspect_count / max(1, len(all_rows))) <= 0.03,
        {"inspect_count": inspect_count, "ratio": round(inspect_count / max(1, len(all_rows)), 4)},
    )
    record("zero_tool_response_body_supervised", not tool_resp_in_target_hits, {"hits": len(tool_resp_in_target_hits)})
    record(
        "strict_assistant_final_format",
        not bad_final_format and len(final_done_toks) > 0,
        {
            "count": len(final_done_toks),
            "bad": bad_final_format[:5],
            "thought_tokens_mean": round(sum(final_thought_toks) / max(1, len(final_thought_toks)), 2),
            "done_tokens_mean": round(sum(final_done_toks) / max(1, len(final_done_toks)), 2),
        },
    )
    record("strict_per_task_caps_respected", not cap_violations, {"violations": cap_violations[:10]})

    # Compute effective per-token gradient weight analysis
    per_tok_analysis = {}
    for tname, arr in sorted(tool_token_stats.items()):
        avg_tok = sum(arr) / len(arr)
        avg_w = sum(r["sample_weight"] for r in all_rows if r["tool_name"] == tname) / len(arr)
        per_tok_analysis[tname] = {
            "count": len(arr),
            "mean_sup_tokens": round(avg_tok, 1),
            "mean_sample_weight": round(avg_w, 3),
            "relative_per_token_scale_w_over_T": round(avg_w / avg_tok, 5),
        }

    report = {
        "schema_version": 2,
        "passed": not failures,
        "checks_passed": sum(1 for c in checks.values() if c["passed"]),
        "checks_total": len(checks),
        "failures": failures,
        "checks": checks,
        "totals": {
            "all": len(all_rows),
            "train": len(rows_by_split["train"]),
            "validation": len(rows_by_split["validation"]),
        },
        "per_token_gradient_scale_analysis": per_tok_analysis,
        "decoded_previews": decoded_previews,
    }
    report_path = data_dir / "deep_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Deep-audit v2 pure-native dataset")
    parser.add_argument("--config", required=True, help="Path to dataset_v2.yaml")
    args = parser.parse_args(argv)
    report = deep_audit(Path(args.config))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

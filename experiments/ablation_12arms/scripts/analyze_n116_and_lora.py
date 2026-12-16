"""Re-solve exact official 12h optimal max_time_minutes for N=116 and dissect exact LoRA effects vs Base."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze_ab6p5m as M  # noqa: E402
import analyze_ab6m_all as A  # noqa: E402

DATA = json.loads((HERE / "analysis/analysis_12arms_budget.json").read_text(encoding="utf-8"))


def load_arm_rows(frozen: list[str]) -> dict[str, list[dict[str, Any]]]:
    arms, _ = A.load_all_historical_arms(frozen)
    arms["v2A_orig6m"], _ = M.load_old_current("v2A_orig6m", "v2a_orig6m", frozen)
    arms["v2B_slim6mv2"], _ = M.load_old_current("v2B_slim6mv2", "v2b_slim6mv2", frozen)
    for name in M.NEW_ARMS:
        arms[name], _, _ = M.load_new_arm(name, frozen)
    return arms


def adapter_request_speed(files_dirs: list[Path]) -> dict[str, Any]:
    secs = []
    for fdir in files_dirs:
        reqs = A.read_jsonl(A._find_one(fdir, "adapter_requests.jsonl"))
        finals = {}
        for r in reqs:
            finals[r["sequence"]] = r
        for r in finals.values():
            if r.get("status") == "completed" and isinstance(r.get("seconds"), (int, float)):
                secs.append(float(r["seconds"]))
    return {
        "n_completed_llm_calls": len(secs),
        "sec_per_call_mean": round(statistics.fmean(secs), 2),
        "sec_per_call_median": round(statistics.median(secs), 2),
        "sec_per_call_p90": round(A.percentile(secs, 0.90), 2),
        "total_llm_s": round(sum(secs), 1),
    }


def main() -> None:
    frozen = [l.strip() for l in A.FROZEN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    arms = load_arm_rows(frozen)

    # 1. Exact N=116 mathematical budget calculation
    ohp = DATA["overhead_params"]
    b1 = ohp["boot_stage1_vllm_30runs"]
    bf = ohp["boot_full_30runs"]
    ov = ohp["overshoot_phase1"]
    tobit = DATA["tobit_right_censored_fits"]

    vllm_boots = np.array(
        [c["vllm_boot_s"] for a in DATA["startups"]["per_arm"].values() if a.get("measured") for c in a["chunks"] if c["vllm_boot_s"]],
        dtype=np.float64,
    )
    full_boots = np.array(
        [c["total_boot_s"] for a in DATA["startups"]["per_arm"].values() if a.get("measured") for c in a["chunks"] if c["total_boot_s"]],
        dtype=np.float64,
    )

    print("=== 1. EXACT N=116 OPTIMAL MAX_TIME_MINUTES (p_off=0.18±0.03) ===")
    check_caps = {5.5, 6.0, 6.2, 6.5, 7.0, 7.5, 8.0}
    n116_out: dict[str, Any] = {}
    for oh_name, (b_mu, b_sd, b_arr, d_fixed, o_m, o_s) in [
        ("stage1_real", (b1["mean"], b1["std"], vllm_boots, 10.0, ov["mean"], ov["std"])),
        ("strict_longtail", (bf["mean"], bf["std"], full_boots, 15.0, ov["mean"] + 10.0, math.hypot(ov["std"], 8.0))),
    ]:
        print(f"\n  ======== OVERHEAD: {oh_name} (N=116) ========")
        for arm in ("base_orig6p5m", "v2A_28c8m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m", "v2A_40c8m"):
            mc = M.ARM_CAPS[arm][1]
            print(f"  --- {arm} ---")
            for reg in ("opt_tobit", "pess_all_timeout"):
                for k_lbl, k_val in (("k1.00", 1.00), ("k1.10", 1.10)):
                    grid = M.evaluate_budget_grid(
                        arms[arm],
                        measured_cap=mc,
                        N=116,
                        p_off=0.18,
                        p_off_sd=0.03,
                        drift_k=k_val,
                        regime=reg,
                        boot_mu=b_mu,
                        boot_sd=b_sd,
                        docker_d=d_fixed,
                        o_med=ov["median"],
                        o_mean=o_m,
                        o_sd=o_s,
                        tobit_fit=tobit[arm],
                        do_bootstrap_caps=check_caps,
                        boot_samples=b_arr,
                    )
                    p99 = M.max_feasible_cap(grid, 0.99)
                    p95 = M.max_feasible_cap(grid, 0.95)
                    by_c = {r["cap_min"]: r for r in grid}
                    c99 = f"{p99['cap_min']:.2f}m" if p99 else "<4.0m"
                    c95 = f"{p95['cap_min']:.2f}m" if p95 else "<4.0m"
                    key = f"{oh_name}|{arm}|{reg}|{k_lbl}"
                    n116_out[key] = {
                        "p99": p99,
                        "p95": p95,
                        "at_6p0": by_c.get(6.0),
                        "at_6p5": by_c.get(6.5),
                        "at_7p0": by_c.get(7.0),
                        "at_8p0": by_c.get(8.0),
                    }
                    print(
                        f"    {reg:16s} {k_lbl}: P99={c99:6s} P95={c95:6s} | "
                        f"P@6.0={by_c[6.0]['p_complete']*100:5.1f}% "
                        f"P@6.5={by_c[6.5]['p_complete']*100:5.1f}% "
                        f"P@7.0={by_c[7.0]['p_complete']*100:5.1f}% "
                        f"P@8.0={by_c[8.0]['p_complete']*100:5.1f}% "
                        f"(E@8m={by_c[8.0]['mean_h']:.2f}h±{by_c[8.0]['sd_h']:.2f}h)"
                    )

    # 2. Dissect LoRA effect vs Base (Speed, Tokens, Behavior, Repo, Flips)
    print("\n=== 2. LLM CALL LATENCY & THROUGHPUT (LORA OVERHEAD CHECK) ===")
    vllm_map = {
        "base_orig6p5m": [HERE / f"runs/base_orig6p5m/chunk{i}_v1/files" for i in (1, 2, 3)],
        "v2a_slim6p5m": [HERE / f"runs/v2a_slim6p5m/chunk{i}_v1/files" for i in (1, 2, 3)],
        "v2A_orig6m": [PROJECT / f"tmp/ablation_6m_v2a_v2b_20261201/runs/v2a_orig6m/chunk{i}_v1/files" for i in (1, 2, 3)],
        "v2A_28c8m": [PROJECT / f"tmp/v2a_ablation_75_run/runs/28c8m/chunk{i}_v4/files" for i in (1, 2, 3)],
        "v2A_40c8m": [PROJECT / f"tmp/v2a_ablation_75_run/runs/40c8m/chunk{i}_v4/files" for i in (1, 2, 3)],
        "v2B_28c6m": [PROJECT / f"tmp/v2b_ablation_75_run/runs/28c6m/chunk{i}_v1/files" for i in (1, 2, 3)],
    }
    speeds = {}
    for arm, dirs in vllm_map.items():
        sp = adapter_request_speed(dirs)
        s = DATA["summaries_full"][arm]
        tot_tok = s["total_tokens_total"]
        # Also pull completion/output tokens from rows
        comp_tok = sum(int(r.get("completion_tokens") or r.get("output_tokens") or 0) for r in arms[arm])
        prompt_tok = sum(int(r.get("prompt_tokens") or r.get("input_tokens") or 0) for r in arms[arm])
        sp["total_tokens"] = tot_tok
        sp["prompt_tokens"] = prompt_tok
        sp["completion_tokens"] = comp_tok
        sp["out_tok_per_llm_s"] = round(comp_tok / sp["total_llm_s"], 1) if sp["total_llm_s"] and comp_tok else None
        sp["out_tok_per_call"] = round(comp_tok / sp["n_completed_llm_calls"], 1) if comp_tok else None
        speeds[arm] = sp
        print(
            f"  {arm:14s} calls={sp['n_completed_llm_calls']:4d} sec/call={sp['sec_per_call_mean']:5.2f}s (med {sp['sec_per_call_median']:4.2f}s, p90 {sp['sec_per_call_p90']:5.2f}s) "
            f"llm_sum={sp['total_llm_s']/3600:.2f}h out_tok={comp_tok/1e6:.2f}M out_tok/call={sp['out_tok_per_call']} tok/s={sp['out_tok_per_llm_s']}"
        )

    print("\n=== 3. BASE vs LORA BEHAVIOR & REPO COMPARISON ===")
    for arm in ("base_orig6p5m", "v2A_orig6m", "v2A_28c8m", "v2A_40c8m", "nolora_40c8m"):
        s = DATA["summaries_full"][arm]
        s60 = DATA["summaries_common60"][arm]
        tr = DATA["trace_audits"].get(arm)
        repo_str = " ".join(f"{k.split('/')[-1]}={v['resolved']}/{v['total']}" for k, v in s["by_repo"].items())
        th = tr["thinking_chars_per_step"]["mean"] if tr else None
        fe = tr["first_edit_call_idx"]["mean"] if tr else None
        ne = tr["never_edited_tasks"] if tr else None
        ef = tr["edit_file_fail_rate"] * 100 if tr else None
        print(
            f"  {arm:14s} R={s['resolved']}/{s['n']} (60t:{s60['resolved']}/60) nonEmpty={s['non_empty_patch_count']}/{s['n']} "
            f"prec|nonEmpty={s['resolved_given_non_empty']*100:.1f}% capHit={s.get('hit_call_cap_all')} "
            f"calls={s['calls_all']['mean']:.1f} tok={s['total_tokens_total']/1e6:.2f}M "
            f"| think={th} firstEdit={fe} neverEdit={ne} editFail={ef}% | {repo_str}"
        )

    print("\n=== 4. TASK FLIPS: BASE vs v2A ===")
    for left, right in [
        ("v2A_40c8m", "nolora_40c8m"),
        ("v2A_28c8m", "base_orig6p5m"),
        ("v2A_orig6m", "base_orig6p5m"),
        ("v2A_40c8m", "base_orig6p5m"),
    ]:
        p = A.paired_compare(arms[left], arms[right], left, right)
        print(f"  {left} ({p['left_resolved']}) vs {right} ({p['right_resolved']}) [n={p['common_n']}]:")
        print(f"    {left} ONLY ({p['left_only_count']}): {p['left_only_ids']}")
        print(f"    {right} ONLY ({p['right_only_count']}): {p['right_only_ids']}")

    (HERE / "analysis/n116_and_lora_dissection.json").write_text(
        json.dumps({"n116": n116_out, "speeds": speeds}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

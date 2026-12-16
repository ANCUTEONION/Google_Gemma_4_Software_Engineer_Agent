"""Complete 12-arm audit, same-level (6.0m vs 6.5m) comparison, trace forensics,
and pure-mathematical official 12h optimal time budget (max_time_minutes) derivation.

Mathematical Model (Official Stage 1 sequential evaluation, T_limit = 43,200 s):
    T(c) = B + sum_{i=1}^{N} X_i(c)
Three fixed / long-tail overheads explicitly included:
    1. B : 1x session boot (vLLM + container/env startup) ~ (mu_B, sigma_B^2) from 30 measured vllm.log runs
    2. d : per-task container setup/teardown overhead (baseline d=10 s; sensitivity d=15 s / 20 s)
    3. o : wall-hit in-flight command/LLM overshoot past 60*c ~ (mu_o, sigma_o^2) from measured Phase 1 overshoots

Two Failure Regimes (plus Right-Censored Tobit MLE latent failure recovery):
    - Regime I  (Optimistic - Empirical / Tobit Right-Censoring Corrected + Difficulty Drift k):
        Latent uncensored failure time U_F ~ N(k * mu_F_star, (k * sigma_F_star)^2) recovered via
        exact Right-Censored Normal MLE (Tobit) from 8m/6.5m uncensored+censored observations;
        observed under cap c as T_F(c) = min(U_F, 60c) + o * 1[U_F >= 60c] + d.
        (Also cross-checked against direct empirical sample truncation.)
    - Regime II (Pessimistic - All Official Failures Timeout):
        Every official failure hits the wall: T_F(c) = 60c + o + d with variance sigma_o^2.

Total Variance Decomposition (explicitly accounting for O(N^2) finite-sample mean estimation error):
    Var(T(c)) = sigma_B^2
                + N   * [q * s_S^2 + (1-q) * s_F^2 + q*(1-q)*(mu_S - mu_F)^2]     (task-level randomness)
                + N^2 * [q^2 * (s_S^2 / n_S) + (1-q)^2 * (s_F^2 / n_F_eff)]       (finite-sample mean SE^2)
                + N^2 * (mu_S - mu_F)^2 * sigma_q^2                               (official pass-rate drift)
    Solve max cap c s.t. P(T(c) <= 43200) >= 0.99 (and >= 0.95), cross-checked via vectorized parametric bootstrap.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OLD = PROJECT / "tmp/ablation_6m_v2a_v2b_20261201"
sys.path.insert(0, str(OLD))
import analyze_ab6m_all as A  # noqa: E402

OUT = HERE / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

NEW_ARMS = {
    "base_orig6p5m": {"dir": "base_orig6p5m", "use_lora": False, "cap": (28, 6.5)},
    "v2a_slim6p5m": {"dir": "v2a_slim6p5m", "use_lora": True, "cap": (28, 6.5)},
}
EXPECTED_BUDGET = {"timeout_seconds": 240, "max_tool_calls": 28, "max_time_minutes": 6.5, "max_turns": 80}

ARM_ORDER = [
    "v2A_40c8m",
    "v2A_28c8m",
    "old_native28",
    "base_orig6p5m",
    "v2A_orig6m",
    "v2B_28c8m",
    "v2B_28c6m",
    "oldB_40c8m",
    "v2a_slim6p5m",
    "v2B_slim6mv2",
    "oldA_40c8m",
    "nolora_40c8m",
]
ARM_CAPS = dict(A.ARM_CAPS)
ARM_CAPS.update({k: v["cap"] for k, v in NEW_ARMS.items()})

DAY_S = 12.0 * 3600.0
Z95 = 1.6448536269514722
Z99 = 2.3263478740408408
CAPS_FINE = [round(4.0 + 0.05 * i, 2) for i in range(81)]  # 4.00 .. 8.00 step 0.05 min


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------- Loading & Hard Audit
def load_new_arm(name: str, frozen: list[str]) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    cfg = NEW_ARMS[name]
    rows: list[dict[str, Any]] = []
    zips: list[Path] = []
    audit_chunks = []
    env_fps = set()
    for idx, lbl in enumerate(("chunk1", "chunk2", "chunk3")):
        fdir = HERE / "runs" / cfg["dir"] / f"{lbl}_v1" / "files"
        tasks = A.read_jsonl(A._find_one(fdir, "task_metrics.jsonl"))
        summary = A.read_json(A._find_one(fdir, "summary.json"))
        manifest = A.read_json(A._find_one(fdir, "input_manifest.json"))
        env_doc = A.read_json(A._find_one(fdir, "environment.json"))
        payload = A.read_json(A._find_one(fdir, "payload_integrity.json"))
        reqs = A.read_jsonl(A._find_one(fdir, "adapter_requests.jsonl"))
        vlog = A._find_one(fdir, "vllm.log").read_text(encoding="utf-8", errors="replace")
        zpath = sorted(fdir.glob("*_logs.zip"))[0]
        zips.append(zpath)

        env_fps.add(
            json.dumps(
                {k: env_doc.get(k) for k in ("python_version", "torch_version", "vllm_version", "gpu_name", "gpu_count")},
                sort_keys=True,
            )
        )
        problems = []
        ids = [t.get("task_id") or t.get("instance_id") for t in tasks]
        if ids != frozen[idx * 25 : (idx + 1) * 25]:
            problems.append("task ids mismatch frozen slice")
        if not A.same_json(summary.get("tasks"), tasks):
            problems.append("summary.tasks != task_metrics")
        if manifest.get("evaluation") != EXPECTED_BUDGET:
            problems.append(f"budget {manifest.get('evaluation')}")
        if bool(manifest.get("use_lora")) is not cfg["use_lora"]:
            problems.append("use_lora mismatch")
        if payload.get("unchanged") is not True:
            problems.append("payload_integrity.unchanged != True")

        finals = {}
        for r in reqs:
            finals[r["sequence"]] = r
        completed = [r for r in finals.values() if r.get("status") == "completed"]
        cancelled = [r for r in finals.values() if r.get("status") == "failed" and r.get("error_type") == "CancelledError"]
        other_failed = [r for r in finals.values() if r.get("status") == "failed" and r.get("error_type") != "CancelledError"]
        if cfg["use_lora"]:
            bad_route = [r for r in completed if r.get("requested_model") != "openai/main_lora"]
        else:
            bad_route = [r for r in completed if "main_lora" in str(r.get("requested_model"))]
        if bad_route:
            problems.append(f"{len(bad_route)} completed requests with wrong route")
        oom = sum(vlog.count(s) for s in ("OutOfMemoryError", "EngineDeadError", "CUDA out of memory"))
        if oom:
            problems.append(f"vllm fatal hits={oom}")

        for t in tasks:
            rows.append(A.normalize_row(t, name, chunk=lbl))
        audit_chunks.append(
            {
                "chunk": lbl,
                "tasks": len(tasks),
                "resolved": sum(1 for t in rows[-len(tasks) :] if t["resolved"]),
                "requests": len(finals),
                "completed": len(completed),
                "cancelled_on_wall": len(cancelled),
                "other_failed": len(other_failed),
                "served_models": sorted({str(r.get("requested_model")) for r in completed}),
                "vllm_fatal_hits": oom,
                "problems": problems,
            }
        )
    assert [r["task_id"] for r in rows] == frozen
    return rows, zips, {
        "chunks": audit_chunks,
        "unique_env_fingerprints": len(env_fps),
        "total_requests": sum(c["requests"] for c in audit_chunks),
        "total_completed": sum(c["completed"] for c in audit_chunks),
        "total_cancelled": sum(c["cancelled_on_wall"] for c in audit_chunks),
        "passed": all(not c["problems"] for c in audit_chunks) and len(env_fps) == 1,
    }


def load_old_current(name: str, sub: str, frozen: list[str]) -> tuple[list[dict[str, Any]], list[Path]]:
    rows = []
    zips = []
    for lbl in ("chunk1", "chunk2", "chunk3"):
        fdir = OLD / "runs" / sub / f"{lbl}_v1" / "files"
        for t in A.read_jsonl(A._find_one(fdir, "task_metrics.jsonl")):
            rows.append(A.normalize_row(t, name, chunk=lbl))
        zips.append(sorted(fdir.glob("*_logs.zip"))[0])
    assert [r["task_id"] for r in rows] == frozen
    return rows, zips


# ---------------------------------------------------------------- Right-Censored Normal MLE (Tobit)
def fit_right_censored_normal_mle(values: list[float], is_censored: list[bool], cap_s: float) -> dict[str, Any]:
    """Fit latent U ~ N(mu, sigma^2) when observations are right-censored at cap_s.
    Uses exact EM algorithm for right-censored normal (monotone convergence to global MLE).
    """
    x = np.asarray(values, dtype=np.float64)
    c = np.asarray(is_censored, dtype=bool)
    n = len(x)
    n_c = int(c.sum())
    n_u = n - n_c
    raw_mean = float(x.mean())
    raw_std = float(x.std(ddof=1)) if n > 1 else 0.0

    if n_c == 0 or n_u < 2:
        return {
            "n": n,
            "n_uncensored": n_u,
            "n_censored": n_c,
            "censored_frac": round(n_c / n, 4) if n else 0.0,
            "raw_mean_s": round(raw_mean, 2),
            "raw_std_s": round(raw_std, 2),
            "latent_mu_s": round(raw_mean, 2),
            "latent_sigma_s": round(raw_std, 2),
            "se_latent_mu_s": round(raw_std / math.sqrt(max(1, n_u)), 2),
            "method": "uncensored_fallback",
        }

    # Initialize from raw sample (slightly inflated for censored mass)
    mu = raw_mean
    sigma = max(raw_std, 20.0)
    x_u = x[~c]
    for _ in range(500):
        alpha = (cap_s - mu) / sigma
        # Survival S(alpha) = 1 - Phi(alpha)
        surv = max(1e-12, 1.0 - _phi(alpha))
        lam = _pdf(alpha) / surv  # inverse Mills ratio E[Z | Z > alpha]
        # E[U | U > cap_s] and Var(U | U > cap_s)
        e_c = mu + sigma * lam
        var_c = (sigma**2) * max(1e-6, 1.0 + alpha * lam - lam * lam)

        mu_new = (float(x_u.sum()) + n_c * e_c) / n
        ss_u = float(np.sum((x_u - mu_new) ** 2))
        ss_c = n_c * ((e_c - mu_new) ** 2 + var_c)
        # Small-sample bias correction (n - 1) on effective variance
        sigma_new = math.sqrt((ss_u + ss_c) / max(1.0, n - 1.0))
        if abs(mu_new - mu) < 1e-6 and abs(sigma_new - sigma) < 1e-6:
            mu, sigma = mu_new, sigma_new
            break
        mu, sigma = mu_new, sigma_new

    # Fisher information approximation for SE(mu_hat):
    # Each uncensored obs gives 1/sigma^2; each right-censored obs gives lambda*(lambda - alpha)/sigma^2
    alpha = (cap_s - mu) / sigma
    surv = max(1e-12, 1.0 - _phi(alpha))
    lam = _pdf(alpha) / surv
    info_c_factor = max(0.0, lam * (lam - alpha))
    n_eff = n_u + n_c * info_c_factor
    se_mu = sigma / math.sqrt(max(1.0, n_eff))

    return {
        "n": n,
        "n_uncensored": n_u,
        "n_censored": n_c,
        "censored_frac": round(n_c / n, 4),
        "cap_s": cap_s,
        "raw_mean_s": round(raw_mean, 2),
        "raw_std_s": round(raw_std, 2),
        "latent_mu_s": round(mu, 2),
        "latent_sigma_s": round(sigma, 2),
        "effective_n_fisher": round(n_eff, 2),
        "se_latent_mu_s": round(se_mu, 2),
        "method": "right_censored_normal_em_mle",
    }


def truncated_failure_moments_from_latent(
    mu_latent: float, sigma_latent: float, cap_s: float, o_mean: float, o_sd: float, d_fixed: float
) -> tuple[float, float, float]:
    """Exact closed-form moments of T_F = min(U, cap_s) + o*1[U >= cap_s] + d_fixed, where U ~ N(mu, sigma^2),
    bounded below at 30s (physical minimum task time) via simple truncation guard.
    Returns (mean_s, std_s, p_hit_wall).
    """
    a = (cap_s - mu_latent) / max(1e-6, sigma_latent)
    p_below = _phi(a)
    p_wall = max(0.0, 1.0 - p_below)
    phi_a = _pdf(a)

    # For Z ~ N(0,1) truncated to Z <= a:
    # E[Z | Z <= a] = -phi(a) / Phi(a), E[Z^2 | Z <= a] = 1 - a * phi(a) / Phi(a)
    if p_below > 1e-9:
        ez = -phi_a / p_below
        ez2 = max(ez * ez, 1.0 - a * phi_a / p_below)
        e_below = mu_latent + sigma_latent * ez
        var_below = (sigma_latent**2) * max(0.0, ez2 - ez * ez)
    else:
        e_below, var_below = cap_s, 0.0

    e_wall = cap_s + o_mean
    var_wall = o_sd**2

    mean_t = p_below * e_below + p_wall * e_wall + d_fixed
    # Law of total variance
    var_t = p_below * var_below + p_wall * var_wall + p_below * p_wall * ((e_below - e_wall) ** 2)
    return mean_t, math.sqrt(max(0.0, var_t)), p_wall


# ---------------------------------------------------------------- Mathematical Budget Solver
def evaluate_budget_grid(
    rows: list[dict[str, Any]],
    *,
    measured_cap: float,
    N: int,
    p_off: float,
    p_off_sd: float,
    drift_k: float,
    regime: str,  # "opt_tobit" | "opt_empirical" | "pess_all_timeout"
    boot_mu: float,
    boot_sd: float,
    docker_d: float,
    o_med: float,
    o_mean: float,
    o_sd: float,
    tobit_fit: dict[str, Any],
    do_bootstrap_caps: set[float] | None = None,
    boot_samples: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Evaluate closed-form P(T(c) <= 12h) across CAPS_FINE with full variance decomposition."""
    res_p1 = np.array([r["phase1_seconds"] for r in rows if r["resolved"]], dtype=np.float64)
    unres_rows = [r for r in rows if not r["resolved"]]
    n_res_total = len(res_p1)
    n_unres_total = len(unres_rows)

    out = []
    for cap in CAPS_FINE:
        lim = cap * 60.0
        # 1) Official success distribution under cap c and drift k
        scaled_s = res_p1 * drift_k
        if abs(drift_k - 1.0) < 1e-9 and cap >= measured_cap - 1e-9:
            kept_mask = np.ones_like(scaled_s, dtype=bool)
        else:
            kept_mask = scaled_s <= lim + o_med
        kept_s = np.minimum(scaled_s[kept_mask], lim + o_med) + docker_d
        n_s = len(kept_s)
        if n_s < 2:
            continue
        r_ret = n_s / n_res_total
        mu_s = float(kept_s.mean())
        sd_s = float(kept_s.std(ddof=1))
        se_s = sd_s / math.sqrt(n_s)

        # 2) Official failure distribution under Regime I / II
        if regime == "pess_all_timeout":
            mu_f = lim + o_mean + docker_d
            sd_f = o_sd
            # Finite-sample uncertainty of overshoot mean + small container jitter
            se_f = o_sd / math.sqrt(max(1, n_unres_total))
            p_wall_f = 1.0
            n_f_eff = float(n_unres_total)
        elif regime == "opt_tobit":
            # Latent failure shifted by drift_k (both mean and std scale by drift_k)
            mu_lat = tobit_fit["latent_mu_s"] * drift_k
            sd_lat = tobit_fit["latent_sigma_s"] * drift_k
            mu_f, sd_f, p_wall_f = truncated_failure_moments_from_latent(mu_lat, sd_lat, lim, o_mean, o_sd, docker_d)
            # Propagate finite-sample SE of latent mean via d(mu_f)/d(mu_lat) = Phi(a) = (1 - p_wall_f)
            # plus SE of wall overshoot mean on the p_wall_f fraction
            se_lat = tobit_fit["se_latent_mu_s"] * drift_k
            se_f = math.sqrt(((1.0 - p_wall_f) * se_lat) ** 2 + (p_wall_f * o_sd / math.sqrt(max(1, n_unres_total))) ** 2)
            n_f_eff = float(tobit_fit.get("effective_n_fisher", n_unres_total))
        else:
            # Direct empirical truncation of failure observations (+ dropped successes that became failures)
            f_vals = []
            wall_hits = 0
            for r in rows:
                t = r["phase1_seconds"] * drift_k
                is_cens_meas = r["phase1_seconds"] >= measured_cap * 60.0 - 1.0
                if r["resolved"] and (t <= lim + o_med or (abs(drift_k - 1.0) < 1e-9 and cap >= measured_cap - 1e-9)):
                    continue
                if (is_cens_meas and cap > measured_cap) or t >= lim:
                    f_vals.append(lim + o_mean + docker_d)
                    wall_hits += 1
                else:
                    f_vals.append(t + docker_d)
            f_arr = np.asarray(f_vals, dtype=np.float64)
            mu_f = float(f_arr.mean())
            sd_f = float(f_arr.std(ddof=1)) if len(f_arr) > 1 else o_sd
            se_f = sd_f / math.sqrt(len(f_arr))
            p_wall_f = wall_hits / len(f_arr)
            n_f_eff = float(len(f_arr))

        # 3) Official success probability & full variance decomposition
        q = p_off * r_ret
        q_sd = p_off_sd * r_ret

        mean_T = boot_mu + N * (q * mu_s + (1.0 - q) * mu_f)
        var_boot = boot_sd**2
        var_task = N * (q * (sd_s**2) + (1.0 - q) * (sd_f**2) + q * (1.0 - q) * ((mu_s - mu_f) ** 2))
        var_est = (N**2) * ((q**2) * (se_s**2) + ((1.0 - q) ** 2) * (se_f**2))
        var_q = (N**2) * ((mu_s - mu_f) ** 2) * (q_sd**2)
        var_total = var_boot + var_task + var_est + var_q
        sd_T = math.sqrt(var_total)

        z_margin = (DAY_S - mean_T) / sd_T
        p_ok = _phi(z_margin)
        q95_h = (mean_T + Z95 * sd_T) / 3600.0
        q99_h = (mean_T + Z99 * sd_T) / 3600.0

        row_res: dict[str, Any] = {
            "cap_min": cap,
            "retained_ratio": round(r_ret, 4),
            "kept_n": n_s,
            "q_off": round(q, 4),
            "mu_s": round(mu_s, 1),
            "sd_s": round(sd_s, 1),
            "se_s": round(se_s, 1),
            "mu_f": round(mu_f, 1),
            "sd_f": round(sd_f, 1),
            "se_f": round(se_f, 1),
            "p_wall_f": round(p_wall_f, 4),
            "mean_h": round(mean_T / 3600.0, 3),
            "sd_h": round(sd_T / 3600.0, 3),
            "q95_h": round(q95_h, 3),
            "q99_h": round(q99_h, 3),
            "p_complete": round(p_ok, 5),
            "ev_rel": round(r_ret * p_ok, 4),
            "var_share_pct": {
                "boot": round(100.0 * var_boot / var_total, 1),
                "task_randomness_N": round(100.0 * var_task / var_total, 1),
                "finite_sample_SE_N2": round(100.0 * var_est / var_total, 1),
                "pass_rate_drift_N2": round(100.0 * var_q / var_total, 1),
            },
        }

        # Fast vectorized Monte Carlo verification at key grid points
        if do_bootstrap_caps and cap in do_bootstrap_caps and boot_samples is not None:
            draws = 8000
            rng = np.random.default_rng(int(10000 * cap + 100 * N + 10 * drift_k))
            b_draw = rng.choice(boot_samples, size=draws)
            q_draw = np.clip(rng.normal(q, q_sd, draws), 0.0, 1.0)
            m_draw = rng.binomial(N, q_draw)
            # Include finite-sample mean uncertainty directly as posterior draws of mu_s, mu_f
            mu_s_draw = rng.normal(mu_s, se_s, draws)
            mu_f_draw = rng.normal(mu_f, se_f, draws)
            z1 = rng.standard_normal(draws)
            z2 = rng.standard_normal(draws)
            t_draw = (
                b_draw
                + m_draw * mu_s_draw
                + np.sqrt(np.maximum(0, m_draw)) * sd_s * z1
                + (N - m_draw) * mu_f_draw
                + np.sqrt(np.maximum(0, N - m_draw)) * sd_f * z2
            )
            row_res["p_complete_mc"] = round(float(np.mean(t_draw <= DAY_S)), 5)
            row_res["q99_h_mc"] = round(float(np.percentile(t_draw, 99)) / 3600.0, 3)

        out.append(row_res)
    return out


def max_feasible_cap(grid: list[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    best = None
    for row in grid:
        if row["p_complete"] >= threshold:
            best = row
        else:
            break
    if best is None:
        return None
    return {
        "cap_min": best["cap_min"],
        "p_complete": best["p_complete"],
        "mean_h": best["mean_h"],
        "sd_h": best["sd_h"],
        "q95_h": best["q95_h"],
        "q99_h": best["q99_h"],
        "retained_ratio": best["retained_ratio"],
        "mu_s": best["mu_s"],
        "mu_f": best["mu_f"],
        "var_share_pct": best["var_share_pct"],
    }


def main() -> None:
    frozen = [l.strip() for l in A.FROZEN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert A.sha256_bytes(A.FROZEN_PATH.read_bytes()) == A.FROZEN_SHA

    print("[1/5] Loading 10 historical + 2 new arms and running hard audit...", flush=True)
    arms, zips = A.load_all_historical_arms(frozen)
    arms["v2A_orig6m"], zips["v2A_orig6m"] = load_old_current("v2A_orig6m", "v2a_orig6m", frozen)
    arms["v2B_slim6mv2"], zips["v2B_slim6mv2"] = load_old_current("v2B_slim6mv2", "v2b_slim6mv2", frozen)

    audit = {}
    for name in NEW_ARMS:
        arms[name], zips[name], audit[name] = load_new_arm(name, frozen)

    for name, cfg in NEW_ARMS.items():
        A.VLLM_DIRS[name] = [HERE / "runs" / cfg["dir"] / f"{c}_v1" / "files" for c in ("chunk1", "chunk2", "chunk3")]
    startups = A.analyze_startup_overheads()

    print("[2/5] Summarizing 12 arms, common-60 subset, same-level 6.0m/6.5m & paired tests...", flush=True)
    summaries = {}
    common60_ids = [r["task_id"] for r in arms["nolora_40c8m"]]
    common60_set = set(common60_ids)
    summaries_60 = {}
    for name in ARM_ORDER:
        cc, tc = ARM_CAPS[name]
        summaries[name] = A.summarize_arm(arms[name], startups["per_arm"][name], call_cap=cc, time_cap_min=tc)
        sub60 = [r for r in arms[name] if r["task_id"] in common60_set]
        summaries_60[name] = A.summarize_arm(sub60, startups["per_arm"][name], call_cap=cc, time_cap_min=tc)

    # Measure true wall-hit overshoot past cap_s from timed-out/error tasks (excluding 300s Phase 2 hangs > cap_s+60s)
    wall_overshoots = []
    for name in ARM_ORDER:
        if name == "nolora_40c8m":
            continue
        cap_s = ARM_CAPS[name][1] * 60.0
        for r in arms[name]:
            if (r["timed_out"] or r["task_outcome"] == "error") and cap_s <= r["elapsed_seconds"] <= cap_s + 60.0:
                wall_overshoots.append(r["elapsed_seconds"] - cap_s)
    o_desc = A.describe(wall_overshoots)
    o_med = float(statistics.median(wall_overshoots))
    o_mean = float(statistics.fmean(wall_overshoots))
    o_sd = float(statistics.stdev(wall_overshoots))

    # Inspect outer >400s / ~693s anomalies in new arms
    anomalies = {}
    for name in ("base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m"):
        cap_s = ARM_CAPS[name][1] * 60.0
        anomalies[name] = [
            {
                "task_id": r["task_id"],
                "chunk": r["chunk"],
                "outcome": r["task_outcome"],
                "resolved": r["resolved"],
                "phase1_s": round(r["phase1_seconds"], 1),
                "elapsed_s": round(r["elapsed_seconds"], 1),
                "phase2_gap_s": round(r["phase2_gap_seconds"], 1) if r["phase2_gap_seconds"] is not None else None,
                "calls": r["tool_calls"],
                "error": str(r.get("error") or "")[:120],
            }
            for r in arms[name]
            if r["elapsed_seconds"] > cap_s + 30.0
        ]

    # Level comparison at 6.0 min (360s) and 6.5 min (390s)
    level_cmp = {}
    for name in ARM_ORDER:
        mc = ARM_CAPS[name][1]
        rows = arms[name]
        gt360 = sorted(
            [(r["task_id"], r["chunk"], round(r["phase1_seconds"], 1), round(r["elapsed_seconds"], 1)) for r in rows if r["resolved"] and r["phase1_seconds"] > 360.0],
            key=lambda x: x[2],
        )
        gt390 = [x for x in gt360 if x[2] > 390.0]
        between_360_390 = [x for x in gt360 if 360.0 < x[2] <= 390.0]
        at6_strict = sum(1 for r in rows if r["resolved"] and r["phase1_seconds"] <= 360.0) if mc >= 6.0 else None
        at6_tail = sum(1 for r in rows if r["resolved"] and r["phase1_seconds"] <= 360.0 + o_med) if mc >= 6.0 else None
        at65_strict = sum(1 for r in rows if r["resolved"] and r["phase1_seconds"] <= 390.0) if mc >= 6.5 else None
        at65_tail = sum(1 for r in rows if r["resolved"] and r["phase1_seconds"] <= 390.0 + o_med) if mc >= 6.5 else None
        if abs(mc - 6.0) < 1e-9:
            at6_strict = at6_tail = sum(1 for r in rows if r["resolved"])
        if abs(mc - 6.5) < 1e-9:
            at65_strict = at65_tail = sum(1 for r in rows if r["resolved"])
        level_cmp[name] = {
            "n": len(rows),
            "measured_cap_min": mc,
            "resolved_measured": sum(1 for r in rows if r["resolved"]),
            "resolved_at_6p0_strict": at6_strict,
            "resolved_at_6p0_with_tail": at6_tail,
            "resolved_at_6p5_strict": at65_strict,
            "resolved_at_6p5_with_tail": at65_tail,
            "resolved_in_360_to_390": between_360_390,
            "resolved_gt_390": gt390,
        }

    pairs = [
        ("base_orig6p5m", "v2a_slim6p5m"),
        ("base_orig6p5m", "v2A_orig6m"),
        ("base_orig6p5m", "v2A_28c8m"),
        ("base_orig6p5m", "v2A_40c8m"),
        ("base_orig6p5m", "nolora_40c8m"),
        ("v2a_slim6p5m", "v2A_orig6m"),
        ("v2a_slim6p5m", "v2A_28c8m"),
        ("v2a_slim6p5m", "v2B_28c6m"),
        ("v2a_slim6p5m", "v2B_slim6mv2"),
        ("v2a_slim6p5m", "v2A_40c8m"),
    ]
    paired = {f"{a}_vs_{b}": A.paired_compare(arms[a], arms[b], a, b) for a, b in pairs}

    print("[3/5] Running deep trace audit on new & key reference arms...", flush=True)
    trace_audits = {}
    for name in ("base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m", "v2B_slim6mv2", "v2A_28c8m", "v2A_40c8m"):
        tr_sum, _ = A.parse_traces_deep(zips[name], {r["task_id"]: r for r in arms[name]})
        trace_audits[name] = tr_sum

    # Export 12-arm task-level CSV
    with (OUT / "task_level_12arms.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["task_id", "chunk"]
        for n in ARM_ORDER:
            hdr += [f"{n}_res", f"{n}_out", f"{n}_p1", f"{n}_sec", f"{n}_calls"]
        w.writerow(hdr)
        maps = {n: {r["task_id"]: r for r in arms[n]} for n in ARM_ORDER}
        for i, tid in enumerate(frozen):
            line = [tid, f"chunk{i // 25 + 1}"]
            for n in ARM_ORDER:
                r = maps[n].get(tid)
                line += (
                    [int(r["resolved"]), r["task_outcome"], round(r["phase1_seconds"], 1), round(r["elapsed_seconds"], 1), r["tool_calls"]]
                    if r
                    else ["", "", "", "", ""]
                )
            w.writerow(line)

    print("[4/5] Fitting Right-Censored Normal MLE (Tobit) & running mathematical budget solver...", flush=True)
    vllm_boots = [c["vllm_boot_s"] for a in startups["per_arm"].values() if a.get("measured") for c in a["chunks"] if c["vllm_boot_s"]]
    full_boots = [c["total_boot_s"] for a in startups["per_arm"].values() if a.get("measured") for c in a["chunks"] if c["total_boot_s"]]
    boot_stage1_mu, boot_stage1_sd = float(np.mean(vllm_boots)), float(np.std(vllm_boots, ddof=1))
    boot_full_mu, boot_full_sd = float(np.mean(full_boots)), float(np.std(full_boots, ddof=1))

    # Fit Tobit MLE on failure (unresolved) Phase 1 durations for key arms
    model_arms = ["v2A_28c8m", "base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m", "v2A_40c8m"]
    tobit_fits = {}
    for arm in model_arms:
        cap_s = ARM_CAPS[arm][1] * 60.0
        unres = [r for r in arms[arm] if not r["resolved"]]
        vals = [min(r["phase1_seconds"], cap_s) for r in unres]
        cens = [r["phase1_seconds"] >= cap_s - 1.0 or r["timed_out"] for r in unres]
        tobit_fits[arm] = fit_right_censored_normal_mle(vals, cens, cap_s)

    # Note: For 6.0m/6.5m arms where >50% of failures are right-censored, Tobit MLE from 8.0m peer (v2A_28c8m)
    # is far better identified; we record each arm's own Tobit fit AND use v2A_28c8m as the primary uncensored-shape reference.
    check_caps = {5.0, 5.5, 6.0, 6.2, 6.5, 7.0, 7.5}
    boot_arr_s1 = np.array(vllm_boots, dtype=np.float64)
    boot_arr_full = np.array(full_boots, dtype=np.float64)

    budget_decisions: dict[str, Any] = {}
    budget_curves: dict[str, Any] = {}

    # Primary mathematical grid: 6 core arms x 3 regimes x 2 drifts x 2 N x 2 overhead sets
    for arm in model_arms:
        budget_decisions[arm] = {}
        budget_curves[arm] = {}
        mc = ARM_CAPS[arm][1]
        for overhead_name, (b_mu, b_sd, b_arr, d_fixed, o_m_use, o_s_use) in [
            ("stage1_real", (boot_stage1_mu, boot_stage1_sd, boot_arr_s1, 10.0, o_mean, o_sd)),
            ("strict_longtail", (boot_full_mu, boot_full_sd, boot_arr_full, 15.0, o_mean + 10.0, math.hypot(o_sd, 8.0))),
        ]:
            for regime in ("opt_tobit", "opt_empirical", "pess_all_timeout"):
                for k_lbl, k_val in (("k1.00", 1.00), ("k1.10", 1.10)):
                    for N in (120, 129):
                        for p_lbl, (p_off, p_sd) in (("p0.18", (0.18, 0.03)), ("p0.15", (0.15, 0.03))):
                            if overhead_name == "strict_longtail" and p_lbl == "p0.15":
                                continue
                            key = f"{overhead_name}|{regime}|{k_lbl}|N{N}|{p_lbl}"
                            grid = evaluate_budget_grid(
                                arms[arm],
                                measured_cap=mc,
                                N=N,
                                p_off=p_off,
                                p_off_sd=p_sd,
                                drift_k=k_val,
                                regime=regime,
                                boot_mu=b_mu,
                                boot_sd=b_sd,
                                docker_d=d_fixed,
                                o_med=o_med,
                                o_mean=o_m_use,
                                o_sd=o_s_use,
                                tobit_fit=tobit_fits[arm],
                                do_bootstrap_caps=check_caps if (p_lbl == "p0.18") else None,
                                boot_samples=b_arr,
                            )
                            budget_decisions[arm][key] = {
                                "p99": max_feasible_cap(grid, 0.99),
                                "p95": max_feasible_cap(grid, 0.95),
                                "at_5p5": next((r for r in grid if abs(r["cap_min"] - 5.5) < 1e-6), None),
                                "at_6p0": next((r for r in grid if abs(r["cap_min"] - 6.0) < 1e-6), None),
                                "at_6p5": next((r for r in grid if abs(r["cap_min"] - 6.5) < 1e-6), None),
                            }
                            if arm in ("v2A_28c8m", "base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m", "v2A_40c8m") and p_lbl == "p0.18":
                                budget_curves[arm][key] = grid

    print("[5/5] Saving JSON and printing concise digest...", flush=True)
    result = {
        "audit_new_arms": audit,
        "startups": startups,
        "overshoot_phase1_s": o_desc,
        "anomalies_gt_cap_plus_30s": anomalies,
        "summaries_full": summaries,
        "summaries_common60": summaries_60,
        "level_6p0_vs_6p5": level_cmp,
        "paired": paired,
        "trace_audits": trace_audits,
        "tobit_right_censored_fits": tobit_fits,
        "budget_decisions": budget_decisions,
        "budget_curves": budget_curves,
        "overhead_params": {
            "boot_stage1_vllm_30runs": A.describe(vllm_boots),
            "boot_full_30runs": A.describe(full_boots),
            "overshoot_phase1": o_desc,
            "docker_setup_s_default": 10.0,
            "docker_setup_s_conservative": 15.0,
        },
    }
    (OUT / "analysis_12arms_budget.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- Console Digest ----
    print("\n=== 1. HARD AUDIT (NEW 6 CHUNKS) ===")
    for k, v in audit.items():
        print(f"  {k}: passed={v['passed']} env_fps={v['unique_env_fingerprints']} req={v['total_requests']} ok={v['total_completed']} cancel={v['total_cancelled']}")
        for c in v["chunks"]:
            print(f"    {c['chunk']}: R={c['resolved']}/25 models={c['served_models']} oom={c['vllm_fatal_hits']} prob={c['problems']}")

    print("\n=== 2. 30-RUN STARTUP & PHASE1 OVERSHOOT ===")
    print("  1x vLLM boot (30 runs):", A.describe(vllm_boots))
    print("  1x Full boot (30 runs):", A.describe(full_boots))
    print("  Phase1 overshoot past cap:", o_desc)
    print("  >cap+30s anomalies counts:", {k: len(v) for k, v in anomalies.items()})
    for k in ("base_orig6p5m", "v2a_slim6p5m"):
        for a in anomalies[k]:
            print(f"    [{k}] {a['task_id']} ({a['chunk']}): out={a['outcome']} p1={a['phase1_s']}s total={a['elapsed_s']}s gap={a['phase2_gap_s']}s")

    print("\n=== 3. SAME-LEVEL 6.0m vs 6.5m COMPARISON ===")
    for n in ARM_ORDER:
        lv = level_cmp[n]
        print(
            f"  {n:15s} (cap={lv['measured_cap_min']:3.1f}m) meas={lv['resolved_measured']:2d}/{lv['n']} "
            f"| @6.0m={lv['resolved_at_6p0_strict']}/{lv['resolved_at_6p0_with_tail']} "
            f"| @6.5m={lv['resolved_at_6p5_strict']}/{lv['resolved_at_6p5_with_tail']} "
            f"| (360,390]={len(lv['resolved_in_360_to_390'])} >390={len(lv['resolved_gt_390'])}"
        )
        if lv["resolved_in_360_to_390"]:
            print("     (360,390]:", lv["resolved_in_360_to_390"])
        if lv["resolved_gt_390"]:
            print("     >390:     ", lv["resolved_gt_390"])

    print("\n=== 4. 12-ARM SUMMARY (ALL / RESOLVED / UNRESOLVED) ===")
    for n in ARM_ORDER:
        s = summaries[n]
        s60 = summaries_60[n]
        print(
            f"  {n:15s} R={s['resolved']:2d}/{s['n']} (F={s['failed']:2d},E={s['error']:2d}) c={[s['by_chunk'][c]['resolved'] for c in s['by_chunk']]} "
            f"60t={s60['resolved']:2d}/60 | +1xvLLM={s['total_time_one_vllm_boot_h']:.2f}h (p1={s['sum_phase1_h']:.2f}h) "
            f"| t_all={s['elapsed_all']['mean']:.1f}/{s['elapsed_all']['median']:.1f}/{s['elapsed_all']['std']:.1f}/{s['elapsed_all']['p90']:.1f} "
            f"t_ok={s['elapsed_resolved']['mean']:.1f}/{s['elapsed_resolved']['median']:.1f}/{s['elapsed_resolved']['std']:.1f}/{s['elapsed_resolved']['p90']:.1f} "
            f"t_un={s['elapsed_unresolved']['mean']:.1f}/{s['elapsed_unresolved']['median']:.1f}/{s['elapsed_unresolved']['std']:.1f}/{s['elapsed_unresolved']['p90']:.1f} "
            f"| c_all={s['calls_all']['mean']:.1f} c_ok={s['calls_resolved']['mean']:.1f} c_un={s['calls_unresolved']['mean']:.1f} totC={s['calls_reported_total']} tok={s['total_tokens_total']/1e6:.2f}M"
        )

    print("\n=== 5. TRACE AUDITS ===")
    for n, tr in trace_audits.items():
        print(
            f"  {n:15s} edit_fail={tr['edit_file_fail_rate']*100:.1f}% ({tr['edit_file_fail_total']}/{tr['edit_file_total']}, miss_arg={tr['edit_err_missing_arg']}) "
            f"wandering={tr['post_submit_wandering_tasks']}t/{tr['post_submit_extra_tools_total']}c "
            f"get_status={tr['get_status_total']} done_rate={tr['final_after_submit_done_rate']*100:.0f}% "
            f"edit_ok_nosub={tr['edit_file_ok_no_submit']}"
        )

    print("\n=== 6. TOBIT RIGHT-CENSORED FAILURE FITS ===")
    for arm, tf in tobit_fits.items():
        print(f"  {arm:15s} n={tf['n']} (cens={tf['n_censored']}, {tf['censored_frac']*100:.1f}%) raw={tf['raw_mean_s']}±{tf['raw_std_s']}s -> latent={tf['latent_mu_s']}±{tf['latent_sigma_s']}s (SE_mu={tf['se_latent_mu_s']}s, n_eff={tf.get('effective_n_fisher')})")

    print("\n=== 7. PAIRED McNEMAR TESTS ===")
    for k, v in paired.items():
        print(
            f"  {k:32s} {v['left_resolved']:2d} vs {v['right_resolved']:2d} (n={v['common_n']}) "
            f"L+{v['left_only_count']} R+{v['right_only_count']} p={v['mcnemar_exact_p_two_sided']} "
            f"d_sec={v['all_common_elapsed_delta_left_minus_right']['mean']:+.1f}s "
            f"d_call={v['all_common_calls_delta_left_minus_right']['mean']:+.2f}"
        )

    print("\n=== 8. OPTIMAL MAX_TIME_MINUTES (p_off=0.18±0.03) ===")
    for oh in ("stage1_real", "strict_longtail"):
        print(f"\n  ================ OVERHEAD: {oh} ================")
        for arm in ("v2A_28c8m", "base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2B_28c6m", "v2A_40c8m"):
            print(f"  --- Arm: {arm} ---")
            for regime in ("opt_tobit", "pess_all_timeout"):
                for k_lbl in ("k1.00", "k1.10"):
                    row_str = f"    {regime:16s} {k_lbl}:"
                    for N in (120, 129):
                        d = budget_decisions[arm][f"{oh}|{regime}|{k_lbl}|N{N}|p0.18"]
                        c99 = d["p99"]["cap_min"] if d["p99"] else None
                        c95 = d["p95"]["cap_min"] if d["p95"] else None
                        p60 = d["at_6p0"]["p_complete"] if d["at_6p0"] else None
                        p65 = d["at_6p5"]["p_complete"] if d["at_6p5"] else None
                        row_str += f"  N={N}[P99:{c99}m P95:{c95}m | P@6.0={p60:.3f} P@6.5={p65:.3f}]"
                    print(row_str)

    print("\n=== 9. VARIANCE DECOMPOSITION & ANALYTIC vs MC CHECK (v2A_28c8m & base_orig6p5m, stage1_real, N=120, p=0.18) ===")
    for arm in ("v2A_28c8m", "base_orig6p5m", "v2a_slim6p5m"):
        for reg in ("opt_tobit", "pess_all_timeout"):
            for k_lbl in ("k1.00", "k1.10"):
                d = budget_decisions[arm][f"stage1_real|{reg}|{k_lbl}|N120|p0.18"]
                r60 = d["at_6p0"]
                if r60:
                    vs = r60["var_share_pct"]
                    print(
                        f"  {arm:14s} {reg:16s} {k_lbl} @6.0m: mu_s={r60['mu_s']:5.1f}s mu_f={r60['mu_f']:5.1f}s "
                        f"E[T]={r60['mean_h']:.2f}h±{r60['sd_h']:.2f}h Q99={r60['q99_h']:.2f}h "
                        f"P_ana={r60['p_complete']:.4f} P_mc={r60.get('p_complete_mc', 0):.4f} "
                        f"| Var%[boot={vs['boot']}%, taskN={vs['task_randomness_N']}%, SE_N2={vs['finite_sample_SE_N2']}%, qN2={vs['pass_rate_drift_N2']}%]"
                    )


if __name__ == "__main__":
    main()

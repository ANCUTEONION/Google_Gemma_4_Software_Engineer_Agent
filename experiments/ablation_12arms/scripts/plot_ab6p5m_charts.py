"""Generate 3 publication-quality charts for the 12-arm comparison and pure-mathematical 12h cap derivation."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / "analysis"
CHARTS = ANALYSIS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
ARTIFACT_CHARTS = Path(__file__).resolve().parents[3] / "assets"
ARTIFACT_CHARTS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def load_data() -> dict:
    return json.loads((ANALYSIS / "analysis_12arms_budget.json").read_text(encoding="utf-8"))


def save_both(fig: plt.Figure, filename: str) -> Path:
    out1 = CHARTS / filename
    out2 = ARTIFACT_CHARTS / filename
    fig.savefig(out1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out1, out2)
    return out1


def chart1_twelve_arms(d: dict) -> None:
    arms75 = [
        "v2A_40c8m", "v2A_28c8m", "old_native28", "base_orig6p5m",
        "v2A_orig6m", "v2B_28c8m", "v2B_28c6m", "oldB_40c8m",
        "v2a_slim6p5m", "v2B_slim6mv2", "oldA_40c8m",
    ]
    labels = [
        "v2A 40c/8m", "v2A 28c/8m", "old_native28", "Base orig 6.5m*",
        "v2A orig 6m", "v2B 28c/8m", "v2B 28c/6m", "oldB 40c/8m",
        "v2A slim 6.5m*", "v2B slim-v2 6m", "oldA 40c/8m",
    ]
    sums = d["summaries_full"]
    lv = d["level_6p0_vs_6p5"]

    meas_r = [sums[a]["resolved"] for a in arms75]
    at6_r = [lv[a]["resolved_at_6p0_strict"] for a in arms75]
    tot_h = [sums[a]["total_time_one_vllm_boot_h"] for a in arms75]
    ok_s = [sums[a]["elapsed_resolved"]["mean"] for a in arms75]
    un_s = [sums[a]["elapsed_unresolved"]["mean"] for a in arms75]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(arms75))[::-1]
    h = 0.36

    b1 = ax1.barh(y + h / 2, meas_r, height=h, color="#3b82f6", alpha=0.88, label="实测解决题数 (原预算上限)")
    b2 = ax1.barh(y - h / 2, at6_r, height=h, color="#10b981", alpha=0.92, label="同 6.0 min (≤360s) 水平线解决题数")
    for idx, a in enumerate(arms75):
        if a in ("base_orig6p5m", "v2a_slim6p5m"):
            b1[idx].set_edgecolor("#dc2626")
            b1[idx].set_linewidth(1.8)
            b2[idx].set_edgecolor("#dc2626")
            b2[idx].set_linewidth(1.8)
        ax1.text(meas_r[idx] + 0.35, y[idx] + h / 2, f"{meas_r[idx]}", va="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
        ax1.text(at6_r[idx] + 0.35, y[idx] - h / 2, f"{at6_r[idx]}", va="center", fontsize=8.5, color="#047857", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlim(0, 42)
    ax1.set_ylim(-0.7, len(arms75) - 0.3)
    ax1.set_xlabel("75 题冻结集解决数量（题）", fontsize=10.5)
    ax1.set_title("(a) 11 组 75 题方案：原预算成绩 vs 同 6.0 min 水平线成绩\n（红框为本轮 eval_runner 6.5m 新实验；nolora_40c8m 60题为 28/60，@6m 21/60）", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=9, framealpha=0.95)

    # Panel (b): Resolved mean vs Unresolved mean + 1x-vLLM total hours annotation
    ax2.barh(y + h / 2, ok_s, height=h, color="#0ea5e9", alpha=0.9, label="成功任务单题均值 (s)")
    ax2.barh(y - h / 2, un_s, height=h, color="#f97316", alpha=0.85, label="未解决任务单题均值 (s)")
    for idx in range(len(arms75)):
        ax2.text(ok_s[idx] + 4, y[idx] + h / 2, f"{ok_s[idx]:.0f}s", va="center", fontsize=8.2, color="#0369a1")
        ax2.text(un_s[idx] + 4, y[idx] - h / 2, f"{un_s[idx]:.0f}s  (总{tot_h[idx]:.2f}h)", va="center", fontsize=8.2, color="#c2410c")

    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.set_xlim(0, 580)
    ax2.set_ylim(-0.7, len(arms75) - 0.3)
    ax2.set_xlabel("单题耗时特征值均值（秒），右侧括号为 75 题 +1×vLLM 去重总耗时", fontsize=10.5)
    ax2.set_title("(b) 成功任务 vs 未解决任务单题耗时分解与去重总耗时", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=9, framealpha=0.95)

    fig.suptitle("12 组全方案统一口径总览（75 题冻结集，1× 去重启动）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "01_twelve_arms_overview_and_6m_level.png")


def chart2_new_forensics(d: dict) -> None:
    focus = ["base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2A_28c8m", "v2B_28c6m", "v2B_slim6mv2"]
    flabels = ["Base orig\n6.5m [新]", "v2A slim\n6.5m [新]", "v2A orig\n6.0m", "v2A orig\n8.0m", "v2B slim\n6.0m", "v2B slim-v2\n6.0m"]
    sums = d["summaries_full"]
    trs = d["trace_audits"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))

    # (a) Chunk breakdown
    x = np.arange(len(focus))
    w = 0.25
    c1 = [sums[a]["by_chunk"]["chunk1"]["resolved"] for a in focus]
    c2 = [sums[a]["by_chunk"]["chunk2"]["resolved"] for a in focus]
    c3 = [sums[a]["by_chunk"]["chunk3"]["resolved"] for a in focus]
    axes[0].bar(x - w, c1, width=w, color="#3b82f6", label="chunk1 (1-25)")
    axes[0].bar(x, c2, width=w, color="#10b981", label="chunk2 (26-50)")
    axes[0].bar(x + w, c3, width=w, color="#f59e0b", label="chunk3 (51-75, rich硬片)")
    for i in range(len(focus)):
        axes[0].text(x[i] - w, c1[i] + 0.3, str(c1[i]), ha="center", fontsize=8.2)
        axes[0].text(x[i], c2[i] + 0.3, str(c2[i]), ha="center", fontsize=8.2)
        axes[0].text(x[i] + w, c3[i] + 0.3, str(c3[i]), ha="center", fontsize=8.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(flabels, fontsize=8.8)
    axes[0].set_ylim(0, 17.5)
    axes[0].set_ylabel("解决题数（每片满分 25）", fontsize=10)
    axes[0].set_title("(a) 分片表现对比：chunk3 连续第 3 轮最弱", fontsize=10.8, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.3, ncol=1)

    # (b) Trace health: edit_file fail rate & missing_arg share
    edit_fail = [trs[a]["edit_file_fail_rate"] * 100.0 for a in focus]
    miss_pct = [100.0 * trs[a]["edit_err_missing_arg"] / max(1, trs[a]["edit_file_total"]) for a in focus]
    other_pct = [ef - mp for ef, mp in zip(edit_fail, miss_pct)]
    axes[1].bar(x, miss_pct, width=0.52, color="#ef4444", alpha=0.88, label="缺参错误 (missing_arg)")
    axes[1].bar(x, other_pct, width=0.52, bottom=miss_pct, color="#fb923c", alpha=0.88, label="其他 edit_file 失败")
    for i, ef in enumerate(edit_fail):
        axes[1].text(x[i], ef + 1.3, f"{ef:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color="#991b1b" if ef > 45 else "#374151")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(flabels, fontsize=8.8)
    axes[1].set_ylim(0, 65)
    axes[1].set_ylabel("edit_file 失误率 (%)", fontsize=10)
    axes[1].set_title("(b) 轨迹健康度：slim 初版提示词复现 >48% 缺参病灶", fontsize=10.8, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.5)

    # (c) Per-task tool calls (Resolved vs Unresolved mean) + Total Tokens
    c_ok = [sums[a]["calls_resolved"]["mean"] for a in focus]
    c_un = [sums[a]["calls_unresolved"]["mean"] for a in focus]
    toks = [sums[a]["total_tokens_total"] / 1e6 for a in focus]
    axes[2].bar(x - 0.18, c_ok, width=0.34, color="#0ea5e9", label="成功任务均调用 (次)")
    axes[2].bar(x + 0.18, c_un, width=0.34, color="#6366f1", alpha=0.85, label="未解决任务均调用 (次)")
    for i in range(len(focus)):
        axes[2].text(x[i] - 0.18, c_ok[i] + 0.4, f"{c_ok[i]:.1f}", ha="center", fontsize=8.0, color="#0369a1")
        axes[2].text(x[i] + 0.18, c_un[i] + 0.4, f"{c_un[i]:.1f}", ha="center", fontsize=8.0, color="#4338ca")
        axes[2].text(x[i], 2.0, f"{toks[i]:.1f}M", ha="center", fontsize=7.8, color="white", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(flabels, fontsize=8.8)
    axes[2].set_ylim(0, 30.5)
    axes[2].set_ylabel("单题计费工具调用均值（次）", fontsize=10)
    axes[2].set_title("(c) 单题工具调用特征值与总 Token (柱底白字)", fontsize=10.8, fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("本轮 6.5m 双实验（Base vs v2A-slim）与主力参照组的机制诊断对比", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "02_base_vs_v2a_6p5m_forensics.png")


def chart3_math_budget(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.0), gridspec_kw={"width_ratios": [1.0, 1.25, 1.15]})

    # (a) Tobit right-censoring correction on failure mean & std
    t_arms = ["v2A_28c8m", "base_orig6p5m", "v2a_slim6p5m", "v2A_orig6m", "v2A_40c8m"]
    t_lbls = ["v2A 28c/8m\n(30%截尾)", "Base 6.5m\n(44%截尾)", "v2A slim 6.5m\n(45%截尾)", "v2A orig 6m\n(62%截尾)", "v2A 40c/8m\n(45%截尾)"]
    tf = d["tobit_right_censored_fits"]
    raw_m = [tf[a]["raw_mean_s"] for a in t_arms]
    lat_m = [tf[a]["latent_mu_s"] for a in t_arms]
    raw_s = [tf[a]["raw_std_s"] for a in t_arms]
    lat_s = [tf[a]["latent_sigma_s"] for a in t_arms]
    x = np.arange(len(t_arms))
    w = 0.35
    axes[0].bar(x - w / 2, raw_m, width=w, yerr=raw_s, capsize=3, color="#94a3b8", alpha=0.85, label="素朴截尾样本均值 ± SD")
    axes[0].bar(x + w / 2, lat_m, width=w, yerr=lat_s, capsize=3, color="#2563eb", alpha=0.88, label="Tobit MLE 还原潜在均值 ± SD")
    for i in range(len(t_arms)):
        axes[0].text(x[i] + w / 2, lat_m[i] + lat_s[i] + 12, f"{lat_m[i]:.0f}s", ha="center", fontsize=8.3, color="#1d4ed8", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(t_lbls, fontsize=8.3)
    axes[0].set_ylim(0, 690)
    axes[0].set_ylabel("未解决任务 Phase 1 耗时（秒）", fontsize=10)
    axes[0].set_title("(a) 右截尾 Tobit MLE 还原失败任务潜在分布\n（不修正会系统性低估 44–99 秒！）", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.3)

    # (b) P(T <= 12h) curves for v2A_28c8m & base_orig6p5m across Optimistic (Tobit+drift) vs Pessimistic (All-Timeout)
    curves = d["budget_curves"]
    plot_specs = [
        ("base_orig6p5m", "stage1_real|opt_tobit|k1.10|N120|p0.18", "方案I 乐观Tobit+10%漂移 · Base N=120", "#10b981", "-", 2.3),
        ("v2A_28c8m", "stage1_real|opt_tobit|k1.10|N120|p0.18", "方案I 乐观Tobit+10%漂移 · v2A N=120", "#2563eb", "-", 2.3),
        ("v2A_28c8m", "stage1_real|opt_tobit|k1.10|N129|p0.18", "方案I 乐观Tobit+10%漂移 · v2A N=129", "#0284c7", "--", 2.0),
        ("base_orig6p5m", "stage1_real|pess_all_timeout|k1.00|N120|p0.18", "方案II 悲观失败全超时 · Base N=120", "#f97316", "-", 2.3),
        ("v2A_28c8m", "stage1_real|pess_all_timeout|k1.10|N120|p0.18", "方案II 悲观全超时+10%漂移 · v2A N=120", "#dc2626", "-", 2.1),
        ("v2A_28c8m", "stage1_real|pess_all_timeout|k1.00|N129|p0.18", "方案II 悲观失败全超时 · v2A N=129", "#7f1d1d", ":", 2.0),
    ]
    for arm, key, lbl, col, ls, lw in plot_specs:
        g = curves[arm][key]
        xs = [r["cap_min"] for r in g]
        ys = [r["p_complete"] * 100.0 for r in g]
        axes[1].plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=lw)

    axes[1].axhline(99.0, color="#111827", linestyle="--", linewidth=1.1, alpha=0.8)
    axes[1].axhline(95.0, color="#6b7280", linestyle=":", linewidth=1.1, alpha=0.8)
    axes[1].text(6.88, 100.5, "P = 99%", fontsize=8.2, color="#111827", fontweight="bold")
    axes[1].text(6.88, 91.5, "P = 95%", fontsize=8.2, color="#4b5563")
    axes[1].axvspan(5.80, 6.00, color="#dcfce7", alpha=0.55, label="双方案推荐安全平衡带 (5.8–6.0m)")
    axes[1].axvline(6.50, color="#ef4444", linestyle="-.", linewidth=1.1, alpha=0.6)
    axes[1].text(
        6.56, 36, "6.5m 悲观\n完赛率 <15%", fontsize=8.2, color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#fca5a5", alpha=0.92),
    )
    axes[1].set_xlim(4.75, 7.25)
    axes[1].set_ylim(-2, 105)
    axes[1].set_xlabel("官方单题时间预算上限 cap (max_time_minutes)", fontsize=10)
    axes[1].set_ylabel("12 小时内完赛置信度 P(T ≤ 12h) (%)", fontsize=10)
    axes[1].set_title("(b) 方案 I（乐观 Tobit）vs 方案 II（悲观全超时）完赛概率曲线\n（Stage 1 实测三项开销 + 有限样本 O(N²) 均值误差）", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    # (c) Variance decomposition at cap=6.0m (Stage 1 real, N=120)
    v_cases = [
        ("v2A 乐观\nk=1.00", d["budget_decisions"]["v2A_28c8m"]["stage1_real|opt_tobit|k1.00|N120|p0.18"]["at_6p0"]),
        ("v2A 乐观\nk=1.10", d["budget_decisions"]["v2A_28c8m"]["stage1_real|opt_tobit|k1.10|N120|p0.18"]["at_6p0"]),
        ("Base 乐观\nk=1.10", d["budget_decisions"]["base_orig6p5m"]["stage1_real|opt_tobit|k1.10|N120|p0.18"]["at_6p0"]),
        ("v2A 悲观\nk=1.00", d["budget_decisions"]["v2A_28c8m"]["stage1_real|pess_all_timeout|k1.00|N120|p0.18"]["at_6p0"]),
        ("Base 悲观\nk=1.00", d["budget_decisions"]["base_orig6p5m"]["stage1_real|pess_all_timeout|k1.00|N120|p0.18"]["at_6p0"]),
    ]
    vx = np.arange(len(v_cases))
    s_task = [c[1]["var_share_pct"]["task_randomness_N"] for c in v_cases]
    s_se = [c[1]["var_share_pct"]["finite_sample_SE_N2"] for c in v_cases]
    s_q = [c[1]["var_share_pct"]["pass_rate_drift_N2"] for c in v_cases]
    s_b = [c[1]["var_share_pct"]["boot"] for c in v_cases]

    axes[2].bar(vx, s_task, width=0.55, color="#38bdf8", label="单题随机性 ∝ N")
    axes[2].bar(vx, s_se, width=0.55, bottom=s_task, color="#f43f5e", label="有限样本均值误差 ∝ N²")
    b_top = [a + b for a, b in zip(s_task, s_se)]
    axes[2].bar(vx, s_q, width=0.55, bottom=b_top, color="#a855f7", label="官方通过率漂移 ∝ N²")
    b_top2 = [a + b for a, b in zip(b_top, s_q)]
    axes[2].bar(vx, s_b, width=0.55, bottom=b_top2, color="#64748b", label="启动波动 σ_B²")
    for i in range(len(v_cases)):
        axes[2].text(vx[i], s_task[i] / 2, f"{s_task[i]:.0f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        if s_se[i] >= 8:
            axes[2].text(vx[i], s_task[i] + s_se[i] / 2, f"{s_se[i]:.0f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        if s_q[i] >= 7:
            axes[2].text(vx[i], b_top[i] + s_q[i] / 2, f"{s_q[i]:.0f}%", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    axes[2].set_xticks(vx)
    axes[2].set_xticklabels([c[0] for c in v_cases], fontsize=8.5)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("总方差占比 (%)", fontsize=10)
    axes[2].set_title("(c) cap=6.0m 总时长方差分解 (N=120)\n（乐观下有限样本 O(N²) 误差占近半！）", fontsize=10.5, fontweight="bold")
    axes[2].legend(loc="upper center", ncol=2, fontsize=7.8, framealpha=0.92)

    fig.suptitle("纯数学视角官方 12 小时最佳时间预算（max_time_minutes）双方案推导", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "03_math_optimal_cap_two_regimes.png")


def main() -> None:
    d = load_data()
    chart1_twelve_arms(d)
    chart2_new_forensics(d)
    chart3_math_budget(d)
    print("Generated 3 charts successfully in both workspace and artifact dirs.")


if __name__ == "__main__":
    main()

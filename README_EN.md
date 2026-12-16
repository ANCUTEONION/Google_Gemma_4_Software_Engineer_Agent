# Google Gemma 4 Software Engineer Agent — Kaggle Competition Solution & Ablation Study

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg" alt="简体中文 README"></a>
  <img src="https://img.shields.io/badge/Kaggle_Rank-850%20%2F%207142%20(Top%2011.9%25)-20BEFF.svg" alt="Rank 850/7142">
  <img src="https://img.shields.io/badge/Primary_LB-Public%200.18%20%7C%20Private%200.17-brightgreen.svg" alt="Public 0.18 Private 0.17">
  <img src="https://img.shields.io/badge/Peak_Private_LB-0.18-orange.svg" alt="Peak Private LB 0.18">
  <img src="https://img.shields.io/badge/Model-Gemma%204%2031B%20QAT-purple.svg" alt="Gemma 4 31B QAT">
</p>

> **[简体中文版 (README.md)](README.md)** | **English**

This repository presents our end-to-end engineering solution, **12-arm controlled ablation benchmark (75 frozen tasks)**, **pure-native action SFT LoRA training pipeline**, **vLLM LoRA throughput-tax dissection**, and **mathematical 12-hour time-budget modeling** for the Kaggle **[Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)**.

Our team finished **850 / 7142 (Top 11.9%)**, with our primary budget-aligned pure-base single-agent submission scoring **Public `0.18` / Private `0.17`** (near-zero generalization gap), while two pure-base single-agent variants reached **`0.18` on the Private LB** across 42 deduplicated team submissions.

---

## 1. Key Findings & Takeaways

Under the strict competition constraints (**Gemma 4 31B W4A16 QAT + 4× NVIDIA L4 GPUs + hard 12-hour wall-clock limit across up to 116 SWE tasks**), our controlled ablations and post-competition Private LB audit converged on four decisive engineering findings:

1. **A lean, budget-aligned single agent beats multi-agent and skill-heavy stacks**: Dropping sub-agent handoffs, heavy code-graph retrieval, and multi-stage skills in favor of a tight `search -> minimal edit -> compile/verify -> submit_patch` loop boosted both accuracy and 12-hour completion reliability.
2. **Quantifying the vLLM `-10%` LoRA Throughput Tax**: Request-level telemetry on 4×L4 GPUs shows that enabling `--enable-lora` reduces output throughput from **`29.8 tok/s`** (pure base) to **`26.8–27.2 tok/s` (-9% to -10%)** and adds `+52 s` to cold startup. Although our `v2A (α=8)` SFT LoRA achieved the highest relaxed-budget local ceiling (**`37/75 = 49.3%`** at 40c/8m) and higher patch precision (`64.7%` vs `58.6%`), the throughput tax negated those gains under tight wall-clock limits—**pure base submissions scored `0.17–0.18` Private LB, whereas all LoRA submissions landed at `0.12–0.15`**.
3. **Causal diagnosis of prompt-induced tool-argument degradation**: Our initial stripped prompt (`slim_6tools_done`) caused `edit_file` failure rates to spike to **`48.4%–53.6%`** across both `v2A (α=8)` and `v2B (α=16)` due to missing required arguments. Restoring the original `0.18` prompt or adding back `# TIME-AWARE FINISHING` (`slim-v2`) immediately cut the failure rate down to **`22.7%–25.4%`**.
4. **Mathematical derivation of the optimal `max_time_minutes` under a 12-hour hard cap**: Using **Right-Censored Tobit EM-MLE** to correct censored failure durations (`+44–66 s` naive bias), empirical 30-run startup and overshoot overhead, and $O(N^2)$ finite-sample mean estimation variance (`46%–54%` of total variance), we derived exact maximum feasible caps for $N = 116$ tasks: **`6.80 min` (base) / `6.55 min` (LoRA) under Optimistic Tobit + 10% drift, and `6.05–6.10 min` under Pessimistic all-timeout assumptions**.

---

## 2. Architecture Evolution & Official LB Audit (42 Submissions)

```mermaid
flowchart LR
    A["Phase 1: Multi-Agent + Code Graph + Skills<br/>(100c / 5.6m) | Pub 0.10 / Priv 0.10"] --> B["Phase 2: Budget-Aligned Base Single Agent<br/>(28c / 8m, call-12 edit) | Pub 0.15 / Priv 0.18"]
    B --> C["Phase 3: Time-Budget Single Agent 0.18<br/>(28c / 8m, TIME-AWARE) | Pub 0.18 / Priv 0.17"]
    C --> D["Phase 4: Pure-Native Action SFT LoRA<br/>Local 40c/8m peak: 37/75 (49.3%)<br/>Official 12h limit: Priv 0.12-0.15"]
    C --> E["Phase 5: 12-Arm Ablation & Tobit Budget Model<br/>Base + 6.0-6.8m Pareto Frontier<br/>Final Rank: 850 / 7142 (Top 11.9%)"]
```

Across **42 unique team submissions** (26 scored / 12 runtime timeouts / 4 execution errors), key milestones confirm our local modeling (full anonymized JSON in [`experiments/ablation_12arms/official_lb_summary.json`](experiments/ablation_12arms/official_lb_summary.json)):

| Date | Representative Configuration | Budget | Public LB | Private LB | Takeaway |
| --- | --- | :---: | :---: | :---: | --- |
| 2026-10-19 | Single Agent + 3 Skills | `100 calls / 5.6 min` | 0.10 | 0.10 | Context overhead & budget mismatch |
| 2026-10-20 | **Budget-Aligned Single Agent (Base)** | `28 calls / 8 min` | 0.15 | **0.18** | Strong Private LB generalization |
| 2026-11-15 | **Time-Budget Single Agent 0.18 (Base, Primary)** | `28 calls / 8 min` | **0.18** | **0.17** | **Most consistent primary submission (Rank 850 / 7142)** |
| 2026-11-17 | Single Agent + `main_lora` (r=16, L30-59) | `28 calls / 8 min` | 0.17 | 0.13 | Larger Private LB drop under LoRA |
| 2026-11-20 | **Time-Budget Single Agent Variant (Base)** | `28 calls / 8 min` | 0.15 | **0.18** | Confirms pure-base Private LB peak |
| 2026-11-22 | Time-Budget Single Agent (Base) | `28 calls / 6 min` | 0.17 | 0.13 | Ultra-safe 12h completion baseline |
| 2026-11-22 | Single Agent + `main_lora` (r=16) | `24 calls / 8 min` | 0.13 | 0.15 | Tighter call cap improved LoRA stability |
| 2026-11-30 | Single Agent 0.18 + `v2A` LoRA (`α=8`) | `28 calls / 6.0 min` | 0.15 | 0.12 | Constrained by `-10%` LoRA throughput tax |
| 2026-12-01 | Single Agent 0.18 + `v2A` LoRA (`α=8`) | `28 calls / 6.8 min` | 0.15 | 0.13 | Completed cleanly at model-guided 6.8m cap |

---

## 3. Controlled 12-Arm Ablation Benchmark (75 Frozen Tasks)

All 12 arms were evaluated on the exact same frozen 75-task benchmark (split into 3×25 chunks), with **1× deduplicated vLLM startup overhead** and per-task latency/tool statistics rigorously separated into **All / Resolved / Unresolved**.

![12-Arm Overview and Equal 6.0m Horizon](assets/charts/01_twelve_arms_overview_and_6m_level.png)

| Arm | Weights / Budget / Prompt | Resolved (R/F/E) | **Equal `6.0m` (≤360s)** | Total Time (+1×vLLM) | Resolved Time Mean / Med (s) | Unresolved Mean (s) | Total Calls (Resolved Mean) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2A_40c8m` | `v2A α=8` / 40c / 8m / fastexit | **37/75 (49.3%)** | 29/75 (38.7%) | 7.08 h | 258.4 / 250.6 | 408.3 | 1,972 (24.6) |
| `v2A_28c8m` | `v2A α=8` / 28c / 8m / orig 0.18 | 35/75 (46.7%) | 32/75 (42.7%) | 6.39 h | 212.3 / 207.8 | 379.7 | 1,629 (20.3) |
| **`base_orig6p5m`** | **Pure Base / 28c / 6.5m / orig 0.18** | **34/75 (45.3%)** | **34/75 (45.3%) 🏆** | **5.83 h 🏆** | **199.5 / 195.4 🏆** | 338.5 | 1,711 (20.7) |
| `old_native28` | Legacy LoRA / 28c / 8m / orig 0.18 | 34/75 (45.3%) | 30/75 (40.0%) | 6.50 h* | 229.4 / 222.2 | 371.0 | 1,629 (19.6) |
| `v2A_orig6m` | `v2A α=8` / 28c / 6m / orig 0.18 | 33/75 (44.0%) | 33/75 (44.0%) | 6.20 h | 231.4 / 228.4 | 340.0 | 1,559 (20.6) |
| `v2B_28c8m` | `v2B α=16` / 28c / 8m / slim | 33/75 (44.0%) | 29/75 (38.7%) | 6.51 h | 242.6 / 225.1 | 357.6 | 1,761 (21.6) |
| `v2B_28c6m` | `v2B α=16` / 28c / 6m / slim | 33/75 (44.0%) | 33/75 (44.0%) | 5.95 h | 228.0 / 219.9 | 321.1 | 1,554 (20.1) |
| `v2a_slim6p5m` | `v2A α=8` / 28c / 6.5m / slim | 33/75 (44.0%) | 30/75 (40.0%) | 6.04 h | 222.8 / 223.6 | 332.9 | 1,613 (20.0) |
| `v2B_slim6mv2` | `v2B α=16` / 28c / 6m / slim-v2 | 32/75 (42.7%) | 32/75 (42.7%) | 5.94 h | 211.3 / 197.8 | 331.0 | 1,559 (19.2) |
| `oldB_40c8m` | Legacy B / 40c / 8m | 33/75 (44.0%) | 23/75 (30.7%) | 7.68 h | 300.9 / 300.4 | 412.3 | 2,466 (31.1) |
| `oldA_40c8m` | Legacy A / 40c / 8m | 31/75 (41.3%) | 22/75 (29.3%) | 7.95 h | 294.2 / 303.4 | 434.2 | 2,269 (31.1) |
| `nolora_40c8m` | Pure Base / 40c / 8m (60-task subset) | 28/60 (46.7%) | 21/60 (35.0%) | 5.78 h* | 254.4 / 210.4 | 415.5 | 1,651 (24.9) |

### Mechanism Forensics & 12-Hour Mathematical Budget Modeling

![Base vs v2A Mechanism Forensics](assets/charts/02_base_vs_v2a_6p5m_forensics.png)

![Mathematical Optimal Cap Derivation under Two Regimes](assets/charts/03_math_optimal_cap_two_regimes.png)

For $N = 116$ official tasks ($p_{\text{off}} = 0.18 \pm 0.03$), analytic variance decomposition + 8,000-trial parametric bootstrap gives:

| Modeling Regime | Target Confidence | `base_orig` Max Feasible Cap | `v2A_28c` Max Feasible Cap |
| --- | :---: | :---: | :---: |
| **Regime I (Optimistic Tobit, no drift $k=1.0$)** | $P \ge 99\%$ / $95\%$ | `7.45 min` / **`8.00 min`** (`96.8%`) | `6.90 min` / `7.30 min` (`8.0m` drops to `81.7%`) |
| **Regime I (Optimistic Tobit + 10% difficulty drift)** | $P \ge 99\%$ / $95\%$ | **`6.80 min`** / `7.20 min` | **`6.55 min`** / `6.80 min` |
| **Regime II (Pessimistic: all failed tasks hit wall)** | $P \ge 99\%$ / $95\%$ | **`6.05–6.10 min`** / `6.15–6.20 min` | **`6.05 min`** / `6.15 min` |

---

## 4. Repository Structure

```text
.
├── README.md                          # Chinese primary showcase documentation
├── README_EN.md                       # English showcase documentation (this file)
├── submissions/                       # 5 self-contained, ready-to-package Agent configs (YAML + Prompt)
│   ├── base_28c8m_018/                #   Primary winning config (Public 0.18 / Private 0.17)
│   ├── base_28c6p5m/                  #   Fastest pure-base arm (34/75 <= 6.0m, 5.83h total)
│   ├── base_28c6m/                    #   Dual-regime >=99.7% completion safety config
│   ├── lora_v2b_slim6mv2/             #   6-tool + TIME-AWARE FINISHING fixed prompt
│   └── lora_v2a_40c8m_ceiling/        #   Relaxed-budget ceiling config (37/75 with v2A alpha=8)
├── assets/charts/                     # 3 verified high-resolution analysis figures
├── experiments/ablation_12arms/       # Full 12-arm JSON/CSV datasets, modeling scripts & Chinese report
├── training/e05_v2_lora/              # Pure-native action SFT LoRA codebase, configs, prompts & unit tests
├── scripts/                           # Notebook builders, Kaggle queue tooling & candidate extractors
├── docs/reports/                      # Historical technical postmortems (Chinese)
├── notebook/                          # Baseline, prompt/skills iteration, and evaluation notebooks
└── gemma-4-developer-agent/           # Official Harness guide, early single/multi-agent pipelines & metadata
```

---

## 5. Quick Start & Reproducibility

- **Package our primary submission (`submissions/base_28c8m_018/`)**:
  ```bash
  cd submissions/base_28c8m_018
  zip -r ../../submission.zip agent.yaml eval_config.yaml configs/ prompts/
  ```
- **Run unit tests for the pure-native LoRA training codebase**:
  ```bash
  PYTHONPATH=training/e05_v2_lora/src python -m unittest discover -s training/e05_v2_lora/tests -v
  ```
- **Inspect the full 12-arm data & Tobit budget report**: see [`experiments/ablation_12arms/report_12arms_math_budget_zh.md`](experiments/ablation_12arms/report_12arms_math_budget_zh.md) and [`experiments/ablation_12arms/n116_and_lora_dissection.json`](experiments/ablation_12arms/n116_and_lora_dissection.json).

> **Note**: Large binary artifacts (`.safetensors` adapter checkpoints, 20 GB competition repository snapshots, and raw private run logs) are excluded from Git tracking to keep the public repository lightweight and clean.

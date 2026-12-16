# Google Gemma 4 Software Engineer Agent — Kaggle 竞赛方案与消融研究

<p align="center">
  <a href="README_EN.md"><img src="https://img.shields.io/badge/Language-English%20README-blue.svg" alt="English README"></a>
  <img src="https://img.shields.io/badge/Kaggle_Rank-850%20%2F%207142%20(Top%2011.9%25)-20BEFF.svg" alt="Rank 850/7142">
  <img src="https://img.shields.io/badge/Primary_LB-Public%200.18%20%7C%20Private%200.17-brightgreen.svg" alt="Public 0.18 Private 0.17">
  <img src="https://img.shields.io/badge/Peak_Private_LB-0.18-orange.svg" alt="Peak Private LB 0.18">
  <img src="https://img.shields.io/badge/Model-Gemma%204%2031B%20QAT-purple.svg" alt="Gemma 4 31B QAT">
</p>

> **简体中文** | **[English Version (README_EN.md)](README_EN.md)**

本仓库完整记录了我们在 Kaggle **[Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)** 竞赛中的端到端工程实践、**12 组受控 75 题本地消融实验**、**纯原生动作 SFT LoRA 训练流水线**、**vLLM 吞吐税实测**以及**面向 12 小时严格限时评测的纯数学预算建模**。

最终我们团队以 **850 / 7142（Top 11.9%）** 收官：主力纯 Base 时间预算感知单智能体取得 **Public `0.18` / Private `0.17`**（公私榜几乎零过拟合），全队 42 次提交中另有两版纯 Base 变体在 **Private LB 最高达 `0.18`**。

---

## 一、核心工程结论（一句话看懂为什么这么做）

在 **Gemma 4 31B（W4A16 QAT）+ 4×L4 GPU + 12 小时硬性总时长上限（最多 116 道软件工程修复任务）** 的强约束下，我们通过受控实验与最终 Private LB 结算共同验证了四条反直觉的硬核结论：

1. **极简单智能体胜过多智能体与复杂 Skills**：去掉子智能体交接、代码图重检索与多阶段 Skills 后，将上下文和预算全部集中在“搜索 → 最小编辑 → 编译验证 → `submit_patch`”单环路中，有效产出显著更高且不易超时。
2. **揭示 vLLM LoRA 的 `-10%` 吞吐税**：在 4×L4 上实测，开启 `--enable-lora` 会使输出吞吐从纯 Base 的 **`29.8 tok/s`** 降至 **`26.8–27.2 tok/s`（-9% ~ -10%）**，1× 服务启动增加 `+52 s`。因此尽管 `v2A (α=8)` LoRA 在宽松预算（40c/8m）下将本地 75 题天花板推至 **`37/75 (49.3%)`** 且补丁精确率更高（`64.7%` vs `58.6%`），但在 12h 紧时间墙下速度税抵消了精度优势——**最终 Private LB 上纯 Base 方案稳定拿到 `0.17–0.18`，而全部 LoRA 提交落在 `0.12–0.15`**。
3. **因果锁定精简 Prompt 的工具参数退化病灶**：初版 `slim_6tools_done` 提示词无论搭配 `v2A α=8` 还是 `v2B α=16`，均导致 `edit_file` 失误率飙升至 **`48.4%–53.6%`**（大量缺少必填参数）；改回原版 `0.18` 提示词或补回 `# TIME-AWARE FINISHING` 规则（`slim-v2`）后，失误率立降至 **`22.7%–25.4%`**。
4. **纯数学推导官方 12h 最佳时间预算平衡点**：通过 **右截尾 Tobit EM-MLE** 校正 8 min 失败分布截尾偏差（低估 `+44~66 s`）、纳入 30 份实测 vLLM 启动开销与墙外溢出、并量化有限样本均值估计的 $O(N^2)$ 方差（占总方差 `46%–54%`），精确给出 $N = 116$ 题双方案最大可行 `max_time_minutes`：**乐观 Tobit + 10% 漂移下纯 Base 为 `6.80 min` / LoRA 为 `6.55 min`，悲观全超时下统一收敛至 `6.05–6.10 min`**。

---

## 二、方案演进与官方提交复盘（Public vs Private LB）

```mermaid
flowchart LR
    A["阶段 1: 多智能体 + 代码图 + Skills<br/>(100c / 5.6m) | Pub 0.10 / Priv 0.10"] --> B["阶段 2: 预算对齐纯 Base 单 Agent<br/>(28c / 8m, call-12 编辑) | Pub 0.15 / Priv 0.18"]
    B --> C["阶段 3: 时间预算感知 0.18 单 Agent<br/>(28c / 8m, TIME-AWARE) | Pub 0.18 / Priv 0.17"]
    C --> D["阶段 4: 纯原生动作 SFT LoRA (v2A/v2B)<br/>75 题 40c/8m 达 37/75 (49.3%)<br/>官方 12h 限时下 Priv 0.12-0.15"]
    C --> E["阶段 5: 12 组受控消融 + Tobit 数学预算<br/>验证纯 Base + 6.0-6.8m 帕累托最优<br/>最终排名 850 / 7142 (Top 11.9%)"]
```

全队累计 **42 条去重官方提交**（26 条出分 / 12 条 12h 超时 / 4 条运行异常），关键里程碑的公私榜对照如下（完整匿名汇总见 [`experiments/ablation_12arms/official_lb_summary.json`](experiments/ablation_12arms/official_lb_summary.json)）：

| 日期 | 代表方案 | 预算配置 | Public LB | Private LB | 复盘结论 |
| --- | --- | --- | :---: | :---: | --- |
| 2026-10-19 | Single Agent + 3 Skills | `100 calls / 5.6 min` | 0.10 | 0.10 | Skills 占用上下文且预算失配 |
| 2026-10-20 | **Budget-Aligned Single Agent (Base)** | `28 calls / 8 min` | 0.15 | **0.18** | 首次验证极简预算对齐在私榜强泛化 |
| 2026-11-15 | **Time-Budget Single Agent 0.18 (Base, 主力)** | `28 calls / 8 min` | **0.18** | **0.17** | **公私榜最稳主力，带队 850 / 7142** |
| 2026-11-17 | Single Agent + `main_lora` (r=16, L30-59) | `28 calls / 8 min` | 0.17 | 0.13 | LoRA 在私榜出现明显回落 |
| 2026-11-20 | **Time-Budget Single Agent Variant (Base)** | `28 calls / 8 min` | 0.15 | **0.18** | 再次验证纯 Base 28c/8m 私榜上限 |
| 2026-11-22 | Time-Budget Single Agent (Base) | `28 calls / 6 min` | 0.17 | 0.13 | 稳妥完赛基准 |
| 2026-11-22 | Single Agent + `main_lora` (r=16) | `24 calls / 8 min` | 0.13 | 0.15 | 收紧调用次数后私榜稳步恢复 |
| 2026-11-27 | Single Agent (Base) | `40 calls / 6 min` | 0.12 | 0.15 | 6m 墙保住完赛，40c/8m 多次超时 |
| 2026-11-30 | Single Agent 0.18 + `v2A` LoRA (`α=8`) | `28 calls / 6.0 min` | 0.15 | 0.12 | 紧墙下受 LoRA `-10%` 速度税制约 |
| 2026-12-01 | Single Agent 0.18 + `v2A` LoRA (`α=8`) | `28 calls / 6.8 min` | 0.15 | 0.13 | 按数学模型放宽至 6.8m 成功完赛 |

> **关键印证**：12 条官方 12h 超时记录几乎全部发生在 `40 calls` 或加载 `LoRA` 的配置上，而纯 Base `28 calls` 体系展现出最强的完赛鲁棒性与 Private LB 泛化能力。

---

## 三、12 组受控消融实验（冻结 75 题本地评测集）

为了消除 Kaggle 评测噪声，我们在冻结的 **75 道多仓库任务清单**（分 3 个 25 题分片，覆盖 `fastapi` / `requests` / `rich` 等仓库）上完成了 **12 组统一口径受控消融**（所有总耗时执行 **1× vLLM 启动去重**，单题耗时与工具次数严格按 **All / Resolved / Unresolved** 拆分统计）。

![12组全方案总览与同6m水平线对比](assets/charts/01_twelve_arms_overview_and_6m_level.png)

### 3.1 12 组核心成绩、同 `6.0 min` 水平线对齐与成本对比

| 方案 | 权重 / 预算 / 提示词 | 实测解决率 (R/F/E) | **同 `6.0m` (≤360s) 成绩** | +1×vLLM 去重总耗时 | 成功题耗时均值 / 中位 (s) | 未解决题耗时均值 (s) | 总计费调用 (成功均值) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2A_40c8m` | `v2A α=8` / 40c / 8m / fastexit | **37/75 (49.3%)** | 29/75 (38.7%) | 7.08 h | 258.4 / 250.6 | 408.3 | 1,972 (24.6) |
| `v2A_28c8m` | `v2A α=8` / 28c / 8m / orig 0.18 | 35/75 (46.7%) | 32/75 (42.7%) | 6.39 h | 212.3 / 207.8 | 379.7 | 1,629 (20.3) |
| `old_native28` | 旧 LoRA / 28c / 8m / orig 0.18 | 34/75 (45.3%) | 30/75 (40.0%) | 6.50 h* | 229.4 / 222.2 | 371.0 | 1,629 (19.6) |
| **`base_orig6p5m`** | **纯 Base / 28c / 6.5m / orig 0.18** | **34/75 (45.3%)** | **34/75 (45.3%) 🏆** | **5.83 h 🏆** | **199.5 / 195.4 🏆** | 338.5 | 1,711 (20.7) |
| `v2A_orig6m` | `v2A α=8` / 28c / 6m / orig 0.18 | 33/75 (44.0%) | 33/75 (44.0%) | 6.20 h | 231.4 / 228.4 | 340.0 | 1,559 (20.6) |
| `v2B_28c8m` | `v2B α=16` / 28c / 8m / slim | 33/75 (44.0%) | 29/75 (38.7%) | 6.51 h | 242.6 / 225.1 | 357.6 | 1,761 (21.6) |
| `v2B_28c6m` | `v2B α=16` / 28c / 6m / slim | 33/75 (44.0%) | 33/75 (44.0%) | 5.95 h | 228.0 / 219.9 | 321.1 | 1,554 (20.1) |
| `v2a_slim6p5m` | `v2A α=8` / 28c / 6.5m / slim | 33/75 (44.0%) | 30/75 (40.0%) | 6.04 h | 222.8 / 223.6 | 332.9 | 1,613 (20.0) |
| `oldB_40c8m` | 旧 B / 40c / 8m | 33/75 (44.0%) | 23/75 (30.7%) | 7.68 h | 300.9 / 300.4 | 412.3 | 2,466 (31.1) |
| `v2B_slim6mv2` | `v2B α=16` / 28c / 6m / slim-v2 | 32/75 (42.7%) | 32/75 (42.7%) | 5.94 h | 211.3 / 197.8 | 331.0 | 1,559 (19.2) |
| `oldA_40c8m` | 旧 A / 40c / 8m | 31/75 (41.3%) | 22/75 (29.3%) | 7.95 h | 294.2 / 303.4 | 434.2 | 2,269 (31.1) |
| `nolora_40c8m` | 纯 Base / 40c / 8m（60 题子集） | 28/60 (46.7%) | 21/60 (35.0%) | 5.78 h* | 254.4 / 210.4 | 415.5 | 1,651 (24.9) |

> 完整分维度统计（含 All/Resolved/Unresolved/Failed/Error 的 `mean / median / std / p90` 及逐题明细）请查阅 [`experiments/ablation_12arms/report_12arms_math_budget_zh.md`](experiments/ablation_12arms/report_12arms_math_budget_zh.md) 与 [`experiments/ablation_12arms/task_level_12arms.csv`](experiments/ablation_12arms/task_level_12arms.csv)。

### 3.2 机制剖析：vLLM LoRA 速度税与 Prompt 病灶定位

![本轮6.5m双实验与主力组机制诊断](assets/charts/02_base_vs_v2a_6p5m_forensics.png)

- **vLLM `--enable-lora` 吞吐税实测**：从 `adapter_requests.jsonl` 逐请求聚合统计，纯 Base 输出吞吐 **`29.8 tok/s`**、单次工具调用耗时 **`9.28 s`**；启用 LoRA 后吞吐固定跌至 **`26.8–27.2 tok/s`**、单次调用 **`10.13–10.86 s`**。在 6 min 紧墙下，`v2A_orig6m` 来不及编辑（`neverEdit`）的题目多达 **17 题**，而纯 Base `base_orig6p5m` 仅 **8 题**。
- **LoRA 的真实作用边界**：SFT LoRA 在四方面确有实效——(1) 非空补丁精确率更高（`60.7%–64.7%` vs 纯 Base `52.8%–58.6%`）；(2) 宽松预算能力上限更高（40c 达 `37/75`）；(3) 首改步数更早（`13.7` vs `15.8` 步）；(4) 与纯 Base 逐题互补（并集 `39/75`）。但在 12h 严格限时下，LoRA 吞吐税反而使其综合效率不及纯 Base。
- **Prompt 病灶因果验证**：初版 `slim_6tools_done` 删去完整参数示例与时间收尾守则后，`edit_file` 缺参错误激增（失误率 `48.4%–53.6%`）；补回 `# TIME-AWARE FINISHING` 后的 `slim-v2` 立刻把失误率拉回 **`22.7%`**。

---

## 四、纯数学建模：官方 12 小时最佳时间预算 `max_time_minutes`

![纯数学双方案最佳时间预算推导](assets/charts/03_math_optimal_cap_two_regimes.png)

针对官方 12h 硬约束（$N = 116$ 题，公私榜一次评测，超时直接 0 分），我们构建了包含四项方差分解的严格解析 + 8,000 次参数 Bootstrap 交叉验证模型（代码见 [`experiments/ablation_12arms/scripts/analyze_n116_and_lora.py`](experiments/ablation_12arms/scripts/analyze_n116_and_lora.py)）：

1. **三项实测系统开销**：基于 30 份实测 `vllm.log`（1× vLLM 启动 `398.1 ± 28.0 s`，全启动 `663.7 ± 42.0 s`）及 225 个撞墙样本实测墙外溢出 $o = 2.77 \pm 1.74\text{ s}$。
2. **右截尾 Tobit EM-MLE 修复**：8 min 下的失败任务存在 `30%–45%` 右截尾，素朴均值低估潜在耗时 `44–66 s`；经 Tobit EM-MLE 还原后，`base_orig` 潜在失败分布为 `365.1 ± 138.4 s`，`v2A_28c` 为 `396.8 ± 149.2 s`。
3. **$O(N^2)$ 有限样本均值估计误差**：在乐观 Tobit 方案下，由 33–42 道本地样本估计总体均值带来的误差在 $N = 116$ 题上同向叠加，**占总时长方差的 `48%–60%`**。
4. **$N = 116$ 题双方案最大可行 `cap`（$p_{\text{off}} = 0.18 \pm 0.03$）**：

| 方案假设 | 目标置信度 | `base_orig`（纯 Base）最大可行 `cap` | `v2A_28c`（LoRA α=8）最大可行 `cap` | 工程含义 |
| --- | :---: | :---: | :---: | --- |
| **方案 I（乐观 Tobit，无漂移 $k=1.0$）** | $P \ge 99\%$ / $95\%$ | `7.45 min` / **`8.00 min`** (`96.8%`) | `6.90 min` / `7.30 min` (`8.0m` 仅 `81.7%`) | 精确解释了纯 Base `28c/8m` 能稳稳完赛而 LoRA `28c/8m` 频繁超时 |
| **方案 I（乐观 Tobit + 10% 难度漂移）** | $P \ge 99\%$ / $95\%$ | **`6.80 min`** / `7.20 min` | **`6.55 min`** / `6.80 min` | 乐观冲高上限（本队 `v2A 6.8m` 实测完赛） |
| **方案 II（悲观假设：全部失败题均超时）** | $P \ge 99\%$ / $95\%$ | **`6.05–6.10 min`** / `6.15–6.20 min` | **`6.05 min`** / `6.15 min` | **`6.0 min`** 达成双方案 `≥ 99.7%` 完赛的最优安全平衡带 |

---

## 五、仓库结构导航

```text
.
├── README.md                          # 中文主展示文档（当前文件）
├── README_EN.md                       # 英文主展示文档
├── submissions/                       # 【推荐入口】5 套完整自包含精选 Agent 配置（YAML + Prompt）
│   ├── base_28c8m_018/                #   主力冠军方案（Public 0.18 / Private 0.17）
│   ├── base_28c6p5m/                  #   75 题同 6.0m 第 1（34/75，纯 Base 最快）
│   ├── base_28c6m/                    #   12h 双方案 99.7% 安全带配置
│   ├── lora_v2b_slim6mv2/             #   6 工具 + TIME-AWARE 修复版
│   └── lora_v2a_40c8m_ceiling/        #   本地 75 题天花板配置（37/75）
├── assets/charts/                     # 3 张高清分析图表（消融总览 / 机制诊断 / 数学预算）
├── experiments/ablation_12arms/       # 12 组受控消融数据、统计/绘图/数学建模脚本与完整中文报告
│   ├── report_12arms_math_budget_zh.md
│   ├── analysis_12arms_budget.json
│   ├── n116_and_lora_dissection.json
│   ├── official_lb_summary.json
│   ├── task_level_12arms.csv
│   └── scripts/
├── training/e05_v2_lora/              # 纯原生动作 SFT LoRA 训练工程源码、配置、Prompt 与单元测试
├── scripts/                           # Notebook 构建器、Kaggle 队列管理与数据提取脚本
├── docs/reports/                      # 历史阶段性实验复盘（五阶段 Agent、参考补丁审计等）
├── notebook/                          # 竞赛探索、基线、Skills 迭代与评测验证 Notebook
└── gemma-4-developer-agent/           # 官方 Harness 指南、早期单/多智能体脚本与任务/代码图元数据
```

---

## 六、快速复现说明

1. **查看或打包最终主力提交配置**：进入 [`submissions/base_28c8m_018/`](submissions/base_28c8m_018/)，按 [`submissions/README.md`](submissions/README.md) 打包为 `submission.zip` 并提交至 Kaggle 评测环境（需配套 Gemma 4 31B QAT 模型与官方 wheelhouse）。
2. **阅读 12 组消融与数学推导完整报告**：查看 [`experiments/ablation_12arms/report_12arms_math_budget_zh.md`](experiments/ablation_12arms/report_12arms_math_budget_zh.md)。
3. **运行 LoRA 训练工程单元测试**：
   ```bash
   PYTHONPATH=training/e05_v2_lora/src python -m unittest discover -s training/e05_v2_lora/tests -v
   ```
4. **阅读官方 Harness 与早期多智能体/单智能体流水线**：参阅 [`gemma-4-developer-agent/HARNESS_README.md`](gemma-4-developer-agent/HARNESS_README.md) 及 [`gemma-4-developer-agent/single_agent_scripts/README.md`](gemma-4-developer-agent/single_agent_scripts/README.md)。

> **说明**：为保持公开仓库轻量与隐私合规，百 MB 级 `.safetensors` 权重文件、20 GB 级官方仓库 `snapshots` 与私有实验日志均未上传至 GitHub；所有分析图表、汇总指标与核心源码均可在本仓库直接查阅与验证。

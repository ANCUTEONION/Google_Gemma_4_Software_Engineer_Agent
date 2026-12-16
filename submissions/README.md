# Curated Self-Contained Agent Submissions

本目录收录了竞赛中经过 75 题冻结本地评测集与 Kaggle 官方评测验证的 **5 套完整自包含（Self-Contained）声明式 Agent 配置**。每套配置均已包含 `agent.yaml`、`eval_config.yaml`、`configs/sampling.yaml` 和 `prompts/system.md`（统一 LF 换行符），可直接按官方 Harness 规范打包为 `submission.zip`。

> **注**：相比仓库早期 `gemma-4-developer-agent/single_agent_submission/` 中缺失 `!include` 目标 Prompt 文件的历史记录，本目录下的配置均为完整可用版本；LoRA `.safetensors` 权重文件未纳入 Git 仓库，如需启用 LoRA 可按 [`../training/e05_v2_lora/`](../training/e05_v2_lora/) 自行训练并将适配器目录置于 `adapters/main_lora/` 后修改 `agent.yaml`。

## 配置一览

| 目录 | 定位与特点 | 工具数 / 预算 | 75 题本地消融成绩 | 官方 Kaggle LB |
| --- | --- | --- | --- | --- |
| [`base_28c8m_018/`](base_28c8m_018/) | **最终主力冠军方案**：纯 Base + 时间预算感知与提交兜底契约 | 9 工具 / `28 calls` / `8 min` | 纯 Base 同构基线 | **Public `0.18` / Private `0.17`**（最终排名 `850 / 7142`） |
| [`base_28c6p5m/`](base_28c6p5m/) | **75 题最快黑马**：原 0.18 提示词收紧至 6.5 min，全部成功题均 `≤ 360 s` | 9 工具 / `28 calls` / `6.5 min` | **`34/75 (45.3%)`**（同 6.0m 水平线全场第 1，+1×vLLM 仅 `5.83 h`） | 数学模型 $N=116$ 乐观 Tobit `99.9%` 完赛 |
| [`base_28c6m/`](base_28c6m/) | **双方案 99.7% 安全带**：同时满足乐观 Tobit 与悲观全超时 12h 完赛 | 9 工具 / `28 calls` / `6 min` | 同构 6m 水平线 `34/75` 保留率 `100%` | 纯 Base `28c/6m` Public `0.17` / Private `0.13` |
| [`lora_v2b_slim6mv2/`](lora_v2b_slim6mv2/) | **精简 6 工具修复版**：在 6 工具 + `Done` 收尾基础上补回 `# TIME-AWARE FINISHING`，将 `edit_file` 失误率从 `53.6%` 压降至 `22.7%` | 6 工具 / `28 calls` / `6 min` | 配 `v2B α=16`: `32/75 (42.7%)`，成功题均耗 `211.3 s` | —（对照消融版） |
| [`lora_v2a_40c8m_ceiling/`](lora_v2a_40c8m_ceiling/) | **宽松预算能力天花板**：40 calls + 8 min + 快速退出与问题锚定契约 | 6 工具 / `40 calls` / `8 min` | 配 `v2A α=8`: **`37/75 (49.3%)`**（12 组最高） | 40c/8m 超出 12h 官方硬限时（作能力上限研究） |

## 打包为官方 `submission.zip`

在对应配置目录内执行（确保压缩包根目录直接包含 `agent.yaml`）：

```bash
cd submissions/base_28c8m_018
zip -r ../../submission.zip agent.yaml eval_config.yaml configs/ prompts/
```

Windows PowerShell：

```powershell
Compress-Archive -Path submissions/base_28c8m_018/* -DestinationPath submission.zip -Force
```

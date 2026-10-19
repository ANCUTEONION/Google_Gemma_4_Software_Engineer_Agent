# Google Gemma 4 Developer Agent Competition：仓库导览

> 本仓库整理的是 Gemma 4 Developer Agent 竞赛的学习资料、实验 Notebook、Agent 配置与运行脚本，以及若干历史实验产物。本文按当前 Git 已跟踪的内容编写，方便第一次阅读仓库的同学快速了解“资料在哪里、不同目录解决什么问题、建议从哪里开始”。
>
> **注意：** 仓库是竞赛实验记录，不是开箱即用的完整运行镜像。部分实验依赖 Kaggle/竞赛环境、GPU、模型文件和运行时依赖；下文会特别标出已跟踪配置中存在的外部文件引用。

## 一、仓库地图

| 路径 | 内容 | 建议用途 |
| --- | --- | --- |
| [`Google-Gemma4开发者代理竞赛_规则概览_中文.pdf`](<Google-Gemma4开发者代理竞赛_规则概览_中文.pdf>) | 竞赛规则的中文整理 | 先了解提交形式、评估与限制 |
| [`Google-Gemma4开发者代理竞赛_数据集介绍_中文.pdf`](<Google-Gemma4开发者代理竞赛_数据集介绍_中文.pdf>) | 竞赛数据集介绍 | 了解任务数据和字段背景 |
| [`Gemma4_智能体研究学习资源与问题汇总.pdf`](<Gemma4_智能体研究学习资源与问题汇总.pdf>)、[`Gemma4_Developer_Agent_上一轮问题与回答.pdf`](<Gemma4_Developer_Agent_上一轮问题与回答.pdf>) | 学习资源、问题与答复的整理材料 | 查阅竞赛研究过程中的背景问题 |
| [`notebook/`](notebook/) | 入门、基线、单/多智能体、Prompt/Skills、预算和本地评估等 Notebook | 阅读实验流程与版本演进；通常也是理解实验配置最直接的入口 |
| [`gemma-4-developer-agent/`](gemma-4-developer-agent/) | 评测说明、任务/代码图数据、Agent 配置、适配器和运行脚本 | 查看 Agent 如何声明、运行、验证和打包 |
| [`log/`](log/) | 已跟踪的 Kaggle 运行快照及部分归档 ZIP | 对照历史运行产物、指标和提交包；不是唯一配置来源 |
| [`对话记录_Prompt哈希与配置修改过程.md`](<对话记录_Prompt哈希与配置修改过程.md>) | Prompt 与配置修改过程、验证记录和哈希 | 追踪若干修改的来龙去脉；注意它是历史记录，不一定代表当前所有文件状态 |
| [`.gitattributes`](.gitattributes) | Git 换行符与二进制文件属性设置 | 了解为何技能文件要求 LF，以及权重/PDF/ZIP 如何标记 |

## 二、建议阅读顺序

1. **先读竞赛规则和数据集说明**：从上表的规则概览、数据集介绍开始，建立任务和提交的基本概念。
2. **再读评测机制**：[`gemma-4-developer-agent/HARNESS_README.md`](gemma-4-developer-agent/HARNESS_README.md) 是仓库里最完整的技术说明，覆盖提交目录约定、评估生命周期、Agent 工具、预算、Patch 提取及验证。
3. **看一个端到端 Notebook**：可以从 [`notebook/gemma-4-walkthrough-first-submission.ipynb`](notebook/gemma-4-walkthrough-first-submission.ipynb) 或 [`notebook/gemma-eda-baseline-for-a-start-lb-top-1.ipynb`](notebook/gemma-eda-baseline-for-a-start-lb-top-1.ipynb) 入手。
4. **理解当前仓库中的单智能体方案**：阅读 [`notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.ipynb)，再对照 `single_agent_submission/` 和 `single_agent_scripts/`。
5. **最后看历史实验**：在 `notebook/` 中比较不同配置，在 `log/` 中查看对应运行快照；不要把历史输出里的 ZIP 自动当作当前推荐提交版本。

## 三、竞赛 Agent 工程目录

### 3.1 评测说明与数据

- [`HARNESS_README.md`](gemma-4-developer-agent/HARNESS_README.md)：评测 Harness 的技术指南。重点章节包括声明式 Agent 配置、单/多阶段评估过程、内置工具、时间/调用预算、Patch 提取，以及第二阶段测试验证。
- [`tasks.jsonl`](gemma-4-developer-agent/tasks.jsonl)：按 JSON Lines 保存任务记录；每行对应一个实例，包含实例标识、仓库/版本等任务信息以及相应任务字段，可用于理解评测任务的组织方式。
- [`graphs/`](gemma-4-developer-agent/graphs/)：预先生成的代码图 JSON 数据，文件名通常带仓库和版本哈希。它们对应代码结构/关系信息，供代码图检索类流程参考；不是 Agent 的普通 Prompt 文件。

### 3.2 两种 Agent 提交配置

| 目录 | 方案 | 主要内容 |
| --- | --- | --- |
| [`single_agent_submission/`](gemma-4-developer-agent/single_agent_submission/) | 单智能体 | 根 Agent 的 YAML、采样与评估配置、`main_lora` 适配器，以及 `task-brief`、`python-edit-verify`、`patch-review` 三个声明式 Skills。 |
| [`multi_agent_submission/`](gemma-4-developer-agent/multi_agent_submission/) | 主 Agent + 分析子 Agent | 主 Agent 和 `code_analyzer` 子 Agent 的 YAML、采样与评估配置，以及 `main_lora`、`tool_lora` 适配器。 |

两种配置目录中的 `.yaml` 文件负责声明模型别名、工具、指令引用、采样参数和评估预算；`.safetensors` 是 LoRA 权重文件，旁边的 `adapter_config.json` 保存适配器元数据。配置结构和 Harness 限制以 `HARNESS_README.md` 为准。

> **克隆后复现前请先检查 Prompt 引用。** 当前已跟踪的单智能体和多智能体 YAML 使用 `!include` 引用 Prompt 文件，但这些被引用的目标文件不在当前 Git 已跟踪文件中，因此不能仅凭这两个提交配置目录就假定配置完整、可以直接打包运行。Notebook 与历史日志可帮助理解实验版本，但实际复现时必须确保所需 include 文件已纳入自己的提交内容。

### 3.3 Python 运行脚本

仓库保留两套脚本，分别服务于多智能体和单智能体实验：

| 路径 | 主要脚本职责 |
| --- | --- |
| [`multi_agent_scripts/`](gemma-4-developer-agent/multi_agent_scripts/) | 准备运行环境、检查代码图、启动 vLLM、运行评估、打包提交；`run_pipeline.py` 负责串联工作流。具体说明见 [`multi_agent_scripts/README.md`](gemma-4-developer-agent/multi_agent_scripts/README.md)。 |
| [`single_agent_scripts/`](gemma-4-developer-agent/single_agent_scripts/) | 准备环境、启动服务、运行 Phase 1/Phase 2 评估、保留轨迹与诊断信息并打包；具体说明见 [`single_agent_scripts/README.md`](gemma-4-developer-agent/single_agent_scripts/README.md)。 |

这两套脚本主要负责把配置、模型服务、评估和 ZIP 打包串起来；它们并不替代竞赛 Harness。完整推理需要相应的 Python 包、竞赛数据/运行时和受支持的硬件。第一次阅读时建议先看脚本目录自己的 README，再决定是否在目标环境执行。

## 四、Notebook 索引

`notebook/` 中有多个实验分支和历史版本。文件名相似的 Notebook 往往代表不同时间点或配置消融；对照时应以 Notebook 内的配置单元和输出为准，不要只根据文件名推断最终参数。

### 4.1 入门、基线与配置变体

| Notebook | 主要用途 |
| --- | --- |
| [`getting-started-gemma-4-developer-agent.ipynb`](notebook/getting-started-gemma-4-developer-agent.ipynb) | Developer Agent 入门基线 Notebook，适合先了解原始流程。 |
| [`getting-started-gemma-4-developer-agent_100.ipynb`](notebook/getting-started-gemma-4-developer-agent_100.ipynb) | 以较高工具调用预算为特征的基线变体。 |
| [`getting-started-gemma-4-developer-agent_100_no_lora.ipynb`](notebook/getting-started-gemma-4-developer-agent_100_no_lora.ipynb) | 文件名所示的无 LoRA 配置变体，可与带适配器版本对照。 |
| [`getting-started-gemma-4-developer-agent-100-no-lor.ipynb`](notebook/getting-started-gemma-4-developer-agent-100-no-lor.ipynb) | 另一份 100/no-LoRA 命名的入门实验 Notebook；文件名拼写为仓库中的原名。 |
| [`getting-started-gemma-4-developer-agent-single-age.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age.ipynb) | 单智能体路线的入门版本。 |
| [`getting-started-gemma-4-developer-agent-single-age-modified.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-modified.ipynb) | 上述单智能体路线的修改版本。 |
| [`getting-started-gemma-4-developer-agent_single_agent_100_no_lora.ipynb`](notebook/getting-started-gemma-4-developer-agent_single_agent_100_no_lora.ipynb) | 标题说明为单 Agent、无代码图工具、无 LoRA 的变体。 |
| [`gemma-4-walkthrough-first-submission.ipynb`](notebook/gemma-4-walkthrough-first-submission.ipynb) | 首次提交流程与竞赛社区经验整理，可作为端到端入门材料。 |
| [`gemma-eda-baseline-for-a-start-lb-top-1-before.ipynb`](notebook/gemma-eda-baseline-for-a-start-lb-top-1-before.ipynb) | EDA / 基线 Notebook 的较早版本。 |
| [`gemma-eda-baseline-for-a-start-lb-top-1.ipynb`](notebook/gemma-eda-baseline-for-a-start-lb-top-1.ipynb) | 更新后的 EDA → 定位 → Agent → 提交包基线流程。 |

### 4.2 Prompt、Skills 与策略迭代

| Notebook | 主要用途 |
| --- | --- |
| [`getting-started-gemma-4-developer-agent-single-age-prompt-improved.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved.ipynb) | 单智能体 Prompt 改进实验。 |
| [`getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.ipynb) | 在 Prompt 改进基础上加入 Skills 的实验版本；与 `single_agent_submission/` 和单智能体脚本 README 对照阅读。 |
| [`getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills_before_protocol_fix.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills_before_protocol_fix.ipynb) | 协议修正前的历史版本，用于比较修正前后。 |
| [`getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261015_230240.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261015_230240.ipynb)、[`getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261016_002103.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261016_002103.ipynb)、[`getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261016_010403.ipynb`](notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.bak_20261016_010403.ipynb) | 按时间保存的 Skills 实验备份。它们是比较用的历史快照，不应仅因时间较新就视为当前主版本。 |
| [`black-cat-swe-agent-pack-instinct.ipynb`](notebook/black-cat-swe-agent-pack-instinct.ipynb) | 以小步定位、最小修复和验证为核心的 Agent 策略/打包实验。 |
| [`gemma-gemini-the-ultimate-duo.ipynb`](notebook/gemma-gemini-the-ultimate-duo.ipynb) | 围绕 Gemma 与 Gemini 组合策略、任务筛选和配对评估的实验分析。 |

### 4.3 预算、Harness 与运行机制验证

| Notebook | 主要用途 |
| --- | --- |
| [`gemma-4-agent-budget-fit-single-agent.ipynb`](notebook/gemma-4-agent-budget-fit-single-agent.ipynb) | 根据测量结果讨论单智能体的任务时间与工具调用预算；里面的数值属于该实验版本，不等于所有提交都适用的固定规则。 |
| [`gemma-4-agent-run-the-real-evaluator-locally.ipynb`](notebook/gemma-4-agent-run-the-real-evaluator-locally.ipynb) | 使用真实评估器进行本地沙箱/循环诊断，观察工具执行和超时等问题。 |
| [`verify-adk-vllm-served-prompt.ipynb`](notebook/verify-adk-vllm-served-prompt.ipynb) | 针对 ADK 到 vLLM 的 Prompt/推理字段传递路径做证据型验证。 |

## 五、历史运行产物：`log/`

`log/` 归档了已跟踪的 Kaggle 实验快照，按目录名可分为以下几组：

- 入门基线：`log/getting-started-gemma-4-developer-agent_output/`、`log/getting-started-gemma-4-developer-agent_output_100/`、`log/getting-started-gemma-4-developer-agent_output_100_no_lora/`。
- 单智能体无 LoRA 及修改版：`log/getting-started-gemma-4-developer-single-agent_output_100_no_lora/`、`log/getting-started-gemma-4-developer-single-agent_output_100_no_lora_modified/`。
- Prompt 改进版：`log/getting-started-gemma-4-developer-single-agent_output_prompt_improved/`、`log/getting-started-gemma-4-developer-single-agent_output_prompt_improved10.13/`。
- Skills 迭代版：`log/getting-started-gemma-4-developer-single-agent_skill/`、`log/getting-started-gemma-4-developer-single-agent_skill-(2)/`、`log/getting-started-gemma-4-developer-single-agent_skill-(3)/`、`log/getting-started-gemma-4-developer-single-agent_skill-(4)/`、`log/getting-started-gemma-4-developer-single-agent_skill-10.15/`。其中 `(3)` 和 `(4)` 还各有一个同名 ZIP 归档。

每个快照可能包含 Kaggle 工作目录中的 Notebook 副本、`sample_submission`、评估结果/状态记录或 `submission.zip`；不同实验保存的文件并不完全相同。它们适合用于复盘“某次运行产出了什么”，但要确认 Agent 的设计和配置，应回到对应 Notebook 与 `*_submission/` 配置查看。

## 六、复现与阅读时的注意事项

1. **先分清源码、配置和输出。** `.py` 是运行脚本源码；`*_submission/` 是声明式 Agent 配置；Notebook 记录实验流程；`log/` 是运行快照。
2. **检查配置引用是否齐全。** YAML 中的 `!include` 路径必须在最终提交目录中存在。当前仓库跟踪的 Agent 配置引用了未跟踪的 Prompt 目标文件，见上文提醒。
3. **确认执行环境。** 模型服务、竞赛包、GPU、模型目录和数据路径都可能由 Kaggle 环境提供；本地打开 Notebook 不代表完整评估可以在普通电脑直接运行。
4. **谨慎比较历史参数。** 时间、工具调用、采样、Adapter 和 Prompt 在不同实验版本中会变化；应以要复现的那份 Notebook/配置为准。
5. **关注换行符要求。** [`.gitattributes`](.gitattributes) 将文本文件规范为 LF，并把 `.safetensors`、`.zip`、`.pdf` 等标记为二进制文件；这对技能 YAML frontmatter 和提交包内容尤其重要。
6. **`.pyc` 不是源码。** 仓库中有少量已跟踪的 `__pycache__/*.pyc` 缓存；阅读或修改时应以相应 `.py` 文件为准。

如果只想快速把握仓库主线：**规则/数据 PDF → `HARNESS_README.md` → 入门或 EDA Notebook → Skills 单智能体 Notebook → 对应配置和脚本 → `log/` 历史结果**。

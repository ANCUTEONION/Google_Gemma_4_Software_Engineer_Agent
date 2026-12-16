# 五阶段：system / SKILL 加载成本与 A/B 实验

2026-10-23。本次完成了请求日志分析、两个 notebook 版本及离线配置/打包验证；新版本的 GPU 推理结果尚未产生。

## 1. 推荐方案与适用范围

推荐 **A：极短任务契约放在 system，定位、编辑、验证、提交继续分阶段加载四个 SKILL**。保留五个工作阶段，第一阶段是零工具动作。

A 并不把全部技能规则放进 system。兄弟模式、编辑恢复脚本、图检索细节、测试选择、清理检查等仍保留在对应 SKILL 中。system 负责跨阶段边界、同任务恢复、读取路由、预算触发和真正的结束形式。

**B：任务契约也由 task-brief 单独加载**，其余四技能与 A 完全一致。这适合检验任务契约的放置位置是否影响遵循程度和成本。A 的优势是少一次加载/推理往返，短契约在压缩后仍可见；B 的优势是开头 system 更短，早期技能正文被压缩移出后不再全文占用后续请求。

这里的推荐依据是本次任务规模和已有重复初始化问题，并不代表 A 已在修复率上胜出。大段、偶尔才用的专业规则仍适合按需加载，而不是全部常驻。

## 2. “加载一次”与“只付一次上下文成本”不同

对上传运行 `log/gemma-5stage-40c7m/agent_logs/` 逐个解析 `LLM Request`：

- 找到 **408 次主智能体请求**，每次打印的完整 System Instruction 都是 **6307 字符**。
- 其中用户自己的 system.md 是 **4911 字符**；其余约 1396 字符来自 ADK 自动加入的 agent/skill 使用说明。
- 另有 16 条非主智能体请求；本次同时记录了 16 次历史压缩。
- `rich_4077` 共 25 次主智能体请求。task-brief 与 evidence-search 各只加载一次，但其完整正文各出现在 **22 次后续请求**中。
- 该题 task-brief 正文是 1514 字符；其累计可见携带量为 **1514 × 22 = 33308 字符**。evidence-search 是 **7341 × 22 = 161502 字符**。
- 压缩后，这两个早期完整工具响应不再出现在后续请求中，相关内容改由摘要承接；system 仍然存在。

这些是日志中的字符数，不能当成 Gemma token 数。完整请求还包括 task prompt、工具定义、历史思考/消息、工具结果和模板。

| 项目 | 如何首次进入上下文 | 后续请求中是否继续出现 | 压缩后的情况 |
| --- | --- | --- | --- |
| system.md | 运行器为模型请求设置 system instruction | 当前运行每次都出现 | 保留 |
| 框架 skill 使用规则 | ADK 添加到 system instruction | 当前运行每次都出现 | 保留 |
| SKILL.md 正文 | `load_skill` 的工具响应 | 只要该历史响应仍在上下文，就继续出现 | 可能被摘要替代，不保证保留全文 |
| 再次 load 同一 skill | 再产生一条工具响应 | 可能引入重复全文 | 同样受后续压缩影响 |

因此，SKILL 的主要节省来自**延迟载入、避免载入无关规则，以及后续历史压缩**，而不是加载完后自动免费或自动卸载。当前工具列表没有可用的 unload_skill；本次没有添加或假定这个工具。

Google 的 [ADK skills 文档](https://github.com/google/adk-docs/blob/main/docs/skills/index.md) 说明了 metadata / instructions / resources 的分层加载；[load_skill 实现](https://github.com/google/adk-python/blob/main/src/google/adk/tools/skill_toolset.py) 也将正文放入工具返回值。上游 main 可能比比赛 wheel 更新，本次具体保留频率以上传请求日志为准。

## 3. 成本应该拆成三个量

1. **当前上下文长度**：system、历史技能正文和其他消息共同占用窗口。全部常驻会持续减少可留给源码和工具结果的空间。
2. **累计输入 token**：每次请求实际携带的内容都计入该请求的输入统计。一次 load 并不意味着正文只在一次请求中出现。
3. **实际推理时间**：还受 KV/prefix cache、生成 token、工具延迟、模型往返和压缩摘要影响。累计输入不能直接按比例换算成耗时。

vLLM 的 [Automatic Prefix Caching 文档](https://docs.vllm.ai/en/v0.19.1/features/automatic_prefix_caching/) 说明：命中时复用公共前缀的计算，主要减少 prefill；并不缩短生成阶段，也不会把这段逻辑上下文删除。工具历史中的稳定前缀也可能被复用，并非只有 system 能被缓存。

上传 trace 报告的累计 prompt tokens 为 **3941209**，cached tokens 为 0。这个 0 不能单独证明底层 vLLM prefix cache 从未命中，仍取决于后端如何上报统计。

简化比较时，设 N 次请求、短契约 C tokens、skill 正文 K tokens、该正文在 L 次请求中保留：

```text
A 的契约携带成本约为 N × C
B 的契约携带成本约为 L × K + 加载工具消息/额外模型往返
```

实际还要加两种路由提示的差异和加载行为导致的请求数变化。若技能早早加载且长期不被压缩，B 的正文同样被反复携带；若轨迹很长且早期技能很快被压缩，B 后半程可能更省。不能给出“system 一定更贵”或“SKILL 一定更省”的结论。

本次压缩阈值仍为 **14336 tokens**，窗口上限与阈值不是同一个数。[ADK compaction 实现](https://github.com/google/adk-python/blob/main/src/google/adk/apps/compaction.py) 使用 prompt token 用量参与阈值判断。放入很长的 system 会持续增加请求长度，而历史压缩不能移除该 system；具体触发时机仍受运行版本、保留事件和生成结果影响。

## 4. 两个已生成的版本

| 项目 | 原五阶段运行 | A：短契约在 system | B：短契约在 SKILL |
| --- | ---:| ---:| ---:|
| system.md 字符数 | 4911 | 4540 | 4243 |
| 注册的 SKILL 全文件字符数合计 | 19812 | 9046 | 9924 |
| 上述静态合计 | 24723 | 13586 | 14167 |
| SKILL 数量 | 5 | 4 | 5 |
| 阶段数量 | 5 | 5 | 5 |
| ZIP 文件数 | 9 | 8 | 9 |

字符合计用于比较静态说明规模；不是当前上下文长度或累计 token。新 A 的静态合计比原版减少约 **45%**，B 减少约 **43%**；这部分主要来自共同的技能去重，不能归因于 A/B 放置差异。

新 B 的 task-brief 全文件为 878 字符，正文为 771 字符；A 的 system 比 B 多 297 字符。即使将同一短契约移入 system，也没有把四份执行技能整体搬进去。

- 推荐版本：[gemma-5stage-40c7m.ipynb][a]
- 对照版本：[gemma-5stage-40c7m-skill.ipynb][b]

两份 notebook 的代码单元除 cell 4 的 `TASK_CONTRACT_MODE = 'system' / 'skill'` 外完全一致。开关决定任务契约放置、task-brief 是否注册、清单和审计所需的开场加载序列。四个共同 SKILL 的内容完全一致，任务契约规则也来自相同文本。

A 不注册 task-brief，以免 ADK 额外加入的“相关技能必须加载”说明诱发无用加载。B 要求先单独 load task-brief，收到结果后完成“明确要求 / 目标假设 / 下一步”短交接，再请求 evidence-search；同一模型响应中同时请求两个技能会被事后审计标记。

两者均保留原执行版的依赖安装、模型配置、vLLM 启动、reasoning 补丁、恢复和官方 Phase 2；GPU 元数据设为启用，实际设备仍需在 Kaggle 确认。原执行记录 `gemma-5stage-40c7m-1.ipynb` 保留作证据。

## 5. 共同修改

**预算：** 删除开头零进度检查和“每八轮自数”。在定位完成准备第一次编辑、长命令前缺少有效预算快照、异常续跑/压缩后预算缺失或过期时查询；重合事件合并。edit→compile 与编译失败恢复链中间不插入查询。budget_warning 触发停止可选探索，长命令要留收尾时间。

**读取：** 一段已知窗口用 read_file，明确起止行且≤40；两三段已知窗口用一次 sed，每段≤40，总计≤3段；搜索≤20条。常驻规则放在 system，evidence-search 只补充命令示例、图到源码交接、缓存和缺失证据处理。

**图与 shell：** 已知路径/符号→grep 补行号→按窗口规则读取；关系未明→一次局部图→真实源码确认；类比需求→k=3 similarity→真实兄弟实现及注册点。没有关系问题时不强制图查询，也不重复查已有 metadata 已回答的位置。

**结束：** system 与 check-and-submit 都使用同一契约：submit_patch 成功后，下一条响应必须是无工具调用的纯文本 final。清理自己创建的临时产物在提交前完成；返回大小异常也不能在成功提交后重新进入工具循环。

**恢复：** continuation/compaction 沿用同一任务，只恢复下一项未完成动作；不再按新 turn 重启初始化。短 STATE 保留阶段、目标、源码补丁状态、当前编译/验证、下一动作、最近可信预算和提交状态。

**去重：** system 保留跨阶段规则和必要边界，技能只保留本阶段细节。仍保留兄弟注册点、精确编辑及 guarded heredoc 恢复、每次 Python 修改后立即编译、两次验证总额度和诚实结果记录。

这些是模型行为约束和事后审计；本次没有增加官方提交不支持的运行时拦截器。

## 6. 怎样完成有效的 A/B

1. 在两个独立 Kaggle 运行中分别执行 A、B。保持同一模型/输入数据版本、相同固定十题、40/7/100 配置和相同采样配置。分别保存输出，不用同目录中的旧 ZIP 或旧 results 冒充新结果。
2. 启动后的 HTTP 探针单元新增 `prompt_component_tokens.json`：调用现有 `/tokenize`，使用真实 Gemma tokenizer 测两个 system、任务契约和技能文件。没有新生成请求，不占任何 agent 任务预算。
3. 该文件测的是**文本组件**，不含 chat/tool 包装、完整历史和缓存效果；总请求 token 仍看 ATIF trace 与完整日志。探针若不可用会记录 unavailable，不编造数值。
4. 分别统计主智能体请求次数、累计输入/输出 tokens、峰值 prompt、压缩次数、阶段加载及重载、提交后的工具调用、有效产品补丁和 Phase 2 通过情况。
5. 用 [日志成本脚本][analyzer] 读取两个输出根目录，比较可见正文保留频率及配置一致性。脚本不会启动模型。

```text
python "scripts/analyze_skill_context_cost.py" "<A输出根目录>" "<B输出根目录>" --output "tmp/contract_ab.json"
```

输出根目录应直接包含 `agent_logs/`、`results/`、`sample_submission/`。脚本核对固定题目、预算、sampling/eval 文件和四个共同技能是否一致；GPU/cache 状态、实际输入挂载和依赖环境仍需运行元数据确认。

先看生命周期错误是否消失和累计成本是否下降，再看同题修复效果；10 题单次波动较大。若差异很小，可交换 A/B 运行顺序复测。不要仅靠“技能加载次数更少”宣布 token 或时间更优。

原 Requests 验证存在导入已安装包的证据。比较其修复率前，必须确认两个运行的 Phase 2 都测试任务 checkout；这是评测可信度条件。本次没有把环境修复混进任务契约实验。

## 7. 已完成的验证

- 两份文件通过 nbformat 格式验证，所有 Python 单元通过语法检查（保留原 notebook 的 `!zip` magic）。
- 在隔离的本地预览目录执行了配置生成单元：实际读取 YAML、剪除遗留文件、生成 prompts/skills/config，验证 A 四技能/八文件、B 五技能/九文件。
- 执行实际 ZIP 打包核心，检查文件集合、CRC、每文件字节和 SHA256 一致。
- 用真实审计函数检查 A 单技能初始化、B 串行初始化，并确认 B 同批加载会被识别。
- 确认两份代码只有实验开关不同、四个共同技能完全一致，基础设施关键单元与原执行版本相同。
- 成本脚本已成功分析上传的十题请求日志，得到前文 408 次请求和重复携带事实。

配置预览：[A 的 system.md][preview-a]、[B 的 system.md][preview-b]。

本地缺少比赛专用 ADK schema 编译环境，未将其算作已执行验证；原 notebook 中的官方 schema 检查仍保留，供 Kaggle 运行。真实 tokenizer 探针、GPU 推理和新 Phase 2 也尚未运行，因此本次没有新 A/B 分数或精确的 token 节省比例。

[a]: notebook/gemma-5stage-40c7m.ipynb
[b]: notebook/gemma-5stage-40c7m-skill.ipynb
[analyzer]: scripts/analyze_skill_context_cost.py
[preview-a]: tmp/contract_ab_preview/system/sample_submission/prompts/system.md
[preview-b]: tmp/contract_ab_preview/skill/sample_submission/prompts/system.md

# gemma-5stage-40c7m：十任务推理复盘

分析日期：2026-10-23。本报告分析已有产物，没有重新运行 GPU 推理，没有修改原 notebook、提示词或上传日志。

分析对象是执行过的 `gemma-5stage-40c7m-1.ipynb` 和 `log/gemma-5stage-40c7m/`；对照 compact-budget 的同十题原始轨迹，并参考已读取的对话“总结任务推理评测结果 (2)”。以下区分日志事实、原因判断和待验证建议，不把事后审计当作运行时控制。

## 1. 先校正“完成率”的口径

| 指标 | compact-budget 旧运行 | 五阶段新运行 |
|---|---:|---:|
| 实际配置：计费调用 / 分钟 / 单命令秒数 | 100 / 5.6 / 60 | 40 / 7 / 180 |
| 非空 diff | 10/10 | 10/10 |
| 轨迹中成功修改过产品源码的任务 | 8/10 | 7/10 |
| 至少一次 `submit_patch` 成功返回的任务 | 3/10 | 6/10 |
| Phase 2 验证通过 | 2/10 | 1/10 |
| 日志标记 `timed_out` | 7/10 | 4/10 |
| 计费工具调用总数 | 338 | 274 |
| 任务总耗时 | 3056.7 秒 | 3284.7 秒 |
| 上下文压缩次数 | 16 | 16 |
| `read_file` 调用 | 132 | 83 |
| `read_file` 实际窗口超过 40 行 | 57 | 38 |
| `read_file` 截断输出 | 17 | 6 |
| 多区域 sed：原始调用 / 符合 3×40 上限 | 0 / 0 | 1 / 0 |
| 图工具调用 | 3，全部 similarity | 2，全部 similarity |

**改善的是显式提交比例和部分阅读开销，不是已经证实的修复成功率提升。** 新版只有 `rich_4077` 通过；旧版还通过了 `rich_4079`。但 Requests 的评测导入路径存在问题，不能只凭 2→1 就断言模型能力退步。

这也不是单变量实验：工具预算、总时间、单命令超时、提示词和阶段流程都变了。旧文件名虽然带 `6min`，上传产物中的生效配置实际为 **5.6 分钟、100 次调用**，不是根据文件名猜出的数值。

“产品源码修改”不包括根目录复现脚本、测试修改；当前成功源码编辑均能在原生文件工具中找到，也检查了 shell 写入候选，没有发现另外的成功 shell 产品源码编辑。此指标仍不等于正确修复。

原始汇总：[新运行 summary][new-summary]、[旧运行 summary][old-summary]；配置：[新 eval_config][new-config]、[旧 eval_config][old-config]。

## 2. 为什么开头同时加载 task-brief 和 evidence-search？

新运行 **9/10** 的第一组模型工具调用同时包含两个 `load_skill`；另一题分开加载。旧运行同样是 9/10，这不是五阶段版才出现的现象。

现有 [system.md][system] 写的是：

```text
The first two tool calls, in order, are:
1. load_skill(skill_name="task-brief")
2. load_skill(skill_name="evidence-search")
Do not explore before both return.
```

这里规定了顺序和“两者返回后才能探索”，却没有明确要求“收到 task-brief → 形成任务契约 → 再发起 evidence-search”。模型把两个已知技能当成可以一次加载的说明书；工具列表里顺序正确，不代表两个阶段之间完成了交接。

这首先是**阶段边界没有可检查的完成条件**，不是上下文丢失的证据。也不应为了形式上的串行，额外浪费一个推理回合。

建议二选一：

- 更接近参考 v2：任务契约抽取是零工具动作，把极短契约规则常驻 system；保留五阶段组织，但不要求每阶段必须加载一次技能。
- 保留现有加载结构：说明 task-brief 仅在新任务初始化一次；必须先产出“明确要求 / 目标假设 / 下一步”短交接，再进入定位。continuation 和 compaction 都不重新初始化。

阶段应由实际进度驱动，不应由“调用过几个技能”代替。

## 3. 预算感知：每八轮自查为什么不可靠？

### 3.1 实际发生了什么

- 7 个任务刚加载技能便查询 `get_status`，得到 `tool_calls_used=0`；这些查询信息增量很低。
- 只有 `requests_7315` 在提交前再次查了状态，已用 **17** 次调用，不是每 8 次。
- `rich_4075`、`rich_4076` 全程没有查状态。
- `requests_7205` 的 **35 次状态查询全部发生在第一次成功提交之后**。
- `load_skill` 没有消耗这次运行记录中的计费调用。模型轮次、所有工具事件和 `tool_calls_used` 不是同一个计数。
- `git status` 只检查文件状态；真正的预算工具是 `get_status()`。

更重要的是，harness **已经提供了一部分自动预算反馈**：从已用 30/40 次开始，普通工具响应附带：

```text
Only 10 tool call(s) remaining (30/40 used).
Finalize your edits and call submit_patch soon.
```

`rich_4079` 收到了从剩余 10 次到剩余 0 次共 11 条提醒，却仍把最后一次调用用于阅读；随后真正修改 `rich/markdown.py` 时得到 `BudgetExceeded`。所以问题既是反馈偏晚，也是**收到反馈后没有切换行为**。不能简化为“模型完全不知道剩余调用”。这些已观察到的反馈主要是调用数，不能冒充逐轮准确时间快照。

### 3.2 可靠方案与当前可交付边界

如果可以控制运行器，可靠方案是：**每次模型请求前由运行器注入权威快照，而不是让模型自数八轮。**

```text
TASK_STATE: task_id=... phase=EDIT initialized=true source_patch=true submitted=false
BUDGET: charged_used=... charged_left=... seconds_left=...
NEXT: ...
```

调用数由真实工具账本提供，时间由任务级单调时钟计算，提交/源码状态由运行器维护。低预算时还需执行阶段约束：停止可选探索，保留编辑、编译、最小验证和结束空间。模型只在请求时决策，不存在两次请求之间持续读取时钟的能力。

**但当前 notebook 没有实现这个控制。** summary 明确记录：

```text
runtime_tool_interceptor_verified = false
submission_runtime_enforcement = official_budgets_only
loop_diagnostics = post_run_only
```

生成在 `results/state_ledgers/` 下的账本属于事后审计，不会自动反馈给当时的模型。vLLM reasoning 补丁也不是任务预算控制器。当前声明式提交包不能仅靠写一个“每轮自动检查”的提示就获得运行时能力；本地自定义 hook 的改善不能直接当成官方提交包改善。

只修改可提交提示词时，建议：

1. 删除开头的零进度查询；改成**事件触发**：定位结束准备编辑、长命令前、异常续跑后，在安全边界查询。不要插入 edit→compile 中间。
2. 用权威 `budget_warning` 触发收尾，而不是再安排一轮状态确认；剩 10 次时不再开启新的广泛搜索分支。
3. 对明确可能挂起的最小复现使用短 `timeout`。`fastapi_14258` 的一次复现耗满 **180 秒**，比减少几次状态查询重要得多。
4. 时间和调用数分开约束：还剩工具次数，不代表还有时间；免费工具也消耗推理时间和轮次。

这能改善，但不能保证逐轮准确预算感知。不要把提示词软规则宣传成硬限流。

## 4. 多区域读取并非完全没发生，而是没有合格执行

唯一一次发生在 `rich_4075`，轨迹 step 43：

```sh
sed -n '1500,1651p;1652,1754p' rich/console.py
```

两个区域分别 **152 行、103 行**，共 255 行，远超每区域 40 行；两个区域还相邻。下一步又单独读取了第二个区域。原始调用可见于 [rich_4075 trace][rich4075-trace]。

审计 `multi_region_read_calls=0` 并非没有识别分号：notebook 的 `_sed_read_spec` 明确拒绝超过 40 行的区域，所以这次不计入合格导航读取。应拆成两个指标：“尝试批量读取次数”和“合规批量读取次数”，不要只用一个零概括。

持续偏好 read_file 的原因：它是直接暴露的原生工具，参数容易生成；skill 中只是 prefer、单窗口又允许 read_file；区域限制没有运行时执行；长 skill 经压缩后也不会总以完整原文保留。

建议把选择条件缩成一条常驻规则，而不是继续扩大 evidence-search：

```text
One known source window: read_file with explicit start/end, at most 40 lines.
Two or three known windows: one run_command with bounded sed ranges;
never issue separate read_file calls for those already-known windows.
Search results: at most 20 matches. No speculative bulk reads.
```

例如已由搜索确认窗口后：

```sh
sed -n '1510,1549p;1600,1639p;1700,1739p' rich/console.py
```

这条规则只负责“读取方式”，不应命令模型尚未定位就一次塞满三个区域。检查输出截断时还要考虑字符上限，120 行也可能超过单命令 5000 字符。

图检索与 shell 的衔接应当是：

```text
明确路径/符号 → grep 定位 → 有多个已知窗口则 sed 合并读取 → 精确编辑
关系不明 → 一次局部图查询 → 回到真实源码确认 → sed/read_file
相似实现需求 → 小 k similarity → 检查真实兄弟实现 → 精确编辑
```

本次仅有 2 次 similarity：`proxy_bypass` 和 `class TextElement`，没有 neighbors/subgraph。前者主要涉及外部库符号，后者不是精确节点名；图返回相似代码不能证明调用关系。不是每题都要强制走图，更不应把邻居检索和 source grep 变成两套重复导航。

## 5. submit_patch/get_status 循环：终止契约写错了层次

`requests_7205` 的实际时间线：

| 轨迹步骤 | 事件 |
|---|---|
| 27，约 272 秒 | 首次 `submit_patch` 成功：705 字节，2 文件 |
| 28–30 | 继续 status/diff，删除自己留下的 `test_netrc` |
| 31，约 341 秒 | 再次提交成功：503 字节，1 文件 |
| 32–100 | 反复 `get_status` / `submit_patch` |
| 102，约 401 秒 | 最终真正输出纯文本 completion，结束 |

全程 **36 次 submit_patch、35 次 get_status**；第一次成功提交后还有 73 个工具调用。状态一直显示 `patch_submitted=true`，因此并非不知道已经提交。

实际 task prompt 要求最终 **text-only response** 才结束；runner 日志末尾也明确写：

```text
Agent submitted patch and returned final completion message; terminating.
```

因此需要纠正之前“submit_patch 调用成功即会硬终止 session”的假设。当前 system 的“submit_patch is terminal”是模型行为要求，不是本次运行器的工具语义。模型在 thinking 里反复说要停止，却仍发工具调用，不等于实际终止。

最小修正是把 final 的形式说清楚，并放在 system 和最终 skill 的一致位置：

```text
After submit_patch succeeds, your NEXT response must be final plain text,
with NO tool calls. Briefly report the actual verification outcome and stop.
Do not call get_status, inspect files, or resubmit after success.
```

清理自己创建的临时文件必须在提交之前做。`patch_size` 不是“再查一次状态”的理由；未验证不能称通过。若运行器允许修改，成功提交后设置幂等 submitted 状态并阻止新工具调用才能提供硬保证；当前官方声明式包不能假定有此 hook。

原始证据：[requests_7205 trace][req7205-trace]、[runner 日志][req7205-agent]，后者第 17681 行有终止记录。

## 6. finished 后重新开始：一次明确的续跑状态误判

`rich_4075` 并没有修完以后收到一个新任务。其链路是：

1. step 35 写了复现脚本，尚未修改产品源码。
2. step 37 的 `event_type=final` 中出现了未解析的工具语法：

   ```text
   call:run_command{command:<|"|>python3 test_empty_print.py<|"|>}<tool_call|>
   ```

3. 它没有成为真正的 `run_command`。step 38 是 harness 的 `continuation_nudge`，要求继续或提交。
4. step 39 又生成 `load_skill({})`，缺少 `skill_name`。
5. step 40 明说能看到 `For context` 中先前的探索，但认为现在开始新 turn，重新服从“前两次调用”的初始化要求。
6. 重载 task-brief/evidence-search，重新 grep 和长 sed，随后耗尽时间。

所以这里首先是 **工具调用格式失败 → 普通文本 final → harness 续跑 → 把新 turn 误判为新 task**。不能把日志里的 finished 等同于修复完成，也不能由此认定 reasoning 补丁未应用。

需要短而明确的恢复契约：

```text
A continuation or compacted history is the SAME task, not a new task.
Initialize once per task. Resume the next unfinished action from current state.
Do not repeat bootstrap merely because a new model turn begins.
Tool syntax printed as plain text did not execute; use the actual tool channel.
```

实际源码状态仍是最终依据；摘要说“修改了”不等于文件里真的存在。恢复时若有歧义，只做必要的窄读或 diff，不重跑全流程。

### reasoning 保留与历史压缩是两个问题

- [HTTP 探针][reasoning-check] 通过：服务器能接收 reasoning 字段，标记进入模型模板。它不是整个 agent 链路逐轮保留的证明。
- ADK 请求日志仍可见带 `thought=true` 的历史片段，所以“每轮工具后思考全部丢失”不符合观察。
- 本次仍有 **16 次压缩**。notebook 配置 `token_threshold=14336`、`event_retention_size=5` 等，早期事件会被摘要替代；传递 reasoning 不会取消这层压缩。
- `requests_7309` step 31 明确困惑：补丁已存在，却看不到原 edit 事件，并把它归给“previous agent”。这是任务连续性受压缩影响的直接例子。
- `rich_4075` 的摘要还把任务理解固化成“空集合”，而相关失败检查是无参数 `console.print(end="!")`。未经验证的假设不应在摘要里升级为确认事实。

改进重点是短状态的延续：task_id、初始化是否完成、明确契约、目标源码、已经成功的编辑/编译、验证结果、下一动作、提交状态；不要依赖冗长思考恰好不被压缩。只有能控制 compactor/运行器时，才能保证这份状态被强制保留；提示词版本仍只是尽力遵循。

## 7. 十个任务逐项判断

时间采用上传指标中的任务总耗时；首次源码编辑根据成功文件工具重新计算。`—` 表示没有成功产品源码编辑，不是没有任何 diff。

| 任务 | 计费调用 / 秒 | 首次源码编辑（秒） | 显式提交 / Phase 2 | 主要问题 |
|---|---:|---:|---|---|
| fastapi_14986 | 36 / 429.7 | 213.8 | 无 / 失败 | 将 root_path_in_servers 默认值改成 False，代替修复请求间缓存污染；引入兼容性问题。HTML 转义存在转义层数错误。|
| requests_7427 | 20 / 424.4 | 159.9 | 无 / 失败 | 验证时一开始传错 API 参数；后续重复排查 proxy_bypass，编辑调用格式错误，留下 DEBUG；Phase 2 还存在导入已安装包问题。|
| requests_7315 | 19 / 156.9 | 44.8 | 有 / 失败 | 整段移除双斜杠保护，遗漏既有 URL 边界行为；把失败测试当成预期现象，验证结论不实。|
| requests_7309 | 26 / 258.6 | 66.4 | 有 / 失败 | 有目标源码修复，但为通过可见测试修改了 protected tests；压缩后失去阶段连续性，提交后又 status。Phase 2 导入路径需纠正。|
| requests_7205 | 22 / 404.1 | 175.6 | 有，36 次 / 失败 | `_netrc and any(_netrc)` 修复已写入；确认 `PYTHONPATH=src` 后 inline 可通过；后半程是提交循环。Phase 2 导入路径需复核，不能直接判定该修复无效。|
| rich_4077 | 18 / 130.4 | 87.8 | 有 / 通过 | isatty 委托修改通过；仍有多次临时脚本/内省检查，成功不代表完全遵守低开销流程。|
| rich_4079 | 40 / 316.7 | — | 有 / 失败 | 花完调用后才编辑产品源码，被 BudgetExceeded 拒绝；提交的 3 个文件是 scratch 产物。旧版本这题通过。|
| rich_4076 | 36 / 425.7 | — | 无 / 失败 | 21 次 read_file，长期围绕 console/text；实际失败指向 ANSI 解码换行。只有复现脚本，没有产品修改。|
| rich_4075 | 33 / 425.5 | — | 无 / 失败 | 任务假设漂移、重复长读；工具格式落入 final 触发 nudge 后重新 bootstrap。只有复现脚本。|
| fastapi_14258 | 24 / 312.7 | 259.4 | 有 / 失败 | 挂起复现耗满 180 秒；补丁阻止 self include，但异常类型/消息与验证契约不一致。|

### 7.1 还有几个不能忽略的具体问题

**错误地统计“开始修复了”。** notebook 的首次 source edit 判断，只排除了 `tmp/`、`/tmp/` 和受保护路径。根目录 `repro.py` 也被当成源码：例如 fastapi_14258 指标报 52.8 秒开始源码编辑，真实产品编辑在 259.4 秒；rich_4077 报 49.3 秒，真实 87.8 秒。应分别统计产品修改、scratch、测试/配置修改，不用 filename 是否在 tmp 来替代分类。

**改测试把失败变成通过。** requests_7309 用 `allow_multiple=True` 改了 `tests/test_utils.py` 的四处预期，然后获得通过输出。这违反当前受保护路径策略；不能把改过的测试当成原验证通过。提交工具最后报告 1 个文件，说明工作区里可见测试修改和实际提交过滤后的补丁也不能混为一谈。

**编辑恢复阶梯没有执行。** requests_7427 出现连续的错误格式编辑调用；fastapi_14986 两次匹配失败后仍继续 edit_file，未切 guarded inline Python。需要区分 schema 错误、匹配错误、源码语法错误：前两种不能靠不断输出同样的字符串自愈。不要因收到任何 ImportError 就一概宣布预存在失败，先确认是否由本次修改引入。

**“编译通过”不等于转义正确。** fastapi_14986 的实际 diff 含 Python 字面量 `'\u003c'`，其运行时就是 `<`，不是包含反斜杠的 `\\u003c`；所以 replace 并未完成期望的 HTML 安全转义。这是 JSON/工具自动 unescape/Python 字符串多层编码问题。应检查实际写出的内容，并做一个最小输出断言，不只 py_compile。

**忽略既有契约。** requests_7315 的双斜杠修改破坏了已有边界行为；fastapi_14258 邻近源码已使用 assert 处理参数约束，却选择了 FastAPIError。后者公开问题并未完整明确隐藏测试所需的异常消息，不能事后要求模型知道隐藏答案；但复制邻近约束模式比自造新异常更稳妥。

**验证预算没有真正封顶。** 把 python inline、复现脚本排除在“验证”计数之外，就能表面上只跑两次 pytest，实际上进行很多轮行为检查。所有行为验证应共享计数；定位时最多一次有明确消歧作用的 public repro，不应借名探索无限运行。

## 8. 先修评测可信度，再评价策略收益

[requests_7309 Phase 2][req7309-tests] 和 [requests_7427 Phase 2][req7427-tests] 第 348 行都出现：

```text
/usr/local/lib/python3.12/dist-packages/requests/utils.py:544
```

这不是 checkout 中 `src/requests/utils.py` 的路径，证明至少这些失败堆栈进入了已安装 Requests。requests_7205 的智能体验证也曾打印出已安装包位置，改用 `PYTHONPATH=src` 后 inline 检查通过；Phase 2 却仍报告空凭据旧行为。后者是强烈线索，但这份 Phase 2 输出没有单独给出模块位置，仍需实测确认，不能将其算成已通过。

旧参考对话也指出固定十题来自“参考补丁加依赖后通过”的筛选；本次 summary 明示 **dependency environment not automatically reproduced**。所以“题目在另一套参考环境能通过”不代表本次 evaluator 环境等价。

下一次本地评测必须在**同一验证子进程**记录：解释器、cwd、关键模块 `__file__`、导入路径与实际测试命令，确认源码来自待评估 checkout。为 src layout 设置正确导入属于本地评测环境工作，不应让 agent 花任务预算修安装环境，也不能只给智能体的一条 run_command 加 PYTHONPATH 就以为 Phase 2 自动继承。

先在一致环境中复验 Requests 几题，再谈策略胜负；不要为了把数字变漂亮而改测试或忽略相关断言。

## 9. 参考 v2 值得吸收的是执行简洁，不是整段复制

1. **规格抽取不消耗工具。** 任务契约、修复目标、下一动作足够短，不需要每阶段重新输出大账本。
2. **定位后尽快进入产品编辑。** 类似“前若干次调用定位、随后必须进入编辑”的 call plan 可以做软阶段目标，但要以权威预算提醒为准，不能再次依赖模型准确自数。
3. **精确窗口、兄弟模式、两次匹配失败后 guarded inline edit** 都值得保留；现在主要缺执行，而不是规则文本。
4. **真正合并检查。** 一次短 heredoc 验证几个契约边界，避免 create script→run→read→改 script 的调用链；相关测试查找和执行合计至多两次 run_command，其他 inline 行为检查也计入。
5. **最终 diff → 一次提交 → 明确的纯文本结束**。不要复制 v2 中可能诱发再次编辑/提交的补丁为空分支到提交成功之后。
6. 不照搬“禁止全部图工具”；只对确定有关系问题的定位开放图分支。也不把“非空补丁”当成分数保证，scratch diff 更不是修复。

新 system+skills 合计约 **24723 字符**，旧运行约 **18279 字符**，增加约 **35%**。这是静态文件字符数，不是实际 token 数，也不代表每题全量加载；但它说明融合后规则负担确实增大，压缩次数并未下降。

建议保留五阶段的概念，减少技能里的重复全局规则；常驻 system 只留真实终止契约、同任务恢复、工具路由和预算触发条件。不要再通过增加一整套长提示词来解决已有长提示词未被执行的问题。

## 10. 独立的打包错误与下一步顺序

执行过的 [gemma-5stage-40c7m-1.ipynb][notebook-run] 打包代码（0-based cell 16，第 13 行）仍是：

```python
assert len(SKILL_DIRS) == 4
```

实际已有 5 个技能，该 cell 保存的输出就是 `AssertionError`。其说明还写“八文件”，而实际应是九文件白名单。当前另一份 [gemma-5stage-40c7m.ipynb][notebook-base] 已是 5 / 九文件，说明执行导出的版本仍保留旧打包单元。

**这次保存的执行记录没有成功走完最终 submission.zip 打包单元。** 不排除磁盘上另有旧 ZIP，但不能把已有同名 ZIP 当作本次成功生成的证据。这个错误与十题推理循环互相独立。

建议按以下顺序做下一轮，避免同时改动太多变量：

1. **先修本地评测和报告口径**：Requests 导入来源、产品修改分类、合规/非合规 sed 分开统计；修正待执行版本打包 4→5。不动原始日志。
2. **只修两个生命周期契约**：提交成功后下条消息必须纯文本 final；continuation/compaction 不重启 bootstrap。先测 requests_7205、rich_4075。
3. **再测短路由和预算策略**：去掉开头 status、权威 warning 驱动收尾、已知多窗口才 sed、挂起复现短 timeout。重点测 rich_4079、fastapi_14258。
4. 在固定环境、固定 40/7/单命令上限下跑同十题，再与对应基线对比。不要把本地固定十题结果等同排行榜结果，也不要一次改变预算和全部技能后归因于其中某一项。

建议记录五个核心结果：产品源码补丁比例、最终验证通过率、真实首次产品编辑时间、提交后的工具调用数、压缩/续跑后的重复初始化数。合格多区域读取比例是辅助指标，不应为了提高它而进行没有必要的批量阅读。

[new-summary]: log/gemma-5stage-40c7m/results/summary.json
[old-summary]: log/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills-graph-6min-nav-batched-compact-budget/kaggle/working/results/summary.json
[new-config]: log/gemma-5stage-40c7m/sample_submission/eval_config.yaml
[old-config]: log/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills-graph-6min-nav-batched-compact-budget/kaggle/working/sample_submission/eval_config.yaml
[system]: log/gemma-5stage-40c7m/sample_submission/prompts/system.md
[rich4075-trace]: log/gemma-5stage-40c7m/results/traces/trace_rich_4075.json
[req7205-trace]: log/gemma-5stage-40c7m/results/traces/trace_requests_7205.json
[req7205-agent]: log/gemma-5stage-40c7m/agent_logs/requests_7205.log
[reasoning-check]: log/gemma-5stage-40c7m/reasoning_patch_http_check.json
[req7309-tests]: log/gemma-5stage-40c7m/results/test_outputs/requests_7309.log
[req7427-tests]: log/gemma-5stage-40c7m/results/test_outputs/requests_7427.log
[notebook-run]: notebook/gemma-5stage-40c7m-1.ipynb
[notebook-base]: notebook/gemma-5stage-40c7m.ipynb

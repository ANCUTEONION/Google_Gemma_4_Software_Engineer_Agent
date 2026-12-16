# Kaggle GPU Notebook 顺序运行

本机 Python 只负责查询和提交，两个 Notebook 的计算发生在 Kaggle。脚本面向 Windows。

当前等待对象固定为 `shenjiancong/single-agent-skill/15`。该后台版本结束并释放 GPU 后，依次提交：

1. `notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills-graph-6min-nav-batched-compact.ipynb`
2. `notebook/getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills-graph-6min-nav-batched-compact-budget.ipynb`

代码分别读取 Kaggle 上 `single-agent-skill` 的 v14、v16，并核对与上述本地文件的代码单元一致。
两个实验都使用用户确认的 v16（7/01）环境。不会原地重启历史版本，而是创建新的运行。
对应目标为 `shenjiancong/gemma4-nav-compact`、`shenjiancong/gemma4-nav-compact-budget`。
目标不存在时创建私有 Notebook；同名目标存在时会新增运行版本。原始两个本地文件不修改。

## 1. 安装

在项目根目录打开 PowerShell。当前机器已经在下面的独立环境安装了 Kaggle CLI 2.2.4；换机器时执行：

```powershell
python -m venv .\tmp\kaggle-cli-venv
.\tmp\kaggle-cli-venv\Scripts\python.exe -m pip install "kaggle==2.2.4"
```

验证安装：

```powershell
.\tmp\kaggle-cli-venv\Scripts\kaggle.exe --version
```

不需要激活虚拟环境，也不需要修改 PowerShell 执行策略。

## 2. 登录

```powershell
.\tmp\kaggle-cli-venv\Scripts\kaggle.exe auth login
```

在打开的浏览器中用 `shenjiancong` 授权。命令行登录与浏览器网页登录是两套状态。
如果已经登录了其他账号，用 `auth login --force` 重新授权。

如果 OAuth 不方便，可到 https://www.kaggle.com/settings/api 的 Legacy API Credentials
下载 `kaggle.json`，放到 `~/.kaggle/kaggle.json`。不要把密钥放进项目或聊天。

## 3. 检查账号、额度、当前运行

```powershell
.\tmp\kaggle-cli-venv\Scripts\kaggle.exe config view
.\tmp\kaggle-cli-venv\Scripts\kaggle.exe quota
.\tmp\kaggle-cli-venv\Scripts\python.exe .\scripts\kaggle_queue.py
```

`config view` 应显示用户名 `shenjiancong`。`quota` 是剩余 GPU/TPU 时长，不是并发会话列表。
脚本默认只检查：验证用户名，在线获取额度，查询 v15 状态，读取 v14/v16 并校验代码、镜像和输入。
默认检查不会提交或启动 Notebook。账号不匹配时停止。

你提供的 URL 中 `scriptVersionId=360825352` 是内部 ID，不是 `v1`、`v2` 这样的版本序号。
默认显式等待 v15，避免把后来保存的 v16 当作当前运行。如果显式传入不带序号的目标，
脚本首次启动会固定该 Notebook 当时的最新已保存版本；请确认它就是你要等待的运行。
后续新增版本不会切换队列中已经固定的等待目标。也可以明确指定网页 Versions 中的序号：

```powershell
# 下面的 12 仅为示例，请替换为实际版本序号
.\tmp\kaggle-cli-venv\Scripts\python.exe .\scripts\kaggle_queue.py --wait-for shenjiancong/single-agent-skill/12
```

## 4. 启动队列

确认检查结果正确后执行：

```powershell
.\tmp\kaggle-cli-venv\Scripts\python.exe -u .\scripts\kaggle_queue.py --run
```

每 60 秒查询一次。当前 v15 完成、报错或确认取消后，等待 60 秒给服务器释放 GPU，再提交 compact。
compact 必须成功完成，再等待 60 秒才提交 budget。
每次提交会记录返回的具体版本序号，并只监测这个版本，避免把旧版本的成功状态当成本次完成。
新提交的实验报错或取消会停止队列。任何未知状态都会停止队列。短暂查询网络错误最多重试 5 次。
`CANCEL_REQUESTED` 仍视作等待状态，不能提前当作 GPU 已释放。

本机应保持开机、联网、不休眠，并保持这个 PowerShell 进程运行到两个任务结束。
本次已由 Codex 启动隐藏后台队列，不需要再执行一次 `--run`。查看实时调度日志：

```powershell
Get-Content .\tmp\kaggle-queue\queue-error.log -Tail 20 -Wait
```

该文件包含正常运行日志，文件名中的 `error` 不表示任务失败；`queue.log` 保存额度等标准输出。
关闭查看日志的窗口不会停止隐藏队列。重启电脑会停止本地队列，之后可用原 `--run` 命令续跑。
关浏览器不影响已经发起的 Kaggle 后台任务。关闭脚本会使后续调度停止；已经提交的任务继续运行。
不要同时在网页启动额外 GPU 会话；脚本不能查询所有交互会话，也不能突破 GPU 并发或每周时长限制。
如果 GPU 仍不可分配、额度不足或 Kaggle 拒绝上传，脚本会报告错误并停止，不会无限重提任务。

## 5. 上传配置与运行条件

登录后可以预览上传配置；该命令只读取 Kaggle 并写入本地预览文件，不提交计算任务：

```powershell
.\tmp\kaggle-cli-venv\Scripts\python.exe .\scripts\kaggle_queue.py --dry-run
```

上传副本和 `kernel-metadata.json` 放在 `tmp/kaggle-queue/staging/`，预览文件放在同级 `preview/`。
固定使用 v16 的 `NvidiaL4`（L4 ×4），保持关闭互联网，显式指定镜像摘要：

```text
gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9
```

挂载以下四项输入（模型 slug 的 `Other` 大小写保留 API 返回值）：

- 比赛：`gemma-4-developer-agent`
- 数据集：`shenjiancong/single-agent-skill-output`
- 离线依赖：`metric/gemma-4-developer-agent-wheelhouse`
- 模型：`google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`

账号必须已接受比赛规则、获得模型和数据集访问权限，并具备相应 L4 使用资格。
数据集按 API 的 slug 挂载其可用版本，模型固定为第 2 版。需要严格冻结数据集版本时，先在 Kaggle 核对输入。
若输入被 Kaggle 拒绝，队列会阻塞，避免把输入缺失的结果当成有效对照实验。
API 的成功状态只表示 Notebook 完成；具体评测结果仍需检查 Notebook 输出。

## 6. 恢复与重跑

进度保存在 `tmp/kaggle-queue/state.json`。中断后重新执行同一条 `--run` 命令，
会接着监测已提交版本，跳过已完成任务。保留这个目录。Windows 文件锁会阻止同一份队列同时运行两次。
状态同时保存代码摘要和上传配置；代码或环境变化时拒绝续跑，避免混用实验配置。
旧版状态仅在尚未提交任何实验时自动迁移；已有提交的旧状态需要先人工核对。

如果提交期间断网，服务端可能已接收任务但本机没有收到版本号。脚本会留下 `submitting`，
再次启动时报告 `Upload result uncertain` 并停止。先在对应 Kaggle Notebook 的 Versions 核对：

- 如果已有新运行，把状态中 `runs` 下该目标的值从 `submitting` 改为 `用户名/目标slug/版本序号`，再执行原命令。
- 如果确认没有创建任何版本，删除 `runs` 下该目标的键，再执行原命令。
- 如果有 `blocked` 字段，先核实输入和该次运行；修复输入后用新的队列状态重新运行，不要直接绕过检查。

全部完成后，原命令不会再提交。需要重新做一轮实验时，用新的状态路径：

```powershell
.\tmp\kaggle-cli-venv\Scripts\python.exe -u .\scripts\kaggle_queue.py --run --state .\tmp\kaggle-queue-round2\state.json
```

如果 Notebook 自身失败，修复后也用新的状态路径重跑；默认会重新执行两个实验。

## 验证

```powershell
.\tmp\kaggle-cli-venv\Scripts\python.exe -m unittest discover -s scripts -p test_kaggle_queue.py -v
```

本地测试不会发起真实 GPU 任务。SDK 请求测试会验证 `version_label=vN`：
安装的 CLI 2.2.4 的 `kernels_status` 会忽略版本参数，因此脚本直接使用官方 SDK 发送这个字段。

官方参考：

- https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md

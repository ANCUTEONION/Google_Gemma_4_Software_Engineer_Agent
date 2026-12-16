"""Build the self-contained, unexecuted Kaggle E05 source-edit training notebook."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tmp/submission_preview/submission_0.13_e05_0.17/submission.zip"
BASELINE_HASH = "491d62ca72399083c7b23a4021f03c02d501d6d8f4c1bd442ddda70354ede592"


def build_notebook(output, baseline=BASELINE):
    here = Path(__file__).resolve().parent
    raw = Path(baseline).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASELINE_HASH:
        raise ValueError("The notebook must embed the approved E05 0.17 baseline")
    cells = []

    def add(kind, source, tag=None):
        cell = dict(cell_type=kind, id=f"e05-{len(cells):02d}",
                    metadata={"tags": [tag]} if tag else {},
                    source=textwrap.dedent(source).strip() + "\n")
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # E05 0.17 · Source-edit LoRA · 4×L4

    从当前 E05 基线训练源码编辑 LoRA，完成后生成可提交的 `submission.zip`。
    基线 ZIP 已原样内嵌，**无需另建数据集上传基线**。本文件包含所需脚本，无需上传本地 Python 文件。

    新建 Kaggle Notebook → Import Notebook → 上传本文件。设置 **GPU L4 ×4、Internet Off**。
    检查下面三个 Inputs 已添加；导入时若未自动带入，请手动添加：

    1. [Serving and LoRA Verification Kit](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit)
    2. [官方比赛 Wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse)
    3. [Google Gemma 4](https://www.kaggle.com/models/google/gemma-4) → Transformers → **gemma-4-31b-it-qat-q4_0-unquantized**

    然后 **Save Version → Save & Run All**。不运行整批 agent 解题评测，不自动提交比赛。
    首轮使用原生成功轨迹中的合格源码 `edit_file` 调用；原提示词和推理仅作上下文，不计算 loss。
    LoRA 的训练和验证 loss 不能证明比赛提分，最后仍需你上传生成的 ZIP 查看分数。
    """)
    add("code", """
    import time
    from pathlib import Path
    from datetime import datetime, timezone

    SESSION_STARTED = time.monotonic()  # 包含下面的依赖检查、模型加载和训练时间
    RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    INPUT = Path('/kaggle/input')
    RUN = Path('/kaggle/working') / ('e05_lora_run_' + RUN_ID)
    CODE = RUN / 'code'
    RUN.mkdir(parents=True, exist_ok=False)
    CONFIG = dict(rank=16, alpha=8, learning_rate=2e-5, accumulation=4,
                  epochs=3, max_updates=50, seed=42, session_hours=4.0,
                  reserve_minutes=15, attention_chunk=2048)
    print('Run directory:', RUN)
    print('Parameters:', CONFIG)
    """, "settings")

    sources = {name: (here / name).read_text(encoding="utf-8") for name in (
        "notebook_setup.py", "prepare_data.py", "training.py", "package_submission.py")}
    add("code", "import sys\nCODE.mkdir(parents=True, exist_ok=True)\nSOURCES = " + repr(sources) + "\n"
        "for name, source in SOURCES.items():\n"
        "    (CODE / name).write_text(source, encoding='utf-8')\n"
        "sys.path.insert(0, str(CODE))\nprint('Self-contained training scripts prepared.')\n", "embedded_modules")

    add("code", "import base64, hashlib\nBASELINE_ZIP = RUN / 'e05_017_baseline.zip'\n"
        + "BASELINE_ZIP.write_bytes(base64.b64decode(" + repr(base64.b64encode(raw).decode("ascii")) + "))\n"
        + f"assert hashlib.sha256(BASELINE_ZIP.read_bytes()).hexdigest() == {BASELINE_HASH!r}\n"
        + "print('Exact E05 0.17 baseline restored; no weights are embedded.')\n", "baseline")
    add("markdown", """
    ## 1. 固定输入和依赖（先做 CPU 检查）

    原生 JSONL 和三个核心 wheel 都检查 SHA256。Transformers 5.13.1、tokenizers 0.22.2、
    safetensors 0.8.0 固定为已核对的官方 wheel；保留 Kaggle GPU 镜像的 PyTorch/CUDA。
    安装后检查 Transformers 的必需依赖和 torch extra，缺失或版本不符时明确停止。
    数据变化或输入不匹配时会在加载模型前停止。请从新 kernel 执行 Run All。
    """)
    add("code", """
    import json
    from notebook_setup import locate_training_inputs, verify_wheels, install_offline_wheels, environment_receipt

    DATA_FILE, MODEL_DIR = locate_training_inputs(INPUT)
    WHEELS = verify_wheels(INPUT)
    install_offline_wheels(WHEELS)
    ENVIRONMENT = environment_receipt(MODEL_DIR, DATA_FILE, WHEELS)
    import torch
    ENVIRONMENT['cuda'] = torch.version.cuda
    ENVIRONMENT['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    assert len(ENVIRONMENT['gpus']) == 4 and all('L4' in n for n in ENVIRONMENT['gpus']), 'Select GPU L4 x4'
    (RUN / 'environment.json').write_text(json.dumps(ENVIRONMENT, indent=2), encoding='utf-8')
    print(json.dumps(ENVIRONMENT, indent=2))
    """, "bootstrap")
    add("markdown", """
    ## 2. 筛选与仓库隔离验证集

    总上下文 ≤8192、完整 completion ≤1536，不截断；只监督编辑调用尾段和结束标记。
    排除测试/临时路径、首次提交后回合、辅助摘要、无效参数与失败或缺失的工具结果。
    按源码编辑内容去重后，seed 42 按仓库划分约 90/10。

    本地已核对的快照得到 42 条样本：训练 38 条、验证 4 条，共 6035 个监督 token。
    正式结果以这一格生成的报告为准；这些是原生 Budget-Fit 示例，不是 E05 自己采集的轨迹。
    """)
    add("code", """
    from transformers import AutoTokenizer
    from prepare_data import prepare_dataset, make_labels

    TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    TRAIN, HELD, DATA_REPORT = prepare_dataset(DATA_FILE, TOKENIZER, RUN / 'data_audit',
                                               max_context=8192, max_completion=1536, seed=CONFIG['seed'])
    assert DATA_REPORT['source_sha256'] == ENVIRONMENT['native_sha256']
    # 检查真实目标边界；不对历史工具输出或当前 reasoning 计算损失。
    for example in TRAIN + HELD:
        labels = make_labels(example)
        assert all(value == -100 for value in labels[:example['start']])
        assert labels[example['start']:] == example['ids'][example['start']:]
    print(json.dumps(DATA_REPORT, ensure_ascii=False, indent=2))
    print('Planned optimizer updates:', min(CONFIG['max_updates'], CONFIG['epochs'] *
          ((len(TRAIN) + CONFIG['accumulation'] - 1) // CONFIG['accumulation'])))
    """, "data")
    add("markdown", """
    ## 3. 加载冻结的 31B 基座并训练

    第 30–59 层的 q/o/down 投影，共 90 个 LoRA 模块；rank 16、alpha 8，训练和导出都使用 0.5 缩放。
    单进程按层分到四张 GPU，microbatch 1、梯度累积 4，不再乘 GPU 数。
    不使用 DDP 或自动 QLoRA fallback，不更换模型尺寸。

    最多三轮或 50 次完整更新；四小时预算预留十五分钟收尾。38 条训练样本预计最多 30 次更新。
    前两个更新也属于正式训练。每轮及每十次更新保存 adapter；训练失败不会签发可打包凭据。
    时间检查发生在算子之间，无法中断正在执行的 CUDA 操作；验证/导出发现总时限已过也会停止，
    不签发通过凭据。十五分钟是收尾预留，不能保证单个长算子不会使实际运行超过四小时。
    """)
    add("code", """
    from training import load_training_model, run_training

    MODEL, LORA_MODULES = load_training_model(MODEL_DIR, CONFIG)
    RESULT = run_training(MODEL, LORA_MODULES, TRAIN, HELD, RUN, SESSION_STARTED, CONFIG)
    ADAPTER_DIR = RUN / 'trained_adapter' / 'main_lora'
    """, "training")
    license_text = (here / "LICENSE").read_text(encoding="utf-8")
    notice = """E05 source-edit LoRA adapter, modified by this notebook's runner.
Base: Google Gemma 4 31B QAT, Apache License 2.0.
Training checkpoint: google/gemma-4-31B-it-qat-q4_0-unquantized.
Serving checkpoint: google/gemma-4-31b-it-qat-w4a16-ct.
Native demonstrations: Dmitrii Gluzdov, CC BY 4.0.
https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit
Native task texts: SWE-rebench (Nebius) and clean Python tasks (White Circle), CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/
Training memory-saving implementation follows the public 4-L4 notebook:
https://www.kaggle.com/code/ayush04barai/lora-step-2?scriptVersionId=366776559
The E05 baseline prompt derives from Igor Zharov's Budget-Aware agent and Wilmer E. Henao's Budget-Fit core.
No external-tier or E4B adapter weights are included.
"""
    add("markdown", """
    ## 4. 验证与提交包

    训练函数已比较固定验证集 loss、验证 BF16 保存重载、检查梯度与基座冻结。
    下格进一步核对 180 个权重张量、实际形状、缩放、非有限值和训练凭据。
    E05 提示词/采样/时间预算逐字节保留，agent.yaml 只新增 `adapter: main_lora`。
    运行成功后下载本轮目录中的 **submission.zip**，手动提交 Kaggle。
    """)
    add("code", "from package_submission import build_submission\n"
        + f"(ADAPTER_DIR / 'LICENSE').write_text({license_text!r}, encoding='utf-8')\n"
        + f"(ADAPTER_DIR / 'NOTICE.txt').write_text({notice!r}, encoding='utf-8')\n"
        + "SUBMISSION_ZIP = RUN / 'submission.zip'\n"
        + "PACKAGE_REPORT = build_submission(BASELINE_ZIP, ADAPTER_DIR, SUBMISSION_ZIP, RUN / 'package_report.json')\n"
        + "print(json.dumps(PACKAGE_REPORT, indent=2))\n"
        + "print('Download the submission for this run:', SUBMISSION_ZIP)\n"
        + "from IPython.display import FileLink, display\n"
        + "display(FileLink(str(SUBMISSION_ZIP.relative_to('/kaggle/working'))))\n", "package")
    add("markdown", """
    ## 产物说明

    本轮所有输出位于 `/kaggle/working/e05_lora_run_时间戳/`：

    - **submission.zip**：最终比赛提交文件；存在通过验证且与权重哈希绑定的训练凭据才生成。
    - `training_result.json` / `training_history.json`：实际更新数、loss、监督 token 与停止原因。
    - `data_audit/`：筛选统计及仓库隔离划分；`environment.json`：输入和依赖信息。
    - `trained_adapter/main_lora/`：最终权重、配置、LICENSE、NOTICE、训练凭据。
    - `checkpoints/`：每轮及每十次更新的 adapter 快照，不包含优化器状态，不用于自动续训。

    这是编辑调用的小样本 SFT，不直接学习新的定位、验证或多智能体流程。
    验证 loss 下降和 adapter 加载成功不能证明公有测试集超过 0.17；请以你实际提交的分数记录结果。
    """)
    metadata = dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.12"),
        kaggle=dict(accelerator="nvidiaL4", isGpuEnabled=True, isInternetEnabled=False,
                    language="python", sourceType="notebook", dataSources=[
                        dict(sourceType="competition", sourceId=149921),
                        dict(sourceType="datasetVersion", sourceId=20645374),
                        dict(sourceType="datasetVersion", sourceId=21807884),
                        dict(sourceType="modelInstanceVersion", sourceId=897279)]))
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build_notebook(ROOT / "notebook/e05-017-source-edit-lora-training.ipynb"))

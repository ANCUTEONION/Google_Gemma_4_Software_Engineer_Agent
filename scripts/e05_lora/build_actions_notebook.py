"""Build the native-action experiment without changing the edit-only notebook."""
import ast
import importlib.util
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build_notebook(output):
    spec = importlib.util.spec_from_file_location("e05_original_builder", HERE / "build_notebook.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    output = original.build_notebook(output)
    nb = json.loads(output.read_text(encoding="utf-8"))

    def cell(tag):
        return next(c for c in nb["cells"] if tag in c["metadata"].get("tags", []))

    def replace(tag, source):
        cell(tag)["source"] = textwrap.dedent(source).strip() + "\n"

    def preceding(tag, source):
        nb["cells"][nb["cells"].index(cell(tag)) - 1]["source"] = textwrap.dedent(source).strip() + "\n"

    nb["cells"][0]["source"] = textwrap.dedent("""
    # E05 0.17 · Native successful-action LoRA · 4×L4

    从103条原生成功轨迹筛选合格的读取、搜索、源码编辑、验证与首次提交动作。
    **这是工具执行证据支持的候选动作，不代表每个中间决策都经过独立语义验证。**
    不混入失败轨迹，不监督推理文字；保留原生 token IDs、E05 原提示词与推理配置。

    设置 GPU L4 ×4、Internet Off；Inputs 与旧训练 notebook 相同：
    Verification Kit、官方 Wheelhouse、Google Gemma4 Transformers
    `gemma-4-31b-it-qat-q4_0-unquantized/2`。
    原始 E05 ZIP 和脚本已经内嵌，无需另传基线。

    先输出完整候选池和本轮训练子集的统计，再加载模型。
    本轮最多160个多任务/多工具样本，只遍历一次；最多50次更新、会话4小时，先到者停止。
    完成训练后，先用固定任务 notebook 比较 base 与新 adapter，再决定官方提交。
    本文件仅训练、验证和导出，不自动提交比赛。
    """).strip() + "\n"
    replace("settings", """
    import time
    from pathlib import Path
    from datetime import datetime, timezone

    SESSION_STARTED = time.monotonic()
    RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    INPUT = Path('/kaggle/input')
    RUN = Path('/kaggle/working') / ('e05_actions_lora_run_' + RUN_ID)
    CODE = RUN / 'code'
    RUN.mkdir(parents=True, exist_ok=False)
    CONFIG = dict(rank=16, alpha=8, learning_rate=2e-5, accumulation=4,
                  epochs=1, max_updates=50, seed=42, session_hours=4.0,
                  reserve_minutes=15, attention_chunk=2048,
                  max_train_examples=160, validation_examples=8)
    print('Run directory:', RUN)
    print('Parameters:', CONFIG)
    """)
    embedded = cell("embedded_modules")
    tree = ast.parse(embedded["source"])
    sources = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "SOURCES" for t in n.targets))
    for name in ("prepare_actions.py", "training_actions.py"):
        sources[name] = (HERE / name).read_text(encoding="utf-8")
    embedded["source"] = ("import sys\nCODE.mkdir(parents=True, exist_ok=True)\nSOURCES = " + repr(sources)
                          + "\nfor name, source in SOURCES.items():\n"
                          + "    (CODE / name).write_text(source, encoding='utf-8')\n"
                          + "sys.path.insert(0, str(CODE))\nprint('Native-action scripts prepared.')\n")
    preceding("data", """
    ## 2. 原生动作候选池、仓库隔离与本轮覆盖

    保留完整 context<=8192 / completion<=1536 的单工具调用，不截断。
    排除非法参数、执行失败/缺失结果、危险或变更测试的命令、临时/测试写入、辅助及提交后回合。
    包括首次 submit_patch，但必须有记录的成功工具响应。
    原始历史和当前推理仍为上下文；只对调用尾段和结束标记计算 loss。

    先按仓库隔离，再为本轮选择最多160个样本；完整候选池不是本轮实际训练量。
    某工具没有合格示范时如实报告，不为凑齐工具数而保留坏动作。
    """)
    replace("data", """
    from collections import Counter
    from transformers import AutoTokenizer
    from prepare_actions import prepare_dataset, make_labels
    from training_actions import select_pilot, select_validation

    TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    TRAIN, HELD, DATA_REPORT = prepare_dataset(DATA_FILE, TOKENIZER, RUN / 'data_audit',
                                               max_context=8192, max_completion=1536, seed=CONFIG['seed'])
    assert DATA_REPORT['source_sha256'] == ENVIRONMENT['native_sha256']
    for example in TRAIN + HELD:
        labels = make_labels(example)
        assert all(value == -100 for value in labels[:example['start']])
        assert labels[example['start']:] == example['ids'][example['start']:]
    PILOT = select_pilot(TRAIN, max_examples=CONFIG['max_train_examples'], seed=CONFIG['seed'])
    VALID_PANEL = select_validation(HELD, max_examples=CONFIG['validation_examples'], seed=CONFIG['seed'])
    def coverage(examples):
        return dict(examples=len(examples), tasks=len({e['issue'] for e in examples}),
                    repositories=len({e['repo'] for e in examples}),
                    tools=dict(Counter(e['tool_name'] for e in examples)),
                    supervised_tokens=sum(len(e['ids']) - e['start'] for e in examples))
    PREVIEW = dict(full_train=coverage(TRAIN), pilot=coverage(PILOT), validation_panel=coverage(VALID_PANEL))
    (RUN / 'pilot_preview.json').write_text(json.dumps(PREVIEW, indent=2), encoding='utf-8')
    print(json.dumps(DATA_REPORT, ensure_ascii=False, indent=2))
    print(json.dumps(PREVIEW, ensure_ascii=False, indent=2))
    print('Planned optimizer updates:', min(CONFIG['max_updates'], (len(PILOT)+3)//4))
    """)
    preceding("training", """
    ## 3. 一轮、有时限的多动作训练

    复用已跑通的四L4 BF16训练器：冻结基座，第30–59层 q/o/down，rank16/alpha8，实际scale0.5。
    从基座新建adapter，不接着训练旧编辑adapter。microbatch1、累积4、LR2e-5。
    训练子集只遍历一次；会话4小时包含加载和验证，预留15分钟收尾。
    实际完成的样本、任务、工具覆盖另存 training_coverage.json。
    算子间合作检查不能强行中断CUDA操作，因此预算不是硬实时保证。
    """)
    replace("training", """
    from training import load_training_model
    from training_actions import run_training

    MODEL, LORA_MODULES = load_training_model(MODEL_DIR, CONFIG)
    RESULT = run_training(MODEL, LORA_MODULES, TRAIN, HELD, RUN, SESSION_STARTED, CONFIG)
    ADAPTER_DIR = RUN / 'trained_adapter' / 'main_lora'
    """)
    cell("package")["source"] = cell("package")["source"].replace("E05 source-edit LoRA adapter", "E05 native-action LoRA adapter")
    preceding("package", """
    ## 4. 导出候选提交包，下一步先做 Notebook 对照

    训练器比较固定验证面板loss，并检查基座冻结、梯度、权重非零/有限和保存重载一致性。
    下格复用正式打包校验，E05提示词/采样/预算逐字节保留。
    导出的submission.zip是候选包；先做base/adapter固定任务测试，不自动上传比赛。
    """)
    nb["cells"][-1]["source"] = textwrap.dedent("""
    ## 本轮输出

    `/kaggle/working/e05_actions_lora_run_时间戳/` 包含：
    `submission.zip`、`trained_adapter/main_lora/`、`training_result.json`、
    `training_coverage.json`、`training_history.json`、`pilot_preview.json`、
    `data_audit/`、`environment.json` 和 `package_report.json`。

    训练池、抽取子集和实际完成量分别记录。工具执行成功不等于动作最优；
    loss下降不等于修复率提高，也不保证更短推理。下一步比较生成量、时间、非法/重复调用和修复结果。
    """).strip() + "\n"
    output.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build_notebook(ROOT / "notebook/e05-017-native-actions-lora-training.ipynb"))

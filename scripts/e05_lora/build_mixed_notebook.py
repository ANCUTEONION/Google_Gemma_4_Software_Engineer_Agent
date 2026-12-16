"""Build the self-contained two-session 0.18 mixed-action training handoff."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build_notebook(output=None):
    output = Path(output or ROOT / 'notebook/e05-018-mixed-recovery-lora-training.ipynb')
    cells = []

    def add(kind, text, tag=None):
        cell = dict(cell_type=kind, id=f'e05-mixed-{len(cells):02}',
                    metadata={'tags': [tag]} if tag else {},
                    source=textwrap.dedent(text).strip() + '\n')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
    # E05 0.18 · 混合成功与恢复动作 · 最多两轮 LoRA

    先复制 [Budget-Aware v2](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2)，
    核对 Original environment 的日期为 **2026-07-01**，再替换为本文件全部单元格。
    选择 **L4×4、Internet Off**；复制本身不保证实际 GPU 镜像日期，必须核对运行输出。
    需要 Kit、官方 wheelhouse、比赛、官方 **31B unquantized V2** 及队友上传的 **0.18 agent Dataset**。
    本文件包含全部训练代码，但不包含基线 ZIP、模型或轨迹。

    错误历史只作上下文；只监督已筛选成功调用及结束标记。
    不足20条恢复动作或不足8个恢复任务时，在加载模型前停止。
    数据达标后最多400条独立动作、两轮、200次更新；累计15h，单会话最多11h。
    第一会话未完成时，保存输出并在第二会话加载完整 checkpoint 续训。
    不自动运行整批agent解题或正式提交。详细输入、续训和检查说明见同名README。
    ''')
    add('code', '''
    import time
    from pathlib import Path
    from datetime import datetime, timezone

    SESSION_STARTED = time.monotonic()  # 包含安装、CPU筛选、加载、验证与导出
    RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    INPUT = Path('/kaggle/input')
    RUN = Path('/kaggle/working') / ('e05_mixed_lora_run_' + RUN_ID)
    CODE = RUN / 'code'
    RUN.mkdir(parents=True, exist_ok=False)
    # 改为队友上传的数据集内 agent.yaml 所在目录；也支持原始 submission.zip。
    BASELINE_SOURCE = '/kaggle/input/datasets/REPLACE_OWNER/e05-018-time-budget-agent'
    # 第二会话填写完整checkpoint目录；不能填BF16 adapter或submission.zip。
    RESUME_FROM = None
    DATA_ONLY = False  # True仅做CPU数据/输入审计；不加载模型
    SMOKE_TEST = False  # True为独立的两更新验收，不得作为正式两轮实验续训
    CONFIG = dict(rank=16, alpha=8, learning_rate=2e-5, min_learning_rate=2e-6,
                  accumulation=4, epochs=2, max_updates=200, seed=42,
                  session_hours=11, total_hours=15, reserve_minutes=30,
                  final_reserve_minutes=45, validation_examples=16, attention_chunk=2048)
    if SMOKE_TEST:
        CONFIG.update(max_updates=2, session_hours=1, validation_examples=2)
    print('Run directory:', RUN)
    print('Mode:', 'CPU data audit' if DATA_ONLY else 'two-update smoke' if SMOKE_TEST else 'formal training')
    print('Config:', CONFIG)
    ''', 'settings')
    names = ('notebook_setup.py', 'mixed_setup.py', 'prepare_data.py', 'prepare_actions.py',
             'prepare_mixed.py', 'training.py', 'training_mixed.py',
             'package_submission.py', 'package_mixed.py')
    sources = {name: (HERE / name).read_text(encoding='utf-8') for name in names}
    add('code', 'import sys\nCODE.mkdir(parents=True, exist_ok=True)\nSOURCES = ' + repr(sources)
        + "\nfor name, source in SOURCES.items():\n    (CODE / name).write_text(source, encoding='utf-8')\n"
          "sys.path.insert(0, str(CODE))\nprint('Self-contained scripts prepared.')\n", 'embedded_modules')
    add('markdown', '''
    ## 1. 固定输入与离线环境

    仅安装已核对哈希的 transformers5.13.1、tokenizers0.22.2、safetensors0.8.0；
    使用镜像自带torch/CUDA，不在wheelhouse强找torch，也不跨ABI替换。
    从全新kernel Run All，安装前不要import transformers/tokenizers。
    0.18的四个文件逐字节核对；模型必须是未压缩的31B QAT半精度训练格式。
    ''')
    add('code', '''
    import hashlib, json, sys
    from notebook_setup import locate_training_inputs, verify_wheels, install_offline_wheels, environment_receipt
    from mixed_setup import stage_baseline, locate_resume, RESERVED_VALIDATION_REPOS

    BASELINE_ZIP = RUN / 'e05_018_baseline.zip'
    BASELINE_IDENTITY = stage_baseline(BASELINE_SOURCE, BASELINE_ZIP)
    DATA_FILE, MODEL_DIR = locate_training_inputs(INPUT)
    if MODEL_DIR.name != '2':
        raise ValueError('Select official unquantized training model version2; do not silently change the base')
    KIT_DIR = DATA_FILE.parent
    task_files = [p for p in INPUT.rglob('tasks.jsonl') if 'gemma-4-developer-agent' in str(p)]
    if len(task_files) != 1:
        raise ValueError('Attach exactly one competition tasks.jsonl for public-repository exclusion')
    PUBLIC_TASKS = task_files[0]
    WHEELS = verify_wheels(INPUT)
    install_offline_wheels(WHEELS)
    ENVIRONMENT = environment_receipt(MODEL_DIR, DATA_FILE, WHEELS)
    ENVIRONMENT['baseline'] = BASELINE_IDENTITY
    ENVIRONMENT['public_tasks_sha256'] = hashlib.sha256(PUBLIC_TASKS.read_bytes()).hexdigest()
    (RUN / 'environment.json').write_text(json.dumps(ENVIRONMENT, indent=2), encoding='utf-8')
    print(json.dumps(ENVIRONMENT, indent=2))
    RESUME_CHECKPOINT = locate_resume(RESUME_FROM).parent if RESUME_FROM else None
    ''', 'bootstrap')
    add('markdown', '''
    ## 2. 冻结数据清单与恢复证据（CPU）

    只读native成功轨迹和external A/B；不读B2、unresolved或现成adapter。
    native原始IDs不变；external只编码prefix，拼接保存的completion IDs。
    完整上下文<=8192、completion<=1536，过长丢弃。排除公共仓库、去重、仓库隔离。
    50/30/20是目标比例，真实不足不复制补数；恢复必须有可核对的历史错误与正确恢复证据。
    审计失败仍保留报告；不要绕过下面的ready检查。
    ''')
    add('code', '''
    from prepare_mixed import prepare_dataset
    from prepare_data import make_labels
    from transformers import AutoTokenizer

    TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    TRAIN, HELD, DATA_REPORT = prepare_dataset(
        KIT_DIR, TOKENIZER, RUN / 'data_audit', PUBLIC_TASKS,
        max_examples=400, seed=CONFIG['seed'], max_context=8192, max_completion=1536,
        reserved_validation_repos=RESERVED_VALIDATION_REPOS)
    print(json.dumps(DATA_REPORT, ensure_ascii=False, indent=2))
    if not DATA_REPORT['ready']:
        raise RuntimeError('Data gate failed. Read data_audit; do not load the model or pad recovery examples.')
    if not TRAIN or not HELD or len(TRAIN) > 400:
        raise ValueError('Need nonempty repository-isolated train/validation and at most400 independent actions')
    for example in TRAIN + HELD:
        labels = make_labels(example)
        assert labels[:example['start']] == [-100] * example['start']
        assert labels[example['start']:] == example['ids'][example['start']:]
    assert {x['repo'] for x in TRAIN}.isdisjoint(x['repo'] for x in HELD)
    PLANNED_UPDATES = min(CONFIG['max_updates'], 2 * ((len(TRAIN) + 3) // 4))
    print('Independent train actions:', len(TRAIN), '; planned total updates:', PLANNED_UPDATES)
    # 稳定身份不包含挂载路径和运行时间。完整environment.json另存供排错。
    INPUT_IDENTITY = dict(
        baseline=BASELINE_IDENTITY['content_sha256'],
        environment={k: ENVIRONMENT[k] for k in ('packages', 'model_config_sha256', 'tokenizer_sha256',
                                                 'model_index_sha256', 'model_files', 'wheels')},
        public_tasks=ENVIRONMENT['public_tasks_sha256'],
        corpus=DATA_REPORT['source_files'],
        scripts={name: hashlib.sha256(source.encode()).hexdigest() for name, source in SOURCES.items()})
    (RUN / 'input_identity.json').write_text(json.dumps(INPUT_IDENTITY, indent=2), encoding='utf-8')
    if RESUME_CHECKPOINT is not None:
        resume_manifest = json.loads((RESUME_CHECKPOINT / 'checkpoint_manifest.json').read_text(encoding='utf-8'))
        if resume_manifest['next_group'] is None:
            raise RuntimeError('The saved update plan is already complete; do not load the model to repeat it')
        already_used = resume_manifest['cumulative_seconds'] + time.monotonic() - SESSION_STARTED
        if already_used + CONFIG['final_reserve_minutes'] * 60 >= CONFIG['total_hours'] * 3600:
            raise RuntimeError('No training time remains after the global finalization reserve; model not loaded')
    ''', 'data')
    add('markdown', '''
    ## 3. 最多两轮；完整状态续训

    新建FP32 LoRA，冻结BF16基座；第30–59层q/o/down、r16 alpha8，forward实际scale0.5。
    两轮共用一次5%warmup/cosine，最低2e-6。每10次更新、每轮末和软截止前保存完整状态。
    Checkpoint包括FP32参数、AdamW、全局cursor、冻结数据/顺序、随机状态、累计时间和输入身份。
    导出BF16用于提交，随后恢复原FP32参数。第二会话仍须相同环境、输入和实验配置。
    算子间检查时限，不能强行中断CUDA；预留收尾时间并记录真实耗时，不能承诺硬实时。
    ''')
    add('code', '''
    if not DATA_ONLY:
        import torch
        from training import load_training_model
        from training_mixed import run_training

        ENVIRONMENT['cuda'] = torch.version.cuda
        ENVIRONMENT['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        (RUN / 'environment.json').write_text(json.dumps(ENVIRONMENT, indent=2), encoding='utf-8')
        if len(ENVIRONMENT['gpus']) != 4 or any('L4' not in name for name in ENVIRONMENT['gpus']):
            raise RuntimeError('Select L4 x4; no CPU/offload/smaller model fallback')
        MODEL, LORA_MODULES = load_training_model(MODEL_DIR, CONFIG)
        RESULT = run_training(MODEL, LORA_MODULES, TRAIN, HELD, RUN, SESSION_STARTED,
                              CONFIG, resume_from=RESUME_CHECKPOINT, input_identity=INPUT_IDENTITY)
        print(json.dumps({k: RESULT[k] for k in ('status', 'updates', 'epochs_completed', 'partial_epoch',
                                               'recommended_adapter', 'checkpoint_dir', 'elapsed_minutes')}, indent=2))
    else:
        print('CPU audit complete. No model was loaded.')
    ''', 'training')
    add('markdown', '''
    ## 4. 各轮候选包与推荐包

    保存第一轮和第二轮/部分第二轮。提交ZIP只增加adapter文件和agent.yaml的adapter声明；
    0.18提示词、采样和评测预算保持原样。固定最多16条验证样本loss只用于推荐checkpoint。
    另行比较0.18 base/epoch1/epoch2解题率与耗时，再决定比赛提交。
    本格的打包在CPU执行；GPU会话计时会在打包后再次更新checkpoint，不重载模型。
    ''')
    license_text = (HERE / 'LICENSE').read_text(encoding='utf-8')
    notice = '''E05 0.18 mixed-action LoRA, modified by the notebook runner.
Base: Google Gemma 4 31B QAT, Apache License 2.0.
Training: google/gemma-4-31B-it-qat-q4_0-unquantized V2; serving: gemma-4-31b-it-qat-w4a16-ct.
Native demonstrations and converted external A/B: Dmitrii Gluzdov, CC BY 4.0.
https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit
External source: nebius/SWE-rebench-openhands-trajectories, CC BY 4.0.
Revision: 35455389ab51bf5e2306bfd436ef72d0f98bf882. Repository licenses remain applicable.
https://creativecommons.org/licenses/by/4.0/
Training partition/chunked attention follows https://www.kaggle.com/code/ayush04barai/lora-step-2?scriptVersionId=366776559
E05 prompt derives from Igor Zharov's Budget-Aware agent and Wilmer E. Henao's Budget-Fit core.
No existing adapter weights or unresolved/B2 positive supervision are used.
'''
    add('code', f'LICENSE_TEXT = {license_text!r}\nNOTICE_TEXT = {notice!r}\n' + textwrap.dedent('''
    if not DATA_ONLY:
        import shutil
        from package_mixed import build_submission
        from training_mixed import finalize_session

        PACKAGES = []
        RESULT['submission_ready'] = False
        try:
            for row in RESULT['epoch_adapters']:
                adapter = Path(row['adapter_dir'])
                (adapter / 'LICENSE').write_text(LICENSE_TEXT, encoding='utf-8')
                (adapter / 'NOTICE.txt').write_text(NOTICE_TEXT, encoding='utf-8')
                label = 'epoch' + str(row['epoch']) + ('' if row['complete'] else '_partial')
                destination = RUN / 'submissions' / label / 'submission.zip'
                manifest = build_submission(BASELINE_ZIP, adapter, destination,
                                            destination.with_name('package_report.json'))
                PACKAGES.append(dict(label=label, path=str(destination), sha256=manifest['submission_sha256']))
                if str(adapter) == RESULT['recommended_adapter']:
                    shutil.copyfile(destination, RUN / 'submission.zip')
            (RUN / 'package_index.json').write_text(json.dumps(PACKAGES, indent=2), encoding='utf-8')
            RESULT['submission_ready'] = True
        except BaseException as error:
            RESULT.update(status='failed', packaging_error=repr(error))
            raise
        finally:
            try:
                accounting = finalize_session(RESULT['checkpoint_dir'], SESSION_STARTED,
                                              RESULT['prior_cumulative_seconds'], CONFIG['session_hours'])
                RESULT.update({k: v for k, v in accounting.items() if k != 'status'})
            except BaseException as error:
                RESULT.update(status='failed', submission_ready=False, finalization_error=repr(error))
                raise
            finally:
                if RESULT['status'] != 'passed':
                    RESULT['submission_ready'] = False
                (RUN / 'training_result.json').write_text(json.dumps(RESULT, indent=2), encoding='utf-8')
        print(json.dumps(PACKAGES, indent=2))
        print('Recommended candidate:', RUN / 'submission.zip')
        print('Continue from:', RESULT['checkpoint_dir'])
    '''), 'package')
    add('markdown', '''
    ## 跨会话续训与后续验证

    Save & Run All 后确认输出完整；下一会话 Add Input → Notebook Output → 第一会话的保存版本。
    将RESUME_FROM填为该输入内明确的checkpoint目录（包含resume_state.pt），其余正式配置不改。
    默认11h的单次上限会自动被剩余累计15h缩短；第二会话不会重新warmup。
    checkpoint为本项目生成的可信训练状态，不能用adapter_model.safetensors替代。
    输入/代码/顺序改变时拒绝续训；两轮提前完成即停止。不要为用完额度继续循环。
    输出包括data_audit、environment、training_history、training_result、checkpoint和各轮submission。
    小样本/工具执行成功均不保证修复质量；本文件不宣称比赛得分提升。
    ''')
    notebook = dict(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12.13'},
        'kaggle': {'accelerator': 'nvidiaL4', 'isGpuEnabled': True, 'isInternetEnabled': False},
        'e05_mixed_training': {'base_score': 0.18, 'max_epochs': 2, 'total_gpu_hours': 15,
                               'requires_recovery_gate': True}}, nbformat=4, nbformat_minor=5)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    print(build_notebook())

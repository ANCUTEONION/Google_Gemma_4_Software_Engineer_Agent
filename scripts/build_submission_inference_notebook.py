"""Build a Kaggle notebook that evaluates an existing submission ZIP or directory."""
import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "notebook/gemma-v2-28c8m.ipynb"
GPU_DOCKER_IMAGE = ("gcr.io/kaggle-gpu-images/python@sha256:"
                    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")


def build_notebook(output):
    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    cells = []

    def add(kind, source, tag=None):
        cell = {
            "cell_type": kind, "id": f"submission-inference-{len(cells):02d}",
            "metadata": {"tags": [tag]} if tag else {},
            "source": textwrap.dedent(source).strip() + "\n",
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # 现成 submission ZIP / 目录 · 固定 5 / 10 题推理

    直接加载已有提交包，保留其中的提示词、LoRA、采样和每题预算。
    本 Notebook 不生成提示词、不训练、不重新打包提交、不自动提交比赛。

    **GPU L4 ×4，Internet Off，新会话。** 必须添加四项 Inputs：
    1. [比赛数据](https://www.kaggle.com/competitions/gemma-4-developer-agent/data)
    2. [官方 wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse)
    3. [Google Gemma 4](https://www.kaggle.com/models/google/gemma-4)：
       **Other → gemma-4-31b-it-qat-w4a16-ct → Version 2**（量化推理模型）
    4. 自己的 Dataset：完整 `submission.zip` 或自动解压后的目录（根下有 `agent.yaml`），
       带 LoRA 时必须含 adapter 权重和配置。

    流程：安装 → CPU 校验 → 启动服务/加载 LoRA → 短请求 → 所选任务及官方 Phase 2 验证。
    不使用参考 Notebook 的本地 reasoning parser 补丁。公开子集结果不等于公榜分数。

    **环境要求：Python 3.12 + 与 wheelhouse 中 vLLM 匹配的预装 PyTorch。**
    参考环境为 Python 3.12.13 / torch 2.10.0+cu128。单独导入 ipynb 未能固定实际镜像。
    请按配套 README 使用 `e05-submission-fixed-task-inference-kaggle/kernel-metadata.json`
    通过 Kaggle CLI 固定旧版 GPU 镜像；该外部文件不能通过网页 Import Notebook 一并导入。
    也可从以前使用 Python 3.12 的 Notebook Copy & Edit，固定 Original 环境，再导入本文件。
    新建于 Python 3.13 的 Notebook 选择 Original 或重启会话，不会自动变成 Python 3.12。
    """)
    add("code", """
    # 仅需修改此格。空路径会自动发现；有多个候选时明确填写准确路径。
    TASK_COUNT = 5  # 改为 10 跑下面全部 10 题，也可以编辑 TASK_IDS。
    TASK_IDS = [
        'fastapi_14986', 'requests_7427', 'requests_7315',
        'requests_7309', 'requests_7205', 'rich_4077',
        'rich_4079', 'rich_4076', 'rich_4075', 'fastapi_14258',
    ]
    # 保留参数名；既支持 ZIP 文件，也支持根下直接包含 agent.yaml 的目录。
    SUBMISSION_ZIP = '/kaggle/input/datasets/shenjiancong/single-agent-0-17-lora'
    COMPETITION_DIR = '/kaggle/input/competitions/gemma-4-developer-agent'
    WHEELHOUSE_PATH = '/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse'
    SERVING_MODEL_PATH = '/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'
    """, "settings")
    add("code", r'''
    import hashlib
    from pathlib import Path, PurePosixPath
    import shutil
    import stat
    import zipfile

    def select_task_ids(task_ids, task_count):
        if (type(task_count) is not int or not 1 <= task_count <= len(task_ids)
                or any(not isinstance(t, str) or not t.strip() for t in task_ids)
                or len(set(task_ids)) != len(task_ids)):
            raise ValueError('TASK_IDS must be nonempty/unique; TASK_COUNT must fit the list')
        return list(task_ids[:task_count])

    def sha256_file(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(2**20), b''):
                digest.update(chunk)
        return digest.hexdigest()

    def choose_input(explicit, candidates, label):
        paths = [Path(explicit)] if explicit else sorted({Path(p) for p in candidates if Path(p).exists()})
        if len(paths) != 1 or not paths[0].exists():
            raise ValueError(f'{label}: set its exact input path; found {[str(p) for p in paths]}')
        return paths[0]

    def find_submission_input(configured, input_root):
        if configured:
            return choose_input(configured, [], 'SUBMISSION_ZIP')
        input_root = Path(input_root)
        candidates = list(input_root.rglob('submission.zip'))
        candidates.extend(p.parent for p in input_root.rglob('agent.yaml'))
        return choose_input('', candidates, 'SUBMISSION_ZIP')

    def extract_submission(zip_path, root, allowed_extensions, max_total_bytes):
        root = Path(root)
        if root.exists() and (root.is_symlink() or any(root.iterdir())):
            raise ValueError('Submission extraction requires a new or empty directory')
        with zipfile.ZipFile(zip_path) as archive:
            infos = archive.infolist()
            if sum(i.file_size for i in infos) > max_total_bytes:
                raise ValueError('Submission exceeds the unpacked size limit')
            names = [i.filename for i in infos]
            if len(set(names)) != len(names):
                raise ValueError('Duplicate ZIP members')
            for info in infos:
                path = PurePosixPath(info.filename)
                if (path.is_absolute() or '..' in path.parts or '\\' in info.filename
                        or ':' in info.filename or '\x00' in info.filename
                        or stat.S_ISLNK(info.external_attr >> 16)):
                    raise ValueError(f'Unsafe ZIP member: {info.filename}')
                if not info.is_dir() and path.suffix.lower() not in allowed_extensions:
                    raise ValueError(f'Disallowed file extension: {info.filename}; '
                                     'preserve attribution as LICENSE.txt / NOTICE.txt')
            root.mkdir(parents=True, exist_ok=True)
            hashes = {}
            for info in infos:
                if info.is_dir():
                    continue
                content = archive.read(info)
                target = root / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                hashes[info.filename] = hashlib.sha256(content).hexdigest()
            return hashes

    def stage_submission(source, root, allowed_extensions, max_total_bytes):
        source, root = Path(source), Path(root)
        if source.is_symlink():
            raise ValueError('Submission input must not be a symlink')
        if source.is_file():
            return extract_submission(source, root, allowed_extensions, max_total_bytes)
        if not source.is_dir() or not (source / 'agent.yaml').is_file():
            raise ValueError('Submission directory must directly contain agent.yaml; '
                             'if files are inside submission/, select that subdirectory')
        if root.resolve() == source.resolve() or source.resolve() in root.resolve().parents:
            raise ValueError('Submission working directory must be outside the input directory')
        if root.exists() and (root.is_symlink() or not root.is_dir() or any(root.iterdir())):
            raise ValueError('Submission staging requires a new or empty directory')
        files = []
        for path in sorted(source.rglob('*')):
            relative = path.relative_to(source).as_posix()
            if path.is_symlink() or '\\' in relative or ':' in relative:
                raise ValueError(f'Unsafe submission member: {relative}')
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError(f'Unsupported submission member: {relative}')
            if path.suffix.lower() not in allowed_extensions:
                raise ValueError(f'Disallowed file extension: {relative}; '
                                 'preserve attribution as LICENSE.txt / NOTICE.txt')
            files.append(path)
        if sum(path.stat().st_size for path in files) > max_total_bytes:
            raise ValueError('Submission exceeds the unpacked size limit')
        root.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for path in files:
            relative = path.relative_to(source)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            hashes[relative.as_posix()] = sha256_file(target)
        return hashes
    ''', "input_helpers")
    add("code", r'''
    from email.parser import BytesParser
    from pathlib import Path
    import zipfile
    from packaging.requirements import Requirement
    from packaging.utils import parse_wheel_filename

    def plan_runtime_wheels(wheel_paths, supported_tags, installed_versions):
        selected, normalized_names, wheel_versions, candidates = {}, {}, {}, {}
        for wheel in sorted(map(Path, wheel_paths)):
            if 'cutlass' in wheel.name.lower():
                continue
            name = wheel.name.replace('cu128', '+cu128') if 'cu128' in wheel.name and '+' not in wheel.name else wheel.name
            package, wheel_version, _, tags = parse_wheel_filename(name)
            candidates.setdefault(package, []).append(wheel.name)
            if not set(supported_tags).intersection(tags):
                continue
            if package in selected:
                raise ValueError(f'Multiple compatible wheels for {package}; use one fixed wheelhouse version')
            selected[package], normalized_names[package] = wheel, name
            wheel_versions[package] = str(wheel_version)
        incompatible = {key: names for key, names in candidates.items() if key not in selected}
        if incompatible:
            raise ValueError(f'Wheelhouse Python/ABI mismatch: {incompatible}. '
                             'Use the external kernel-metadata.json bundle to pin the Python 3.12 GPU image '
                             '(see README); restarting this Python 3.13 image will not change its ABI.')
        missing = {'vllm', 'swegemma', 'adk-submission'} - set(selected)
        if missing:
            raise ValueError(f'Wheelhouse is missing runtime packages: {missing}')
        torch_source = 'wheel' if 'torch' in selected else 'preinstalled'
        torch_version = wheel_versions.get('torch', installed_versions.get('torch'))
        if not torch_version:
            raise ValueError('No torch wheel and no preinstalled torch distribution; '
                             'use the matching Kaggle GPU environment (image 31430)')
        with zipfile.ZipFile(selected['vllm']) as archive:
            entries = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
            if len(entries) != 1:
                raise ValueError('Expected one METADATA file inside the selected vLLM wheel')
            metadata = BytesParser().parsebytes(archive.read(entries[0]))
        torch_requirements = []
        for value in metadata.get_all('Requires-Dist', []):
            requirement = Requirement(value)
            if requirement.name.lower() == 'torch' and (
                    requirement.marker is None or requirement.marker.evaluate()):
                torch_requirements.append(value)
                if not requirement.specifier.contains(torch_version):
                    raise ValueError(f'vLLM requires {value}, but {torch_source} torch is {torch_version}; '
                                     'use the matching Kaggle GPU environment (image 31430)')
        if not torch_requirements:
            raise ValueError('Selected vLLM wheel does not declare a torch dependency')
        return {'selected': selected, 'normalized_names': normalized_names,
                'torch_source': torch_source, 'torch_version': torch_version,
                'torch_requirements': torch_requirements}
    ''', "wheelhouse_helpers")
    add("markdown", """
    ## 1. 安装官方离线依赖

    每次新会话安装一次。依赖安装失败时查看 `wheelhouse_install.log`。
    若已经导入过 torch / transformers 等包，请重启会话再运行，避免内存中的旧版本混用。
    安装前检查 Python ABI 及预装 torch，诊断保存在 `runtime_preflight.json`；
    官方 wheelhouse 不必包含 torch wheel，不会静默跳过不兼容的依赖。
    """)
    add("code", r'''
    import glob
    import importlib
    import json
    import os
    import subprocess
    import sys
    from datetime import datetime, timezone
    from importlib.metadata import version, PackageNotFoundError
    from packaging.tags import sys_tags

    if any(name in sys.modules for name in ('torch', 'transformers', 'adk_submission', 'swegemma')):
        raise RuntimeError('Restart the session before reinstalling the official runtime')
    RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    WORKING_DIR = Path('/kaggle/working') / ('submission_inference_' + RUN_ID)
    WORKING_DIR.mkdir(parents=True, exist_ok=False)
    print('Run outputs:', WORKING_DIR)
    for key, value in {
        'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'TRANSFORMERS_NO_TF': '1',
        'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_NO_USAGE_STATS': '1',
        'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1',
        'VLLM_ENGINE_READY_TIMEOUT_S': '1200', 'OTEL_SDK_DISABLED': 'true',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    }.items():
        os.environ[key] = value
    WHEELHOUSE_DIR = choose_input(WHEELHOUSE_PATH,
        Path('/kaggle/input').rglob('gemma-4-developer-agent-wheelhouse'), 'WHEELHOUSE_PATH')
    wheel_paths = sorted(WHEELHOUSE_DIR.glob('*.whl'))
    try:
        installed_versions = {'torch': version('torch')}
    except PackageNotFoundError:
        installed_versions = {}
    supported = set(sys_tags())
    runtime_preflight = {
        'python': sys.version, 'executable': sys.executable,
        'requested_docker_image_version_id': 31430,
        'docker_image': os.environ.get('KAGGLE_DOCKER_IMAGE'),
        'wheelhouse': str(WHEELHOUSE_DIR), 'wheels': [p.name for p in wheel_paths],
        'installed_versions': installed_versions, 'status': 'checking',
    }
    preflight_path = WORKING_DIR / 'runtime_preflight.json'
    try:
        runtime_plan = plan_runtime_wheels(wheel_paths, supported, installed_versions)
        runtime_preflight.update(status='passed', torch_source=runtime_plan['torch_source'],
            torch_version=runtime_plan['torch_version'], torch_requirements=runtime_plan['torch_requirements'])
    except Exception as exc:
        runtime_preflight.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        print(json.dumps(runtime_preflight, indent=2))
        raise
    finally:
        preflight_path.write_text(json.dumps(runtime_preflight, indent=2), encoding='utf-8')
    print('Python:', sys.version.split()[0], '| torch:', runtime_plan['torch_version'],
          '(' + runtime_plan['torch_source'] + ')')
    for pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                    '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
        for hook in glob.glob(pattern):
            Path(hook).unlink(missing_ok=True)
    wheel_links = Path('/tmp') / ('e05-inference-wheels-' + RUN_ID)
    wheel_links.mkdir()
    selected = {}
    for package, wheel in runtime_plan['selected'].items():
        target = wheel_links / runtime_plan['normalized_names'][package]
        target.symlink_to(wheel)
        selected[package] = target
    print(f'Installing {len(selected)} compatible wheels from {WHEELHOUSE_DIR}')
    install_log = WORKING_DIR / 'wheelhouse_install.log'
    with install_log.open('w', encoding='utf-8') as stream:
        completed = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
            '--no-deps', '--force-reinstall', *map(str, selected.values())],
            stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        print(install_log.read_text(encoding='utf-8', errors='replace')[-12000:])
        raise RuntimeError(f'Offline installation failed; see {install_log}')
    importlib.invalidate_caches()
    ENVIRONMENT = {
        'python': sys.version, 'wheelhouse': str(WHEELHOUSE_DIR),
        'runtime_preflight': runtime_preflight,
        'versions': {name: version(name) for name in
                     ('torch', 'transformers', 'vllm', 'swegemma', 'adk-submission', 'google-adk', 'litellm')},
        'wheels': [{'name': p.name, 'sha256': sha256_file(p)} for p in selected.values()],
    }
    (WORKING_DIR / 'environment.json').write_text(json.dumps(ENVIRONMENT, indent=2), encoding='utf-8')
    print(json.dumps(ENVIRONMENT['versions'], indent=2))
    ''', "install")
    add("markdown", """
    ## 2. 原样读取 ZIP / 目录、官方校验、选择任务（CPU）

    ZIP 原样解包；目录原样复制到工作区，不改动 `/kaggle/input`。若出现
    `Disallowed file extension: .../LICENSE`，先在本地将该成员
    改名为 `LICENSE.txt` 并更新 Dataset。本格不会替你改写输入。
    """)
    add("code", r'''
    import traceback
    import yaml
    from adk_submission import validate_directory, discover_adapters
    from adk_submission.schema import SandboxedAgentConfig
    from adk_submission.yaml_loader import load_yaml
    from swegemma.config import (build_submission_limits, ALLOWED_ADAPTER_EXTENSIONS,
                                ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES)
    from swegemma.models import load_tasks

    try:
        DATA_DIR = choose_input(COMPETITION_DIR,
            [p.parent for p in Path('/kaggle/input').rglob('tasks.jsonl')
             if (p.parent / 'snapshots').is_dir() and (p.parent / 'wheels').is_dir()], 'COMPETITION_DIR')
        for name in ('snapshots', 'graphs', 'embeddings', 'wheels'):
            if not (DATA_DIR / name).is_dir():
                raise FileNotFoundError(f'Missing competition input: {DATA_DIR / name}')
        SUBMISSION_SOURCE = find_submission_input(SUBMISSION_ZIP, Path('/kaggle/input'))
        INPUT_ZIP = SUBMISSION_SOURCE if SUBMISSION_SOURCE.is_file() else None
        AGENT_DIR = WORKING_DIR / 'submission'
        payload_sha256 = stage_submission(SUBMISSION_SOURCE, AGENT_DIR,
            ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES)
        limits, gen_constraints = build_submission_limits()
        layout = validate_directory(AGENT_DIR, limits=limits)
        root_effective = load_yaml(layout.config_path, layout.root_dir, limits=limits)
        root_agent = SandboxedAgentConfig.model_validate(root_effective).root
        gen_constraints.validate_config(
            root_agent.generate_content_config.model_dump(exclude_none=True), root_agent.name)
        TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
        if root_effective.get('model') != TARGET_MODEL_NAME:
            raise ValueError(f'Root model must be {TARGET_MODEL_NAME}')
        adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
        adapter_names = list(adapters.adapters)
        root_adapter = root_effective.get('adapter')
        if root_adapter and root_adapter not in adapters.adapters:
            raise ValueError(f'Declared adapter {root_adapter} was not discovered')
        MODEL_PATH = choose_input(SERVING_MODEL_PATH,
            [p.parent for p in Path('/kaggle/input').rglob('config.json')
             if TARGET_MODEL_NAME in p.as_posix().lower()], 'SERVING_MODEL_PATH')
        if not (MODEL_PATH / 'config.json').is_file():
            raise FileNotFoundError(f'Missing model config at {MODEL_PATH}')
        EVAL_CONFIG_PATH = AGENT_DIR / 'eval_config.yaml'
        eval_effective = yaml.safe_load(EVAL_CONFIG_PATH.read_text(encoding='utf-8'))['evaluation']
        for key in ('timeout_seconds', 'max_tool_calls', 'max_time_minutes', 'max_turns'):
            if key not in eval_effective or eval_effective[key] <= 0:
                raise ValueError(f'Missing/invalid submission evaluation budget: {key}')
        sampling_effective = root_effective.get('generate_content_config', {})
        expected_tools = {t for t in root_effective.get('tools', []) if isinstance(t, str)}
        SELECTED_TASK_IDS = select_task_ids(TASK_IDS, TASK_COUNT)
        TASKS_PATH = DATA_DIR / 'tasks.jsonl'
        tasks_by_id = {task.instance_id: task for task in load_tasks(TASKS_PATH)}
        missing = [task_id for task_id in SELECTED_TASK_IDS if task_id not in tasks_by_id]
        if missing:
            raise ValueError(f'Selected task IDs are missing: {missing}')
        SAMPLE_TASKS = [tasks_by_id[task_id] for task_id in SELECTED_TASK_IDS]
        GRAPH_DIR, EMBEDDINGS_DIR = str(DATA_DIR / 'graphs'), str(DATA_DIR / 'embeddings')
        INPUT_MANIFEST = {
            'submission_source': str(SUBMISSION_SOURCE),
            'submission_input_type': 'zip' if INPUT_ZIP is not None else 'directory',
            'submission_zip': str(INPUT_ZIP) if INPUT_ZIP is not None else None,
            'submission_sha256': sha256_file(INPUT_ZIP) if INPUT_ZIP is not None else None,
            'payload_sha256': payload_sha256, 'selected_task_ids': SELECTED_TASK_IDS,
            'evaluation': eval_effective, 'sampling': sampling_effective,
            'model': str(MODEL_PATH), 'data': str(DATA_DIR), 'root_adapter': root_adapter,
            'adapters': adapter_names,
            'adapter_configs': {p.parent.name: json.loads(p.read_text(encoding='utf-8'))
                                for p in (AGENT_DIR / 'adapters').glob('*/adapter_config.json')},
            'instructions_sha256': hashlib.sha256(str(root_effective.get('instruction', '')).encode('utf-8')).hexdigest(),
            'prompt_rewritten': False, 'runtime_parser_patch': False,
        }
        (WORKING_DIR / 'input_manifest.json').write_text(
            json.dumps(INPUT_MANIFEST, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(INPUT_MANIFEST, ensure_ascii=False, indent=2))
    except Exception:
        (WORKING_DIR / 'preflight_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    ''', "prepare_submission")
    add("markdown", """
    ## 3. 官方服务启动：量化基座 + 实际 adapter

    必须为 4×L4；不回退到 CPU 或其它模型。保留官方 wrapper 捕获的启动输出和异常。
    如失败，请下载 `server_startup.log` 和 `vllm.log`；无需继续跑任务。
    """)
    add("code", r'''
    import contextlib
    import logging
    import litellm
    import torch
    from adk_submission import VllmConfig, VllmServer

    litellm.drop_params = True
    INFERENCE_API_KEY = 'EMPTY'
    if globals().get('server_instance') is not None:
        raise RuntimeError('Stop the existing server with the final cell before starting again')
    server_instance = None
    SERVING_VERIFIED = False
    SERVER_LOG_HANDLER = None

    def preserve_server_log():
        if server_instance is not None:
            source = Path(server_instance.log_path)
            if source.is_file():
                with contextlib.suppress(OSError):
                    shutil.copyfile(source, WORKING_DIR / 'vllm.log')

    try:
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if len(gpu_names) != 4 or any('L4' not in name for name in gpu_names):
            raise RuntimeError(f'Select GPU L4 x4; detected {gpu_names}')
        vllm_cfg = VllmConfig(
            model=str(MODEL_PATH), port=8000, host='127.0.0.1',
            tool_call_parser='gemma4', reasoning_parser='gemma4',
            max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.80,
            enable_auto_tool_choice=True, enable_lora=bool(adapters.adapters),
            max_loras=8, max_lora_rank=128, tensor_parallel_size=4, startup_timeout=60*20,
        )
        SERVER_LOG_HANDLER = logging.FileHandler(WORKING_DIR / 'server_startup.log', encoding='utf-8')
        SERVER_LOG_HANDLER.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
        logging.getLogger().addHandler(SERVER_LOG_HANDLER)
        server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
        with (WORKING_DIR / 'server_startup.log').open('a', encoding='utf-8') as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                server_instance.start()
        preserve_server_log()
        models = server_instance.create_model_registry(
            aliases=[TARGET_MODEL_NAME], model_prefix='openai/', api_key=INFERENCE_API_KEY)
        server_report = {'status': 'started', 'gpus': gpu_names, 'tp': 4,
                         'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                         'base_url': server_instance.base_url, 'adapters': adapter_names}
        (WORKING_DIR / 'server_startup.json').write_text(json.dumps(server_report, indent=2), encoding='utf-8')
        print(json.dumps(server_report, indent=2))
    except Exception as exc:
        with (WORKING_DIR / 'server_startup.log').open('a', encoding='utf-8') as stream:
            stream.write('\n' + traceback.format_exc())
        output = getattr(exc, 'output', None)
        if output:
            (WORKING_DIR / 'vllm.log').write_text(output, encoding='utf-8')
        else:
            preserve_server_log()
        if server_instance is not None:
            server_instance.stop()
            server_instance = None
        print('Startup failed. Download:', WORKING_DIR / 'server_startup.log')
        raise
    ''', "start_server")
    add("markdown", """
    ## 4. 短推理检查

    对每个发现的 adapter 发出短请求，根 agent 有 adapter 时显式请求其名称。
    此请求仅检查实际加载/生成；不是 agent 提示词，也不修改提交配置或其采样参数。
    """)
    add("code", r'''
    import urllib.error
    import urllib.request

    SERVING_VERIFIED = False

    def request_json(path, body=None):
        base = server_instance.base_url.rstrip('/').removesuffix('/v1')
        encoded = None if body is None else json.dumps(body).encode('utf-8')
        request = urllib.request.Request(base + path, data=encoded,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode("utf-8", errors="replace")}') from exc
        if 'error' in result:
            raise RuntimeError(str(result['error']))
        return result

    try:
        listed = request_json('/v1/models')
        served_ids = [row['id'] for row in listed['data']]
        probes = adapter_names or [next(name for name in served_ids if name not in adapters.adapters)]
        probe_results = {}
        for model_id in probes:
            if model_id not in served_ids:
                raise ValueError(f'Adapter {model_id!r} not listed by server: {served_ids}')
            body = {'model': model_id, 'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
                    'temperature': 0, 'max_tokens': 32,
                    'chat_template_kwargs': {'enable_thinking': False}}
            result = request_json('/v1/chat/completions', body)
            if not result.get('choices'):
                raise RuntimeError(f'Empty choices for {model_id}: {result}')
            probe_results[model_id] = {'request': body, 'response': result}
        (WORKING_DIR / 'serving_probe.json').write_text(
            json.dumps({'models': listed, 'probes': probe_results}, ensure_ascii=False, indent=2), encoding='utf-8')
        SERVING_VERIFIED = True
        print('Actual generation passed for:', probes)
    except Exception:
        (WORKING_DIR / 'serving_probe_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    ''', "serving_probe")
    add("markdown", """
    ## 5. 所选任务推理及官方 Phase 2 验证

    保留参考 Notebook 的任务日志、ATIF、测试输出与补丁收集流程。
    每题调用官方 Evaluator；不向 agent 提供参考补丁，也不修补题目的依赖环境。
    测试依赖错误需查看日志，不能据此认定 LoRA 更差。所有输出位于本次独立目录。
    """)
    source = "".join(reference["cells"][12]["source"])
    helpers = source.split("timeout_seconds = int(eval_effective")[0]
    helpers = helpers.replace("'producer':'v2_control_notebook'", "'producer':'submission_fixed_task_notebook'")
    evaluation_tail = source[source.index("limits, gen_constraints = build_submission_limits()", source.index("timeout_seconds = int(eval_effective")):]
    evaluation_setup = r'''
    if not globals().get('SERVING_VERIFIED'):
        raise RuntimeError('Run the actual generation probe successfully before evaluating tasks')
    BEHAVIOR_POLICY_VERSION = 'existing-submission-fixed-tasks'
    timeout_seconds = int(eval_effective['timeout_seconds'])
    max_tool_calls = int(eval_effective['max_tool_calls'])
    max_time_minutes = float(eval_effective['max_time_minutes'])
    max_turns = int(eval_effective['max_turns'])
    effective_config = {
        'experiment': BEHAVIOR_POLICY_VERSION, 'input_manifest': INPUT_MANIFEST,
        'sandbox': 'subprocess', 'sampling': sampling_effective,
        'evaluation': eval_effective, 'selected_task_ids': SELECTED_TASK_IDS,
        'adapter_manifest': adapter_names, 'prompt_rewritten': False,
        'local_vllm_reasoning_patch': False,
        'context_compaction': {'token_threshold': 14336, 'event_retention_size': 5},
        'task_success_definition': 'resolved is boolean True AND verification_result is passed',
        'verification_environment': 'official public data subprocess; no dependency repairs applied',
    }
    results_dir = WORKING_DIR / 'results'
    task_log_dir = WORKING_DIR / 'agent_logs'
    results_dir.mkdir(exist_ok=False)
    task_log_dir.mkdir(exist_ok=False)
    for name in ('traces', 'logs', 'test_outputs', 'patches'):
        (results_dir / name).mkdir()
    '''
    add("code", helpers + "\n" + textwrap.dedent(evaluation_setup) + "\n" + evaluation_tail, "evaluation")
    add("markdown", """
    ## 6. 停止服务并导出日志

    前面失败或被手动中断后，也可以单独运行本格释放本 Notebook 创建的服务并导出日志。
    日志 ZIP 排除解压的输入副本（包括 LoRA 权重），保留清单用于比对输入。
    """)
    add("code", r'''
    try:
        if globals().get('server_instance') is not None:
            try:
                preserve_server_log()
            finally:
                server_instance.stop()
    finally:
        server_instance = None
        SERVING_VERIFIED = False
        if globals().get('SERVER_LOG_HANDLER') is not None:
            logging.getLogger().removeHandler(SERVER_LOG_HANDLER)
            SERVER_LOG_HANDLER.close()
            SERVER_LOG_HANDLER = None
        if globals().get('WORKING_DIR') is not None:
            # Verify the original payload still matches; retain logs even on mismatch.
            if globals().get('INPUT_MANIFEST') is not None:
                actual = {p.relative_to(AGENT_DIR).as_posix(): sha256_file(p)
                          for p in AGENT_DIR.rglob('*') if p.is_file()}
                unchanged = actual == INPUT_MANIFEST['payload_sha256']
                (WORKING_DIR / 'payload_integrity.json').write_text(
                    json.dumps({'unchanged': unchanged, 'actual_sha256': actual}, indent=2), encoding='utf-8')
                print('Input payload unchanged:', unchanged)
            archive_path = Path('/kaggle/working') / (WORKING_DIR.name + '_logs.zip')
            with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(WORKING_DIR.rglob('*')):
                    relative = path.relative_to(WORKING_DIR)
                    if path.is_file() and relative.parts[0] != 'submission':
                        archive.write(path, relative.as_posix())
            from IPython.display import FileLink, display
            print('Outputs:', WORKING_DIR)
            display(FileLink(str(archive_path.relative_to('/kaggle/working'))))
    ''', "cleanup")

    metadata = json.loads(json.dumps(reference["metadata"]))
    metadata["kaggle"]["dataSources"] = [
        {"sourceType": "competition", "sourceId": 149921},
        {"sourceType": "datasetVersion", "sourceId": 20645374},
        {"sourceType": "modelInstanceVersion", "sourceId": 897258},
    ]
    metadata["kaggle"]["dockerImageVersionId"] = 31430
    metadata["kaggle"]["isGpuEnabled"] = True
    metadata["reference_notebook"] = {"path": REFERENCE.name,
                                      "sha256": hashlib.sha256(reference_bytes).hexdigest()}
    notebook = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output


def build_kaggle_bundle(output_folder):
    output_folder = Path(output_folder)
    code_file = "e05-submission-fixed-task-inference.ipynb"
    build_notebook(output_folder / code_file)
    metadata = {
        "id": "shenjiancong/e05-fixed-task-lora-py312",
        "title": "E05 Fixed Task LoRA Py312",
        "code_file": code_file,
        "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": False,
        "machine_shape": "NvidiaL4",
        "docker_image": GPU_DOCKER_IMAGE,
        "docker_image_pinning_type": "original",
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                            "shenjiancong/single-agent-0-17-lora"],
        "competition_sources": ["gemma-4-developer-agent"],
        "model_sources": ["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"],
        "kernel_sources": [],
    }
    (output_folder / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output_folder


if __name__ == "__main__":
    print(build_notebook(ROOT / "notebook/e05-submission-fixed-task-inference.ipynb"))
    print(build_kaggle_bundle(ROOT / "notebook/e05-submission-fixed-task-inference-kaggle"))

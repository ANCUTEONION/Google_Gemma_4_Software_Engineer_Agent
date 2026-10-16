"""Python extraction of notebook cell 10; see parent README for required runtime globals."""
import asyncio
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import pandas as pd
import sys
import time
import traceback
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator


def run_sync(coro_or_fn, *args, **kwargs):
    """Run an async coroutine synchronously inside a notebook event loop."""
    fn = (lambda: coro_or_fn(*args, **kwargs)) if callable(coro_or_fn) else (lambda: coro_or_fn)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(fn())).result()
    return asyncio.run(fn())


class TeeTextIO:
    """Write task output to both the notebook and a persistent log file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name):
        return getattr(self.streams[0], name)


class TaskLogCapture(logging.Handler):
    """Capture agent-runner warnings so timeout status can be recorded per task."""
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _json_safe(value):
    """Convert result metadata to a compact JSON-safe representation."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value[:20]]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in list(value.items())[:50]}
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if hasattr(value, 'model_dump'):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            pass
    return repr(value)


def _result_metadata(result):
    """Expose result fields without dumping a potentially huge patch or trace."""
    if result is None:
        return {}
    if isinstance(result, dict):
        data = dict(result)
    elif hasattr(result, 'model_dump'):
        try:
            data = result.model_dump()
        except Exception:
            data = {}
    elif hasattr(result, '__dict__'):
        data = dict(vars(result))
    else:
        data = {}
    data.pop('agent_patch', None)
    if 'patch' in data and isinstance(data['patch'], str):
        data['patch'] = f'<omitted patch: {len(data["patch"])} chars>'
    return _json_safe(data)


def _result_value(result, name, default=None):
    if result is None:
        return default
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _detach_logging(root_logger, special_loggers, handler, original_level):
    """Detach handlers before their stream is closed; safe to call once."""
    if handler is not None:
        root_logger.removeHandler(handler)
        for logger in special_loggers:
            logger.removeHandler(handler)
        handler.flush()
        handler.close()
    root_logger.setLevel(original_level)


# Read and print the effective evaluation settings from the writable submission copy.
eval_config_file = AGENT_DIR / 'eval_config.yaml'
raw_eval_cfg = yaml.safe_load(eval_config_file.read_text(encoding='utf-8'))
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 300))
max_tool_calls = int(eval_section.get('max_tool_calls', 100))
max_time_minutes = float(eval_section.get('max_time_minutes', 60.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else None

TASK_COUNT = min(10, len(tasks))

effective_config = {
    'eval_config_path': str(eval_config_file),
    'sandbox': 'subprocess',
    'timeout_seconds': timeout_seconds,
    'max_tool_calls': max_tool_calls,
    'max_time_minutes': max_time_minutes,
    'max_turns': max_turns,
    'selected_task_count': TASK_COUNT,
    'phase2': 'Evaluator.evaluate_task -> harness verification/test_patch',
}
print('Effective evaluation configuration:')
print(json.dumps(effective_config, ensure_ascii=False, indent=2))

# Batch run: evaluate the first ten tasks while keeping the per-task budget unchanged.
print(f'Selected task count: {TASK_COUNT}')
SAMPLE_TASKS = tasks[:TASK_COUNT]
limits, gen_constraints = build_submission_limits()

# Configure the official evaluator. Its task lifecycle includes Phase 1 agent execution
# followed by Phase 2 patch/test_patch verification in a fresh verification sandbox.
eval_config = EvalConfig(
    tasks_path=TASKS_PATH,
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=WORKING_DIR / 'results',
    submission_dir=AGENT_DIR,
    models=models,
    sandbox='subprocess',
    timeout_seconds=timeout_seconds,
    max_time_minutes=max_time_minutes,
    max_tool_calls=max_tool_calls,
    max_turns=max_turns,
    limits=limits,
    generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,
        overlap_size=2,
        token_threshold=14336,
        event_retention_size=5,
    ),
    graph_dir=GRAPH_DIR,
    embeddings_dir=EMBEDDINGS_DIR,
    wheels_dir=DATA_DIR / 'wheels',
    verbose=False,
)

evaluator = Evaluator(eval_config)
predictions = []
task_logs = []
task_log_path = WORKING_DIR / 'task_metrics.jsonl'
task_log_path.write_text('', encoding='utf-8')
task_log_dir = WORKING_DIR / 'agent_logs'
task_log_dir.mkdir(parents=True, exist_ok=True)
results_dir = WORKING_DIR / 'results'
# Do not reuse an empty/stale test_outputs file from an earlier notebook run.
if results_dir.exists():
    shutil.rmtree(results_dir)
results_dir.mkdir(parents=True, exist_ok=True)
agent_runner_logger = logging.getLogger('swegemma.harness.agent_runner')

for idx, task in enumerate(SAMPLE_TASKS, start=1):
    started_at = time.perf_counter()
    task_log_path_for_task = task_log_dir / f'{task.instance_id}.log'
    log_capture = TaskLogCapture()
    result = None
    error_text = None
    root_logger = logging.getLogger()
    original_root_level = root_logger.level
    task_file_handler = None
    special_loggers = []
    agent_runner_logger.addHandler(log_capture)

    # Phase 1 and the evaluator's Phase 2 are both captured in the same task log.
    with task_log_path_for_task.open('w', encoding='utf-8', buffering=1) as log_file:
        task_file_handler = logging.StreamHandler(log_file)
        task_file_handler.setLevel(logging.DEBUG)
        task_file_handler.setFormatter(logging.Formatter(
            '%(asctime)s %(levelname)s %(name)s: %(message)s'
        ))
        try:
            root_logger.addHandler(task_file_handler)
            root_logger.setLevel(logging.DEBUG)
            for logger_name in ('google.adk', 'google.genai', 'swegemma'):
                named_logger = logging.getLogger(logger_name)
                if not named_logger.propagate:
                    named_logger.addHandler(task_file_handler)
                    special_loggers.append(named_logger)

            tee_stdout = TeeTextIO(sys.stdout, log_file)
            tee_stderr = TeeTextIO(sys.stderr, log_file)
            with contextlib.redirect_stdout(tee_stdout), contextlib.redirect_stderr(tee_stderr):
                print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
                print('Phase 1 agent transcript and Phase 2 verification diagnostics are being captured.')
                result = run_sync(
                    evaluator.evaluate_task,
                    task=task,
                    task_index=idx,
                    total_tasks=len(SAMPLE_TASKS),
                )
                print('\nEvaluator result metadata:')
                print(json.dumps(_result_metadata(result), ensure_ascii=False, indent=2))
        except Exception as exc:
            error_text = f'{type(exc).__name__}: {exc}'
            log_file.write('\nUnhandled evaluation exception:\n')
            log_file.write(traceback.format_exc())
        finally:
            # Critical: detach and flush before the with-block closes log_file.
            _detach_logging(root_logger, special_loggers, task_file_handler, original_root_level)

    agent_runner_logger.removeHandler(log_capture)

    # Preserve every relevant harness artifact, including task_results.jsonl and
    # summary.json. The test_outputs file is copied even when it is zero bytes so
    # an absent/empty Phase 2 result is visible instead of silently disappearing.
    result_artifacts = []
    artifact_candidates = sorted(results_dir.rglob('*')) if results_dir.exists() else []
    for artifact in artifact_candidates:
        if not artifact.is_file():
            continue
        relative = artifact.relative_to(results_dir)
        name = artifact.name
        is_task_artifact = task.instance_id in name
        is_run_summary = name in {'summary.json', 'task_results.jsonl'}
        is_supported = artifact.suffix.lower() in {'.log', '.json', '.jsonl', '.patch', '.txt'}
        if is_supported and (is_task_artifact or is_run_summary):
            result_artifacts.append(artifact)

    with task_log_path_for_task.open('a', encoding='utf-8') as log_file:
        log_file.write('\n===== Harness artifacts =====\n')
        if not result_artifacts:
            log_file.write('[No results artifacts were created. Phase 2 may not have started.]\n')
        for artifact in result_artifacts:
            relative = artifact.relative_to(results_dir)
            size = artifact.stat().st_size
            log_file.write(f'\n===== {relative} ({size} bytes) =====\n')
            if size == 0:
                log_file.write('[EMPTY FILE]\n')
            else:
                try:
                    log_file.write(artifact.read_text(encoding='utf-8', errors='replace'))
                    log_file.write('\n')
                except OSError as exc:
                    log_file.write(f'[Could not read artifact: {exc}]\n')

    # Prefer verification fields returned by the evaluator; also inspect a nested
    # verification/test result object used by some harness versions.
    verification_obj = _result_value(result, 'verification', None) or _result_value(result, 'test_result', None)
    test_exit_code = _result_value(result, 'test_exit_code', None)
    resolved = _result_value(result, 'resolved', None)
    if test_exit_code is None and verification_obj is not None:
        test_exit_code = _result_value(verification_obj, 'exit_code', None)
    if resolved is None and verification_obj is not None:
        resolved = _result_value(verification_obj, 'resolved', None)

    verification_started = test_exit_code is not None or resolved is not None
    if test_exit_code is None:
        verification_result = 'unknown'
    elif test_exit_code == -1:
        verification_result = 'not_started'
    elif test_exit_code == 0 and resolved is not False:
        verification_result = 'passed'
    else:
        verification_result = 'failed'

    patch = (_result_value(result, 'agent_patch', '') or '') if result is not None else ''
    timeout_messages = [m for m in log_capture.messages if 'timed out' in m.lower()]
    timed_out = bool(timeout_messages) or (error_text is not None and 'timeout' in error_text.lower())
    record = {
        'task_id': task.instance_id,
        'total_elapsed_seconds': round(time.perf_counter() - started_at, 1),
        'evaluator_duration_seconds': _result_value(result, 'duration_seconds', None),
        'patch_empty': not bool(patch.strip()),
        'timed_out': timed_out,
        'tool_calls': _result_value(result, 'tool_calls', None),
        'phase2_requested': True,
        'verification_started': verification_started,
        'verification_result': verification_result,
        'test_exit_code': test_exit_code,
        'resolved': resolved,
        'error': error_text,
        'results_dir': str(results_dir),
        'captured_harness_artifacts': [str(path) for path in result_artifacts],
    }
    task_logs.append(record)
    with task_log_path.open('a', encoding='utf-8') as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + '\n')
    with task_log_path_for_task.open('a', encoding='utf-8') as log_file:
        log_file.write('\n===== Final task metrics =====\n')
        log_file.write(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(record, ensure_ascii=False, indent=2))

    predictions.append({'id': task.instance_id, 'prediction': patch})

submission_df = pd.DataFrame(predictions, columns=['id', 'prediction'])
task_log_df = pd.DataFrame(task_logs)
print(f'Per-task metrics saved to: {task_log_path}')
print(f'Detailed task logs saved under: {task_log_dir}')
for task in SAMPLE_TASKS:
    print(f"Task log: {task_log_dir / (task.instance_id + '.log')}")
print(task_log_df.to_string(index=False))
print(submission_df.to_string(index=False))
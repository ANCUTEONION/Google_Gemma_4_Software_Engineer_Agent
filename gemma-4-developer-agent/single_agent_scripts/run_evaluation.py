"""Run Phase 1 inference and Phase 2 verification for ten tasks."""
import asyncio
import collections
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import re
import shlex
import shutil
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator


PHASES = ('EXPLORE', 'EDIT', 'COMPILE', 'TEST', 'REVIEW')
SUPPORTED_ARTIFACT_SUFFIXES = {'.log', '.json', '.jsonl', '.patch', '.txt'}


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


class TaskLogCapture(logging.Handler):
    """Capture runner warnings without echoing the full transcript to the notebook."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _json_safe(value):
    """Convert result metadata to a compact JSON-safe representation."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in list(value)[:20]]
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


def _result_value(result, name, default=None):
    if result is None:
        return default
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _nested_result_value(result, name, default=None):
    value = _result_value(result, name, None)
    if value is not None:
        return value
    for parent_name in ('verification', 'test_result', 'metadata'):
        parent = _result_value(result, parent_name, None)
        value = _result_value(parent, name, None)
        if value is not None:
            return value
    return default


def _detach_logging(root_logger, logging_targets, handler, original_level, original_handlers):
    """Restore the pre-task logger handlers after closing the task transcript."""
    if handler is not None:
        handler.flush()
        handler.close()
    for logger in logging_targets:
        for active_handler in list(logger.handlers):
            logger.removeHandler(active_handler)
        for saved_handler in original_handlers[logger]:
            logger.addHandler(saved_handler)
    root_logger.setLevel(original_level)


def _task_text(task):
    parts = []
    for name in ('problem_statement', 'hints_text', 'repo'):
        value = getattr(task, name, '') or ''
        if value:
            parts.append(str(value))
    return '\n'.join(parts)


def _complexity_score(task):
    """Score task complexity from the task text only; never use the gold patch."""
    text = _task_text(task)
    lowered = text.lower()
    paths = sorted(set(re.findall(r'(?<![\w./-])(?:[\w.-]+/)*[\w.-]+\.(?:py|pyi|yaml|yml|toml|md)', text)))
    symbols = sorted(set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+', text)))
    reasons = []
    score = 0

    if not paths:
        score += 1
        reasons.append('no_explicit_target_file')
    if len(paths) >= 2 or any(token in lowered for token in ('multiple files', 'across', 'propagate', 'nested route')):
        score += 1
        reasons.append('multi_file_or_cross_layer')
    if any(token in lowered for token in (
        'api', 'public', 'backward compatible', 'compatibility', 'router', 'response model',
        'constructor', 'cli', 'configuration', 'deprecate', 'parameter',
    )):
        score += 1
        reasons.append('public_or_configuration_contract')
    if any(token in lowered for token in (
        'must', 'exactly', 'default', 'raise', 'exception', 'status code', 'warning',
        'content-type', 'root path', 'serialize', 'reject',
    )):
        score += 1
        reasons.append('precise_behavior_contract')
    if any(token in lowered for token in (
        'pull request', 'discussion', 'description', 'ai disclaimer', '<!--',
        'automate release', 'fix issue',
    )) or len(text) > 1500:
        score += 1
        reasons.append('ambiguous_or_template_heavy_description')

    score = min(score, 5)
    level = 'simple' if score <= 1 else ('medium' if score <= 3 else 'complex')
    return {
        'score': score,
        'level': level,
        'reasons': reasons,
        'target_files': paths[:20],
        'target_symbols': symbols[:20],
    }


def _new_state_ledger(task, task_index, complexity):
    return {
        'schema_version': 1,
        'task_id': task.instance_id,
        'task_index': task_index,
        'repo': getattr(task, 'repo', None),
        'gate_mode': 'prompt_plus_trace_audit',
        'hard_gate_runtime_interceptor_verified': False,
        'phase': 'EXPLORE',
        'complexity_score': complexity['score'],
        'complexity_level': complexity['level'],
        'complexity_reasons': complexity['reasons'],
        'target_files': complexity['target_files'],
        'target_symbols': complexity['target_symbols'],
        'behavior_contract': [],
        'evidence': [],
        'changed_files': [],
        'protected_paths_touched': [],
        'scratch_files_created': [],
        'scratch_files_deleted': [],
        'scratch_files_remaining': [],
        'dirty_python_files': [],
        'compiled_python_files': [],
        'compile_status': 'not_required',
        'compile_runs': [],
        'test_status': 'not_run',
        'test_runs': [],
        'last_tool_signature': None,
        'step0_search_observed': False,
        'step0_search_kind': None,
        'step0_used_repo_wide_fallback': False,
        'step0_search_step': None,
        'step0_search_command': None,
        'step0_before_first_edit': None,
        'step0_executed': False,
        'step0_scope': 'none',
        'step0_match_count': None,
        'step0_match_count_estimated': None,
        'step0_output_truncated': False,
        'step0_match_paths': [],
        'step0_relevance': 'unknown',
        'step0_match_too_broad': False,  # Latest reliable search; diagnostic only.
        'visible_test_paths_observed': [],
        'step0_valid': False,
        'step0_tests_search_ran': False,
        'step0_tests_search_empty': False,
        'step0_repo_wide_ran': False,
        'step0_fallback_justified': False,
        'baseline_test_run_seen': False,
        'baseline_test_run_before_edit': False,
        'post_edit_baseline_test_run_seen': False,
        'read_calls_by_file': {},
        'repeated_read_files': [],
        'signature_totals': {},
        'non_adjacent_repeated_call_count': 0,
        'non_adjacent_repeated_calls': [],
        'compaction_event_count': 0,
        'compaction_events': [],
        'compaction_seconds': 0.0,
        'per_step_prompt_tokens': [],
        'recovery_seconds_after_failure': 0.0,
        'failed_tool_responses': 0,
        'repeated_call_count': 0,
        'repeated_calls': [],
        'phase_transitions': [
            {'phase': 'EXPLORE', 'reason': 'task_started', 'tool': None}
        ],
        'review_evidence': False,
        'skill_loads': [],
        'no_test_reason': None,
        'run_command_stage_violations': [],
        'gate_violations': [],
        'submission_attempted': False,
        'all_tool_events': 0,
        'second_tool_name': None,
        'second_tool_is_step0_search': None,
        'third_tool_name': None,
        'third_tool_is_python_edit_verify': None,
        'bootstrap_violations': [],
        'compile_order_violations': [],
        'compile_order_violation_repeat_count': 0,
        'gate_violation_counts': {},
        'tool_calls_by_name': {},
        'failed_edit_calls': 0,
        'repeated_failed_edit_payloads': [],
        'tool_calls_used': 0,
        'remaining_tool_calls': None,
        'trace_path': None,
        'trace_steps': 0,
        'trace_elapsed_seconds': None,
        'final_phase': 'EXPLORE',
        'gate_status': 'not_evaluated',
    }


def _transition(ledger, phase, reason, tool=None):
    if phase not in PHASES or ledger['phase'] == phase:
        return False
    allowed_next = {
        'EXPLORE': {'EDIT', 'COMPILE', 'TEST', 'REVIEW'},
        'EDIT': {'COMPILE', 'TEST', 'REVIEW'},
        'COMPILE': {'EDIT', 'TEST', 'REVIEW'},
        'TEST': {'EDIT', 'REVIEW'},
        'REVIEW': {'EDIT'},
    }
    if phase not in allowed_next.get(ledger['phase'], set()):
        ledger['gate_violations'].append(
            f"invalid_phase_transition:{ledger['phase']}->{phase}"
        )
        return False
    ledger['phase'] = phase
    ledger['phase_transitions'].append({
        'phase': phase,
        'reason': reason,
        'tool': tool,
    })
    return True


def _normalize_command(command):
    return re.sub(r'\s+', ' ', str(command or '')).strip()


def _tool_signature(name, args):
    normalized_args = dict(args)
    if name == 'run_command':
        normalized_args['command'] = _normalize_command(normalized_args.get('command', ''))
    return f"{name}:{json.dumps(normalized_args, sort_keys=True, ensure_ascii=False)}"


def _parse_observation(step):
    """Extract the JSON payload from a trace step or a raw observation dict.

    Accepts both call shapes that exist in this codebase:
      * a full trace step, whose payload lives under ``observation``;
      * an already-unwrapped observation dict carrying a ``content`` string.

    The ``extra`` key must be stripped: real traces store
    ``{"content": "<json>", "extra": {...}}``, and returning the wrapper would hide
    ``stdout``/``exit_code`` from the audit.
    """
    if not isinstance(step, dict):
        return {}
    if isinstance(step.get('observation'), (dict, str)):
        observation = step['observation']
    elif isinstance(step.get('content'), (dict, str)):
        observation = step
    else:
        return {}
    content = observation.get('content', observation) if isinstance(observation, dict) else observation
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (TypeError, ValueError):
            return {'raw': content}
    return content if isinstance(content, dict) else {}


def _observation_ok(payload):
    if not isinstance(payload, dict):
        return None
    status = payload.get('status')
    exit_code = payload.get('exit_code')
    if status == 'ok' or exit_code == 0:
        return True
    if status == 'error' or (isinstance(exit_code, int) and exit_code != 0):
        return False
    return None


def _observation_exit_code(payload):
    if not isinstance(payload, dict):
        return None
    exit_code = payload.get('exit_code')
    if exit_code is not None:
        return exit_code
    details = payload.get('details')
    return details.get('exit_code') if isinstance(details, dict) else None


def _is_temp_python_script(command):
    """Standalone `python <scratch>.py` execution rather than pytest or py_compile.

    Such a run is read-only with respect to the repository, so it must not be
    treated as an out-of-phase or compile-blocking command.
    """
    normalized = _normalize_command(command).lower()
    match = re.match(r'^python(?:3)?\s+(?:-[A-Za-z]+\s+)*([^\s]+\.py)(?:\s|$)', normalized)
    if not match:
        return False
    script = match.group(1)
    if re.search(r'(^|/)(?:tmp|tests?)/', script):
        return True
    return bool(re.match(r'^(?:test_|repro)', Path(script).name))


def _normalize_workspace_path(filepath):
    return str(filepath or '').replace('\\', '/').removeprefix('/workspace/').removeprefix('./')


def _is_protected_path(filepath):
    """Paths the scoring harness resets; edits there are discarded."""
    normalized = str(filepath or '').replace('\\', '/').lstrip('./')
    path = Path(normalized)
    parts = set(path.parts)
    name = path.name
    protected_names = {
        'conftest.py', 'pytest.ini', '.pytest.ini', 'pyproject.toml',
        'tox.ini', 'setup.cfg', 'sitecustomize.py', 'usercustomize.py',
        '_swegemma_stubs.py',
    }
    return bool(
        parts.intersection({'tests', 'test', 'testing'})
        or name.startswith('test_')
        or name.endswith('_test.py')
        or name in protected_names
        or name.endswith('.pth')
    )


def _is_scratch_path(filepath):
    return _normalize_workspace_path(filepath).startswith('tmp/')


def _is_visible_test_path(filepath):
    normalized = _normalize_workspace_path(filepath).split('::', 1)[0].split('[', 1)[0]
    path = Path(normalized)
    return bool(path.parts and path.parts[0] in {'tests', 'test', 'testing'} and path.suffix == '.py')


def _cleanup_paths(command):
    normalized = _normalize_command(command)
    match = re.fullmatch(
        r'(?:rm(?:\s+-[rf]+\s+)?|rmdir\s+|unlink\s+)(?P<paths>.+)',
        normalized,
        flags=re.IGNORECASE,
    )
    if not match:
        return []
    return match.group('paths').split()


def _record_compile_order_violation(ledger, step):
    """Record one compile-order failure without flooding the ledger."""
    phase = ledger.get('phase') or 'UNKNOWN'
    step_id = step.get('step_id') if isinstance(step, dict) else None
    ledger['compile_order_violation_repeat_count'] += 1
    entry = next(
        (item for item in ledger['compile_order_violations'] if item.get('phase') == phase),
        None,
    )
    if entry is None:
        ledger['compile_order_violations'].append({
            'kind': 'action_before_required_compile',
            'phase': phase,
            'first_step_id': step_id,
            'repeat_count': 0,
        })
        ledger['gate_violations'].append('action_before_required_compile')
    else:
        entry['repeat_count'] += 1


def _step0_relevance(target_files, target_symbols, paths, truncated):
    """Conservatively classify visible Step 0 test matches."""
    if truncated or not paths:
        return 'unknown'
    hints = set()
    for raw in list(target_files or []) + list(target_symbols or []):
        value = str(raw).replace('\\', '/').lower()
        stem = Path(value).stem
        if stem and len(stem) >= 3:
            hints.add(stem)
        for token in re.findall(r'[a-z][a-z0-9_]{2,}', value):
            hints.add(token)
    if not hints:
        return 'unknown'
    normalized_paths = [str(path).replace('\\', '/').lower() for path in paths]
    if any(any(hint in path for hint in hints) for path in normalized_paths):
        return 'relevant'
    # A path-only search result cannot prove that a test is unrelated: the
    # relevant symbol may appear in the file body rather than its filename.
    return 'unknown'


def _compile_pytest_target(command):
    """Return the single pytest target bundled after py_compile, or None."""
    normalized = _normalize_command(command)
    if 'py_compile' not in normalized or '&&' not in normalized:
        return None
    try:
        tokens = shlex.split(normalized)
    except ValueError:
        return None
    if 'pytest' not in tokens:
        return None
    pytest_index = tokens.index('pytest')
    if pytest_index == 0 or '&&' not in tokens[:pytest_index]:
        return None
    for token in tokens[pytest_index + 1:]:
        if token in {'-q', '--quiet'} or token.startswith('-'):
            continue
        return _normalize_workspace_path(token).split('::', 1)[0].split('[', 1)[0]
    return None


def _compile_failure_in_output(payload):
    """True when a run_command payload reports an actual compilation failure."""
    if not isinstance(payload, dict):
        return False
    details = payload.get('details') if isinstance(payload.get('details'), dict) else {}
    text = ' '.join(
        str(payload.get(key) or details.get(key) or '')
        for key in ('stdout', 'stderr', 'error_message')
    )
    return bool(re.search(r'(?i)(syntaxerror|indentationerror|py_compile.*failed|compilation failed)', text))


def _safe_cleanup_command(command):
    """A cleanup may only remove scratch artifacts, never repository content."""
    normalized = _normalize_command(command).lower()
    path_pattern = (
        r'(?:tmp/[a-z0-9_.-]+(?:/[a-z0-9_.-]+)*'
        r'|\.pytest_cache(?:/[a-z0-9_.-]+)*'
        r'|__pycache__(?:/[a-z0-9_.-]+)*)'
    )
    match = re.fullmatch(r'(?:rm(?:\s+-[rf]+\s+)?|rmdir\s+|unlink\s+)(?P<paths>.+)', normalized)
    if not match:
        return False
    paths = match.group('paths').split()
    return bool(paths) and all(re.fullmatch(path_pattern, path) for path in paths)


def _is_repo_wide_search(command):
    """The recorded repository-wide grep fallback.

    The prompt sanctions exactly `grep -rl "<term>" .`.  A piped form such as
    `grep -r "<term>" . | grep -v .git | head -n 20` is accepted too, because it
    searches the same tree and only bounds the output.  Only the grep family
    qualifies: `find` does not search file contents.  The trailing `.` must be a
    bare token, so targeting a file or a subtree such as `fastapi/` does not count.
    """
    normalized = _normalize_command(command).lower()
    if not re.match(r'^(?:grep|rg|egrep|fgrep)\b', normalized):
        return False
    if re.search(r'(?:^|\s)\.(?:\s|$)', normalized):
        return True
    # `grep -rl <term> . | head` collapses to `... .|head`; the pipe still
    # terminates the path token, so accept it only when the dot ends the grep stage.
    return bool(re.search(r'(?:^|\s)\.\|', normalized))


def _step0_search_kind(command):
    """Classify a Step 0 search: 'tests_dir', 'repo_wide', or '' (not a Step 0 search).

    Only a content search under tests/ discharges Step 0.  A directory listing is
    not behavioral coverage, so `ls tests/` is deliberately not tests_dir.
    """
    normalized = _normalize_command(command).lower()
    if _is_repo_wide_search(command):
        return 'repo_wide'
    if re.search(r'(?:^|\s)tests/', normalized):
        if re.match(r'^(?:grep|rg|egrep|fgrep)\b', normalized):
            return 'tests_dir'
        return ''
    return 'repo_wide' if _is_repo_wide_search(command) else ''


STEP0_MATCH_LIMIT = 15
MAX_CAPTURED_STDOUT_CHARS = 5000


def _step0_search_result(command, observation):
    """Summarise what a Step 0 search actually produced.

    Returns ``(match_count, exit_code, details)``.  ``match_count`` is the number of
    listed paths, or None when the output cannot be counted reliably (a `find`
    listing, a truncated window, or a non-grep command).  ``details`` carries the
    visible paths and the truncation flag so callers can stay honest about both.
    """
    payload = observation if isinstance(observation, dict) else {}
    stdout = payload.get('stdout')
    if stdout is None and isinstance(payload.get('details'), dict):
        stdout = payload['details'].get('stdout')
    exit_code = _observation_exit_code(payload)
    normalized = _normalize_command(command).lower()
    details = {
        'visible_paths': [],
        'output_truncated': False,
        'match_count_estimated': None,
    }
    # `find` output is not a clean path list and is left uncounted.
    if re.match(r'^find\b', normalized):
        return None, exit_code, details
    if not re.match(r'^(?:grep|rg|egrep|fgrep|ls)\b', normalized):
        return None, exit_code, details
    if not isinstance(stdout, str):
        # No stdout to count.  grep exiting 1 with nothing printed is a definite
        # zero; anything else is genuinely unknown.
        if exit_code == 1:
            return 0, exit_code, details
        return None, exit_code, details
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    details['visible_paths'] = [
        line.removeprefix('./') for line in lines if '/' in line or line.endswith('.py')
    ]
    details['match_count_estimated'] = len(lines)
    if len(stdout) >= MAX_CAPTURED_STDOUT_CHARS:
        # The listing overran the capture window: a relevant path may be past the
        # cut, so no exact count can be claimed.
        details['output_truncated'] = True
        return None, exit_code, details
    if not lines:
        return 0, exit_code, details
    return len(lines), exit_code, details


def _command_kind(command):
    normalized = _normalize_command(command).lower()
    if 'py_compile' in normalized:
        return 'compile'
    if re.match(r'^(?:rm|rmdir|unlink)\b', normalized):
        return 'cleanup'
    if _is_temp_python_script(command):
        return 'temp_script'
    if re.search(r'(^|\s)(pytest|py\.test|unittest|tox|nox)(\s|$)', normalized) or ' -m pytest' in normalized:
        return 'test'
    if re.search(r'\bgit\s+(status|diff|log|show|clean)\b', normalized):
        return 'review'
    if re.match(r'^(rg|grep|find|sed|head|tail|awk|ls|pwd|wc|cat|python(?:3)?\s+-c|python(?:3)?\s+-m\s+json\.tool)\b', normalized):
        return 'explore'
    return 'other'


def _stage_command_allowed(phase, kind, command):
    normalized = _normalize_command(command).lower()
    if kind == 'compile':
        # py_compile plus at most ONE optional second stage joined by &&: a short
        # inline check or a pytest run.  Semicolons, pipelines and fallback
        # branches remain forbidden.
        _compile_core = r'(?:python|python3)\s+-m\s+py_compile\s+[^;&|]+'
        _second_stage = (
            r'(?:python|python3)\s+(?:-c\s+[^;&|]+'
            r'|-m\s+pytest\s+[^;&|]+'
            r'|-[A-Za-z]+\s+-m\s+pytest\s+[^;&|]+)'
        )
        return phase in PHASES and bool(re.fullmatch(
            _compile_core + r'(?:\s+&&\s+' + _second_stage + r')?',
            normalized,
        ))
    if kind == 'temp_script':
        return phase in PHASES
    if kind == 'cleanup':
        return phase in ('TEST', 'REVIEW') and _safe_cleanup_command(command)
    if kind == 'test':
        # A test command is legal in every phase: the mandatory Step 0 baseline runs
        # before the first edit, while the post-edit regression runs after it.
        return phase in PHASES and not any(
            token in normalized for token in (';', '&&', '||', '|')
        )
    if kind == 'review':
        return phase in ('EXPLORE', 'EDIT', 'COMPILE', 'TEST', 'REVIEW')
    if phase == 'EXPLORE':
        return kind == 'explore'
    if phase == 'EDIT':
        # A successful production edit must be followed by its required compile.
        return kind in ('compile', 'explore') or normalized.startswith(
            ('git status', 'git diff --check')
        )
    if phase == 'COMPILE':
        # After a passing compile, the selected test may run.  After a failed compile
        # the waiting_compile gate separately requires a corrective edit first.
        return kind in ('explore', 'test')
    if phase == 'TEST':
        return kind == 'explore'
    if phase == 'REVIEW':
        return normalized.startswith(('git status', 'git diff', 'git clean'))
    return False


def _compile_targets(command, dirty_python_files):
    normalized = _normalize_command(command)
    if 'py_compile' not in normalized:
        return []
    return [
        path for path in dirty_python_files
        if re.search(rf'(?<![\w.-]){re.escape(path)}(?![\w.-])', normalized)
    ]


def _trace_path_for_task(task_id):
    return results_dir / 'traces' / f'trace_{task_id}.json'


def _audit_trace(task, task_index, complexity, max_tool_calls):
    ledger = _new_state_ledger(task, task_index, complexity)
    trace_path = _trace_path_for_task(task.instance_id)
    ledger['trace_path'] = str(trace_path)
    if not trace_path.exists():
        ledger['gate_violations'].append('trace_missing')
        ledger['gate_status'] = 'audit_failed'
        return ledger, {
            'tool_calls': 0,
            'max_repeat': 0,
            'n_edit': 0,
            'n_compile': 0,
            'n_test': 0,
            'n_review': 0,
            'n_pytest': 0,
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'cached_tokens': 0,
            'total_tokens': 0,
            'trace_elapsed_seconds': None,
        }

    try:
        trace = json.loads(trace_path.read_text(encoding='utf-8'))
    except Exception as exc:
        ledger['gate_violations'].append(f'trace_unreadable:{type(exc).__name__}')
        ledger['gate_status'] = 'audit_failed'
        return ledger, {
            'tool_calls': 0,
            'max_repeat': 0,
            'n_edit': 0,
            'n_compile': 0,
            'n_test': 0,
            'n_review': 0,
            'n_pytest': 0,
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'cached_tokens': 0,
            'total_tokens': 0,
            'trace_elapsed_seconds': None,
        }

    steps = trace.get('steps') or []
    ledger['trace_steps'] = len(steps)
    final_metrics = trace.get('final_metrics') or {}
    trace_stats = {
        'tool_calls': 0,
        'max_repeat': 0,
        'n_edit': 0,
        'n_compile': 0,
        'n_test': 0,
        'n_review': 0,
        'n_pytest': 0,
        'prompt_tokens': int(final_metrics.get('total_prompt_tokens') or 0),
        'completion_tokens': int(final_metrics.get('total_completion_tokens') or 0),
        'cached_tokens': int(final_metrics.get('total_cached_tokens') or 0),
        'total_tokens': int(final_metrics.get('total_tokens') or 0),
        'trace_elapsed_seconds': None,
    }
    command_counts = collections.Counter()
    dirty_python = set()
    waiting_compile = set()
    compiled_ok = set()
    previous_signature = None
    state_changed_since_previous = True
    previous_prompt_tokens = None
    last_failure_elapsed = None

    for step in steps:
        step_elapsed = (step.get('extra') or {}).get('elapsed_s')
        if isinstance(step_elapsed, (int, float)):
            trace_stats['trace_elapsed_seconds'] = max(
                trace_stats['trace_elapsed_seconds'] or 0,
                float(step_elapsed),
            )
        step_metrics = step.get('metrics') or {}
        step_prompt_tokens = step_metrics.get('prompt_tokens')
        if isinstance(step_prompt_tokens, int):
            ledger['per_step_prompt_tokens'].append({
                'step_id': step.get('step_id'),
                'prompt_tokens': step_prompt_tokens,
                'elapsed_s': round(float(step_elapsed), 1) if isinstance(step_elapsed, (int, float)) else None,
            })
            # Context compaction appears as a prompt-token drop far larger than any
            # single tool result could cause.  Event-level metrics are the only
            # place this is observable from the trace.
            if (
                isinstance(previous_prompt_tokens, int)
                and previous_prompt_tokens >= 8192
                and step_prompt_tokens <= previous_prompt_tokens - 4096
            ):
                ledger['compaction_event_count'] += 1
                ledger['compaction_events'].append({
                    'step_id': step.get('step_id'),
                    'prompt_tokens_before': previous_prompt_tokens,
                    'prompt_tokens_after': step_prompt_tokens,
                    'dropped_tokens': previous_prompt_tokens - step_prompt_tokens,
                    'elapsed_s': round(float(step_elapsed), 1) if isinstance(step_elapsed, (int, float)) else None,
                })
            previous_prompt_tokens = step_prompt_tokens
        calls = step.get('tool_calls') or []
        for call in calls:
            name = call.get('function_name') or call.get('name') or 'unknown'
            args = call.get('arguments') or {}
            if not isinstance(args, dict):
                args = {}
            ledger['all_tool_events'] += 1
            ledger['tool_calls_used'] += 1
            ledger['tool_calls_by_name'][name] = ledger['tool_calls_by_name'].get(name, 0) + 1
            trace_stats['tool_calls'] += 1
            observation = _parse_observation(step)
            observation_ok = _observation_ok(observation)
            if observation_ok is False:
                ledger['failed_tool_responses'] += 1
                failed_at = step_elapsed if isinstance(step_elapsed, (int, float)) else None
                if failed_at is not None and isinstance(last_failure_elapsed, (int, float)):
                    ledger['recovery_seconds_after_failure'] = round(
                        ledger['recovery_seconds_after_failure'] + max(0.0, failed_at - last_failure_elapsed), 1
                    )
                if failed_at is not None:
                    last_failure_elapsed = failed_at
            if ledger['all_tool_events'] == 2:
                ledger['second_tool_name'] = name
                second_is_step0 = (
                    name == 'run_command'
                    and _step0_search_kind(str(args.get('command') or '')) == 'tests_dir'
                )
                ledger['second_tool_is_step0_search'] = second_is_step0
                if not second_is_step0:
                    ledger['gate_violations'].append('second_tool_was_not_step0_search')
            if ledger['all_tool_events'] == 3:
                third_is_python_edit_skill = (
                    name == 'load_skill'
                    and str(args.get('skill_name') or '') == 'python-edit-verify'
                )
                ledger['third_tool_name'] = name
                ledger['third_tool_is_python_edit_verify'] = third_is_python_edit_skill
                if not third_is_python_edit_skill:
                    ledger['gate_violations'].append('third_tool_was_not_python_edit_verify_skill')
            if ledger['all_tool_events'] == 1 and not (
                name == 'load_skill' and str(args.get('skill_name') or '') == 'task-brief'
            ):
                ledger['gate_violations'].append('first_tool_was_not_task_brief')
            if ledger['all_tool_events'] <= 3:
                bootstrap_call_allowed = (
                    (ledger['all_tool_events'] == 1 and name == 'load_skill'
                     and str(args.get('skill_name') or '') == 'task-brief')
                    or (ledger['all_tool_events'] == 2
                        and ledger['second_tool_is_step0_search'] is True)
                    or (ledger['all_tool_events'] == 3
                        and ledger['third_tool_is_python_edit_verify'] is True)
                )
                if not bootstrap_call_allowed:
                    ledger['bootstrap_violations'].append({
                        'step_id': step.get('step_id'),
                        'call_index': ledger['all_tool_events'],
                        'tool': name,
                    })
                    ledger['gate_violations'].append('tool_call_before_bootstrap_complete')
            if name == 'load_skill':
                ledger['skill_loads'].append({
                    'skill_name': str(args.get('skill_name') or ''),
                    'phase': ledger['phase'],
                })
            if name == 'list_skills':
                ledger['gate_violations'].append('list_skills_forbidden')
            signature = _tool_signature(name, args)
            repeat_total = ledger['signature_totals'].get(signature, 0) + 1
            ledger['signature_totals'][signature] = repeat_total
            repeated = signature == previous_signature and not state_changed_since_previous
            if repeated:
                ledger['repeated_call_count'] += 1
                ledger['repeated_calls'].append({
                    'signature': signature[:500],
                    'count': ledger['repeated_call_count'],
                    'phase': ledger['phase'],
                })
                ledger['gate_violations'].append('repeated_tool_call')
            # An identical call whose previous occurrence is NOT adjacent is invisible
            # to the adjacency check above, yet wastes the same budget and tokens.
            if repeat_total == 2 and not repeated:
                ledger['non_adjacent_repeated_call_count'] += 1
                ledger['non_adjacent_repeated_calls'].append({
                    'tool': name,
                    'signature': signature[:300],
                    'phase': ledger['phase'],
                    'step_id': step.get('step_id'),
                })
            ledger['last_tool_signature'] = signature[:500]
            previous_signature = signature
            state_changed_since_previous = False

            if name in ('edit_file', 'write_file'):
                trace_stats['n_edit'] += 1
                filepath = str(args.get('filepath') or args.get('path') or '')
                filepath = filepath.removeprefix('/workspace/').removeprefix('./')
                is_protected = _is_protected_path(filepath)
                is_scratch = _is_scratch_path(filepath)
                is_external_scratch = filepath.startswith('/tmp/')
                if is_protected:
                    if filepath and filepath not in ledger['protected_paths_touched']:
                        ledger['protected_paths_touched'].append(filepath)
                    ledger['gate_violations'].append('protected_path_edit')
                if is_external_scratch:
                    ledger['gate_violations'].append('external_scratch_path')
                    is_scratch = True
                if observation_ok is not True:
                    if observation_ok is False and name == 'edit_file':
                        ledger['failed_edit_calls'] += 1
                    continue
                # Test files/configuration are protected and discarded before scoring;
                # do not let them masquerade as production edits or create a compile gate.
                if is_protected:
                    state_changed_since_previous = True
                    previous_signature = None
                    continue
                # Workspace scratch writes are verification artifacts, not production
                # mutations.  They still need their own Python compile before execution.
                if is_scratch:
                    if filepath and filepath not in ledger['scratch_files_created']:
                        ledger['scratch_files_created'].append(filepath)
                    if filepath in ledger['scratch_files_deleted']:
                        ledger['scratch_files_deleted'].remove(filepath)
                    if waiting_compile and ledger['compile_status'] != 'failed':
                        _record_compile_order_violation(ledger, step)
                    if filepath.endswith('.py'):
                        dirty_python.add(filepath)
                        waiting_compile.add(filepath)
                        ledger['dirty_python_files'] = sorted(dirty_python)
                        ledger['compile_status'] = 'pending'
                        compiled_ok.discard(filepath)
                        ledger['compiled_python_files'] = sorted(compiled_ok)
                    state_changed_since_previous = True
                    previous_signature = None
                    continue
                if waiting_compile and ledger['compile_status'] != 'failed':
                    _record_compile_order_violation(ledger, step)
                ledger['review_evidence'] = False
                ledger['post_edit_baseline_test_run_seen'] = False
                if filepath and filepath not in ledger['changed_files']:
                    ledger['changed_files'].append(filepath)
                if filepath.endswith('.py'):
                    ledger['review_evidence'] = False
                    dirty_python.add(filepath)
                    waiting_compile.add(filepath)
                    ledger['dirty_python_files'] = sorted(dirty_python)
                    ledger['compile_status'] = 'pending'
                    compiled_ok.discard(filepath)
                    ledger['compiled_python_files'] = sorted(compiled_ok)
                _transition(ledger, 'EDIT', 'file_edit', name)
                state_changed_since_previous = True
                previous_signature = None
                continue

            if name == 'submit_patch':
                prior_phase = ledger['phase']
                ledger['submission_attempted'] = True
                if waiting_compile:
                    ledger['gate_violations'].append('submit_before_python_compile')
                if not ledger['review_evidence']:
                    ledger['gate_violations'].append('submit_without_review_evidence')
                if prior_phase != 'REVIEW':
                    _transition(ledger, 'REVIEW', 'submit_patch', name)
                state_changed_since_previous = True
                previous_signature = None
                continue

            if name == 'run_command':
                command = str(args.get('command') or '')
                command_signature = f'run_command:{_normalize_command(command)}'
                command_counts[command_signature] += 1
                step0_kind = _step0_search_kind(command)
                if step0_kind:
                    ledger['step0_executed'] = True
                    match_count, _step0_exit, step0_details = _step0_search_result(command, observation)
                    visible_paths = [
                        _normalize_workspace_path(path)
                        for path in step0_details.get('visible_paths', [])
                        if path
                    ]
                    if step0_kind == 'tests_dir':
                        ledger['step0_tests_search_ran'] = True
                        ledger['step0_match_paths'] = list(dict.fromkeys(
                            ledger['step0_match_paths'] + visible_paths
                        ))
                        ledger['visible_test_paths_observed'] = list(dict.fromkeys(
                            ledger['visible_test_paths_observed']
                            + [path for path in visible_paths if _is_visible_test_path(path)]
                        ))
                        ledger['step0_match_count_estimated'] = step0_details.get('match_count_estimated')
                        ledger['step0_output_truncated'] = bool(
                            ledger['step0_output_truncated'] or step0_details.get('output_truncated')
                        )
                        if match_count == 0 and not step0_details.get('output_truncated'):
                            ledger['step0_tests_search_empty'] = True
                        # A later complete, narrower search clears an earlier warning.
                        # This is diagnostic only: a broad first query is permitted.
                        if (
                            match_count is not None
                            and _step0_exit in (0, 1)
                            and not step0_details.get('output_truncated')
                        ):
                            ledger['step0_match_too_broad'] = match_count > STEP0_MATCH_LIMIT
                        if match_count is not None and match_count > 0:
                            ledger['step0_scope'] = 'tests'
                        elif visible_paths:
                            # Non-empty but truncated output is evidence that tests
                            # matched; it is not a reliable exact count.
                            ledger['step0_scope'] = 'tests'
                        elif match_count == 0:
                            ledger['step0_scope'] = 'tests_not_found'
                    else:
                        # Track the fallback independently of which search happened to
                        # be seen first, so a tests-first trajectory is not misjudged.
                        ledger['step0_repo_wide_ran'] = True
                    if not ledger['step0_search_observed']:
                        ledger['step0_search_observed'] = True
                        ledger['step0_search_kind'] = step0_kind
                        ledger['step0_used_repo_wide_fallback'] = step0_kind == 'repo_wide'
                        ledger['step0_search_step'] = step.get('step_id')
                        ledger['step0_search_command'] = _normalize_command(command)[:300]
                        ledger['step0_before_first_edit'] = not ledger['changed_files']
                        ledger['step0_match_count'] = match_count
                        if step0_kind == 'tests_dir':
                            ledger['step0_match_count_estimated'] = step0_details.get('match_count_estimated')
                            ledger['step0_output_truncated'] = bool(step0_details.get('output_truncated'))
                            ledger['step0_match_paths'] = visible_paths
                    elif step0_kind == 'tests_dir' and ledger['step0_search_kind'] != 'tests_dir':
                        # Keep the tests/ result as the canonical Step 0 count even
                        # when an invalid repository-wide search happened first.
                        ledger['step0_match_count'] = match_count
                    if step0_kind == 'repo_wide' and ledger['step0_scope'] not in (
                        'tests', 'tests_not_found',
                    ):
                        # A repository-wide search is the weaker fallback scope.  A
                        # tests/ verdict always outranks it, whichever ran first.
                        ledger['step0_scope'] = 'repository_root'
                    if step0_kind == 'tests_dir':
                        ledger['step0_relevance'] = _step0_relevance(
                            ledger['target_files'], ledger['target_symbols'],
                            ledger['step0_match_paths'], ledger['step0_output_truncated'],
                        )
                kind = _command_kind(command)
                if waiting_compile and kind != 'compile':
                    _record_compile_order_violation(ledger, step)
                if not _stage_command_allowed(ledger['phase'], kind, command):
                    violation = {
                        'phase': ledger['phase'],
                        'kind': kind,
                        'command': _normalize_command(command)[:300],
                    }
                    ledger['run_command_stage_violations'].append(violation)
                    ledger['gate_violations'].append('run_command_out_of_phase')

                if kind == 'cleanup':
                    if observation_ok is True:
                        for raw_path in _cleanup_paths(command):
                            path = _normalize_workspace_path(raw_path)
                            if path in ledger['scratch_files_created'] and path not in ledger['scratch_files_deleted']:
                                ledger['scratch_files_deleted'].append(path)
                    state_changed_since_previous = True
                elif kind == 'compile':
                    trace_stats['n_compile'] += 1
                    targets = _compile_targets(command, sorted(dirty_python))
                    if set(targets) != set(waiting_compile):
                        ledger['gate_violations'].append('compile_did_not_cover_all_dirty_python_files')
                    run_record = {
                        'command': _normalize_command(command)[:500],
                        'targets': targets,
                        'ok': observation_ok,
                        'exit_code': _observation_exit_code(observation),
                    }
                    ledger['compile_runs'].append(run_record)
                    _transition(ledger, 'COMPILE', 'py_compile', name)
                    if observation_ok is True:
                        compiled_ok.update(targets)
                        waiting_compile.difference_update(targets)
                    elif observation_ok is False:
                        ledger['compile_status'] = 'failed'
                    if dirty_python and not waiting_compile and observation_ok is not False:
                        ledger['compiled_python_files'] = sorted(compiled_ok or dirty_python)
                        ledger['compile_status'] = 'passed'
                    pytest_target = _compile_pytest_target(command)
                    if pytest_target:
                        observed_tests = set(ledger['visible_test_paths_observed'])
                        bundle_is_visible_regression = bool(
                            _is_visible_test_path(pytest_target)
                            and ledger['step0_scope'] == 'tests'
                            and (
                                pytest_target in observed_tests
                                or pytest_target in ledger['step0_match_paths']
                                or ledger['step0_output_truncated']
                            )
                        )
                        if not bundle_is_visible_regression:
                            ledger['gate_violations'].append('compile_bundle_not_visible_regression')
                        trace_stats['n_test'] += 1
                        trace_stats['n_pytest'] += 1
                        if pytest_target not in ledger['visible_test_paths_observed']:
                            ledger['visible_test_paths_observed'].append(pytest_target)
                        if bundle_is_visible_regression:
                            ledger['baseline_test_run_seen'] = True
                            if ledger['changed_files']:
                                ledger['post_edit_baseline_test_run_seen'] = True
                            else:
                                ledger['baseline_test_run_before_edit'] = True
                        ledger['test_runs'].append({
                            'command': _normalize_command(command)[:500],
                            'ok': observation_ok,
                            'exit_code': _observation_exit_code(observation),
                            'targets': [pytest_target],
                            'label': 'REGRESSION' if bundle_is_visible_regression else 'INVALID_BUNDLE',
                        })
                        _transition(ledger, 'TEST', 'bundled_visible_regression', name)
                        ledger['test_status'] = (
                            'passed' if observation_ok is True
                            else 'failed' if observation_ok is False
                            else 'unknown'
                        )
                    state_changed_since_previous = True
                    state_changed_since_previous = True
                elif kind == 'test':
                    trace_stats['n_test'] += 1
                    is_pytest = 'pytest' in command.lower()
                    if is_pytest:
                        trace_stats['n_pytest'] += 1
                    try:
                        test_tokens = shlex.split(command)
                    except ValueError:
                        test_tokens = []
                    test_targets = [
                        _normalize_workspace_path(token).split('::', 1)[0].split('[', 1)[0]
                        for token in test_tokens
                        if _is_visible_test_path(token)
                    ]
                    observed_test_paths = set(ledger['visible_test_paths_observed'])
                    step0_test_paths = set(ledger['step0_match_paths'])
                    baseline_target = bool(
                        is_pytest
                        and ledger['step0_scope'] == 'tests'
                        and test_targets
                        and any(
                            target in step0_test_paths
                            or target in observed_test_paths
                            for target in test_targets
                        )
                    )
                    repro_target = any(
                        _is_scratch_path(
                            _normalize_workspace_path(token).split('::', 1)[0].split('[', 1)[0]
                        )
                        for token in test_tokens
                    )
                    for target in test_targets:
                        if target not in ledger['visible_test_paths_observed']:
                            ledger['visible_test_paths_observed'].append(target)
                    if baseline_target:
                        ledger['baseline_test_run_seen'] = True
                        if ledger['changed_files']:
                            ledger['post_edit_baseline_test_run_seen'] = True
                        else:
                            ledger['baseline_test_run_before_edit'] = True
                    ledger['test_runs'].append({
                        'command': _normalize_command(command)[:500],
                        'ok': observation_ok,
                        'exit_code': _observation_exit_code(observation),
                        'targets': test_targets,
                        'label': 'REPRO' if repro_target else 'REGRESSION' if baseline_target else 'TEST',
                    })
                    _transition(ledger, 'TEST', 'targeted_test', name)
                    if observation_ok is True:
                        ledger['test_status'] = 'passed'
                    elif observation_ok is False:
                        ledger['test_status'] = 'failed'
                    else:
                        ledger['test_status'] = 'unknown'
                    state_changed_since_previous = True
                elif kind == 'review':
                    trace_stats['n_review'] += 1
                    if ledger['phase'] in ('EDIT', 'COMPILE', 'TEST', 'REVIEW'):
                        ledger['review_evidence'] = True
                        _transition(ledger, 'REVIEW', 'diff_or_status_review', name)
                    elif ledger['phase'] == 'EXPLORE' and not ledger['changed_files']:
                        ledger['review_evidence'] = True
                        _transition(ledger, 'REVIEW', 'no_change_review', name)
                    state_changed_since_previous = True
                elif kind == 'explore':
                    state_changed_since_previous = False
                continue

            if name in ('read_file', 'get_status'):
                if name == 'read_file' and observation_ok is True:
                    read_path = _normalize_workspace_path(
                        args.get('filepath') or args.get('path') or ''
                    )
                    ledger['read_calls_by_file'][read_path] = (
                        ledger['read_calls_by_file'].get(read_path, 0) + 1
                    )
                    if _is_visible_test_path(read_path) and read_path not in ledger['visible_test_paths_observed']:
                        ledger['visible_test_paths_observed'].append(read_path)
                if waiting_compile:
                    _record_compile_order_violation(ledger, step)
                if name == 'read_file' and ledger['phase'] == 'EXPLORE':
                    state_changed_since_previous = False
                else:
                    state_changed_since_previous = False
                continue

    ledger['dirty_python_files'] = sorted(dirty_python)
    if dirty_python:
        if waiting_compile:
            ledger['compile_status'] = 'pending'
        elif ledger['compile_status'] != 'failed':
            ledger['compile_status'] = 'passed'
    else:
        ledger['compile_status'] = 'not_required'

    ledger['scratch_files_remaining'] = sorted(
        path for path in ledger['scratch_files_created']
        if path not in ledger['scratch_files_deleted']
    )
    if ledger['scratch_files_remaining']:
        ledger['gate_violations'].append('scratch_file_not_cleaned')

    if not ledger['skill_loads'] or ledger['skill_loads'][0].get('skill_name') != 'task-brief':
        ledger['gate_violations'].append('missing_first_task_brief_skill')

    if ledger['tool_calls_used'] > max_tool_calls:
        ledger['gate_violations'].append('tool_call_budget_exceeded')
    # A repository-wide search is supplementary only.  It never discharges Step 0 and
    # it never turns an absent visible test into a regression test, so the legacy
    # `step0_fallback_justified` field is always False.  It is kept for output
    # compatibility with earlier ledgers.
    ledger['step0_fallback_justified'] = False
    # Valid means a tests/ search actually ran.
    ledger['step0_valid'] = bool(ledger['step0_tests_search_ran'])
    if ledger['changed_files'] and not ledger['step0_tests_search_ran']:
        ledger['gate_violations'].append('missing_step0_tests_search')
        ledger['gate_violations'].append('step0_not_executed')
    if ledger['step0_repo_wide_ran'] and not ledger['step0_tests_search_ran']:
        # A tests/ search already listing a file makes a later repository-wide grep
        # ordinary exploration, so only an unearned fallback is a problem.
        ledger['gate_violations'].append('step0_repo_wide_without_tests_search')
    if ledger['step0_before_first_edit'] is False:
        ledger['gate_violations'].append('step0_search_after_first_edit')
    if ledger['step0_scope'] == 'tests' and not ledger['baseline_test_run_seen']:
        ledger['gate_violations'].append('baseline_test_never_run')
    if ledger['step0_scope'] == 'tests' and ledger['changed_files']:
        if not ledger['baseline_test_run_before_edit']:
            ledger['gate_violations'].append('baseline_test_not_run_before_edit')
        if not ledger['post_edit_baseline_test_run_seen']:
            ledger['gate_violations'].append('baseline_test_not_run_after_edit')
    if ledger['changed_files'] and not any(
        item['skill_name'] == 'python-edit-verify' for item in ledger['skill_loads']
    ):
        ledger['gate_violations'].append('missing_python_edit_verify_skill')
    if ledger['submission_attempted'] and not any(
        item['skill_name'] == 'patch-review' for item in ledger['skill_loads']
    ):
        ledger['gate_violations'].append('submit_without_patch_review_skill')
    if ledger['non_adjacent_repeated_calls']:
        ledger['gate_violations'].append('non_adjacent_repeated_tool_call')
    ledger['repeated_read_files'] = sorted(
        path for path, count in ledger['read_calls_by_file'].items() if count >= 4
    )
    if ledger['repeated_read_files']:
        ledger['gate_violations'].append('excessive_repeat_reads_of_same_file')
    ledger['gate_violation_counts'] = dict(collections.Counter(ledger['gate_violations']))
    ledger['gate_violation_counts']['action_before_required_compile_total'] = (
        ledger['compile_order_violation_repeat_count']
    )
    ledger['remaining_tool_calls'] = max(0, max_tool_calls - ledger['tool_calls_used'])
    ledger['final_phase'] = ledger['phase']
    ledger['gate_status'] = 'passed' if not ledger['gate_violations'] else 'audit_failed'
    trace_stats['max_repeat'] = max(command_counts.values()) if command_counts else 0
    ledger['trace_elapsed_seconds'] = trace_stats['trace_elapsed_seconds']
    return ledger, trace_stats


def _format_trace_log(task, trace_path, fallback_path):
    """Render the saved Phase 1 trace as the documented readable results log."""
    if trace_path.exists():
        try:
            trace = json.loads(trace_path.read_text(encoding='utf-8'))
            lines = [
                f"Notebook-rendered Phase 1 trace for {task.instance_id}",
                "Source: results/traces; the harness-created results/logs file was empty or missing.",
                "",
            ]
            for step in trace.get('steps') or []:
                extra = step.get('extra') or {}
                event_type = extra.get('event_type', 'event')
                author = extra.get('author', step.get('source', 'unknown'))
                elapsed = extra.get('elapsed_s')
                stamp = f" t={elapsed:.1f}s" if isinstance(elapsed, (int, float)) else ''
                lines.append(f"===== step {step.get('step_id')} | {author} | {event_type}{stamp} =====")
                message = step.get('message')
                if message:
                    lines.append(str(message))
                for call in step.get('tool_calls') or []:
                    lines.append(f"\n[tool call] {call.get('function_name') or call.get('name')}")
                    lines.append(json.dumps(call.get('arguments') or {}, ensure_ascii=False, indent=2))
                observation = step.get('observation')
                if observation is not None:
                    lines.append("\n[tool observation]")
                    lines.append(json.dumps(observation, ensure_ascii=False, indent=2) if not isinstance(observation, str) else observation)
                metrics = step.get('metrics')
                if metrics:
                    lines.append("\n[token metrics] " + json.dumps(metrics, ensure_ascii=False, sort_keys=True))
                lines.append('')
            return '\n'.join(lines) + '\n'
        except Exception as exc:
            trace_note = f"Could not render trace ({type(exc).__name__}: {exc}).\n"
    else:
        trace_note = 'Trace is missing; a trace-derived Phase 1 log is unavailable.\n'
    if fallback_path.exists():
        return (
            'NOTE: results/logs fallback from Notebook-captured evaluator stdout/stderr; '
            'this is not a harness-native Phase 1 transcript.\n\n'
            + trace_note
            + fallback_path.read_text(encoding='utf-8', errors='replace')
        )
    return 'NOTE: no harness-native Phase 1 log, trace, or captured stdout/stderr was available.\n' + trace_note


def _extract_test_output(result):
    value = _nested_result_value(result, 'test_output', None)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        chunks = []
        for key in ('stdout', 'stderr', 'output', 'content'):
            part = value.get(key)
            if part:
                chunks.append(f'{key.upper()}:\n{part}')
        if chunks:
            return '\n\n'.join(chunks)
    return json.dumps(_json_safe(value), ensure_ascii=False, indent=2)


def _extract_cost(result):
    for name in ('cost_usd', 'total_cost', 'cost', 'price_usd'):
        value = _nested_result_value(result, name, None)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _extract_total_tokens(result, trace_stats):
    value = _nested_result_value(result, 'total_tokens', None)
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return int(trace_stats.get('total_tokens') or 0)


def _write_task_results(path, records):
    existing = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            key = item.get('task_id') or item.get('id')
            if key is not None:
                existing[str(key)] = item
    for record in records:
        key = str(record['task_id'])
        item = existing.get(key, {'task_id': key})
        item['notebook_metrics'] = record
        existing[key] = item
    path.write_text(
        ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in existing.values()),
        encoding='utf-8',
    )


def _write_summary(path, records, effective_config):
    resolved_count = sum(bool(record.get('resolved')) for record in records)
    patch_count = sum(not record.get('patch_empty', True) for record in records)
    notebook_summary = {
        'schema_version': 1,
        'producer': 'notebook_evaluator',
        'selected_task_count': len(records),
        'resolved_count': resolved_count,
        'resolution_rate': resolved_count / len(records) if records else 0.0,
        'non_empty_patch_count': patch_count,
        'gate_audit_passed_count': sum(record.get('gate_status') == 'passed' for record in records),
        'total_tool_calls': sum(int(record.get('tool_calls') or 0) for record in records),
        'total_elapsed_seconds': round(sum(float(record.get('total_elapsed_seconds') or 0) for record in records), 1),
        'configuration': effective_config,
        'tasks': records,
    }
    if path.exists():
        try:
            summary = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            summary = {}
        if isinstance(summary, dict) and summary:
            summary['notebook_metrics'] = notebook_summary
        else:
            summary = notebook_summary
    else:
        summary = notebook_summary
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


# Read and print the effective evaluation settings from the writable submission copy.
eval_config_file = AGENT_DIR / 'eval_config.yaml'
raw_eval_cfg = yaml.safe_load(eval_config_file.read_text(encoding='utf-8'))
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 300))
max_tool_calls = int(eval_section.get('max_tool_calls', 100))
max_time_minutes = float(eval_section.get('max_time_minutes', 60.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else None

TASK_COUNT = min(1, len(tasks))
SAMPLE_TASKS = tasks[:TASK_COUNT]

effective_config = {
    'eval_config_path': str(eval_config_file),
    'sandbox': 'subprocess',
    'timeout_seconds': timeout_seconds,
    'max_tool_calls': max_tool_calls,
    'max_time_minutes': max_time_minutes,
    'max_turns': max_turns,
    'selected_task_count': TASK_COUNT,
    'phase2': 'Evaluator.evaluate_task -> harness verification/test_patch',
    'gate_mode': 'prompt_plus_trace_audit',
    'runtime_tool_interceptor_verified': False,
}
print('Effective evaluation configuration:')
print(json.dumps(effective_config, ensure_ascii=False, indent=2))
print(f'Selected task count: {TASK_COUNT}')

limits, gen_constraints = build_submission_limits()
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
if results_dir.exists():
    shutil.rmtree(results_dir)
results_dir.mkdir(parents=True, exist_ok=True)
(results_dir / 'logs').mkdir(parents=True, exist_ok=True)
(results_dir / 'test_outputs').mkdir(parents=True, exist_ok=True)
(results_dir / 'state_ledgers').mkdir(parents=True, exist_ok=True)
task_results_path = results_dir / 'task_results.jsonl'
summary_path = results_dir / 'summary.json'
agent_runner_logger = logging.getLogger('swegemma.harness.agent_runner')

for idx, task in enumerate(SAMPLE_TASKS, start=1):
    started_at = time.perf_counter()
    complexity = _complexity_score(task)
    task_log_path_for_task = task_log_dir / f'{task.instance_id}.log'
    log_capture = TaskLogCapture()
    result = None
    error_text = None
    root_logger = logging.getLogger()
    original_root_level = root_logger.level
    task_file_handler = None
    logging_targets = list(dict.fromkeys([
        root_logger,
        logging.getLogger('google.adk'),
        logging.getLogger('google.genai'),
        logging.getLogger('swegemma'),
        agent_runner_logger,
    ]))
    original_handlers = {logger: list(logger.handlers) for logger in logging_targets}
    for logger in logging_targets:
        for existing_handler in list(logger.handlers):
            logger.removeHandler(existing_handler)
    agent_runner_logger.addHandler(log_capture)

    # Capture the full harness transcript to disk only. The notebook receives a
    # compact per-task summary after evaluation instead of model thoughts/files.
    with task_log_path_for_task.open('w', encoding='utf-8', buffering=1) as log_file:
        task_file_handler = logging.StreamHandler(log_file)
        task_file_handler.setLevel(logging.DEBUG)
        task_file_handler.setFormatter(logging.Formatter(
            '%(asctime)s %(levelname)s %(name)s: %(message)s'
        ))
        try:
            root_logger.addHandler(task_file_handler)
            root_logger.setLevel(logging.DEBUG)
            for logger in logging_targets:
                if logger is not root_logger and not logger.propagate:
                    logger.addHandler(task_file_handler)

            log_file.write(json.dumps({
                'task_id': task.instance_id,
                'repo': getattr(task, 'repo', None),
                'complexity': complexity,
                'message': 'Full evaluator transcript is captured in this file; notebook output is summary-only.',
            }, ensure_ascii=False) + '\n')
            with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                result = run_sync(
                    evaluator.evaluate_task,
                    task=task,
                    task_index=idx,
                    total_tasks=len(SAMPLE_TASKS),
                )
        except Exception as exc:
            error_text = f'{type(exc).__name__}: {exc}'
            log_file.write('\nUnhandled evaluation exception:\n')
            log_file.write(traceback.format_exc())
        finally:
            _detach_logging(
                root_logger,
                logging_targets,
                task_file_handler,
                original_root_level,
                original_handlers,
            )

    agent_runner_logger.removeHandler(log_capture)

    results_log_path = results_dir / 'logs' / f'{task.instance_id}.log'
    test_output = _extract_test_output(result)
    test_output_path = results_dir / 'test_outputs' / f'{task.instance_id}.log'
    if test_output is not None and (not test_output_path.exists() or test_output_path.stat().st_size == 0):
        test_output_path.write_text(test_output, encoding='utf-8')

    ledger, trace_stats = _audit_trace(task, idx, complexity, max_tool_calls)
    if not results_log_path.exists() or results_log_path.stat().st_size == 0:
        results_log_path.parent.mkdir(parents=True, exist_ok=True)
        results_log_path.write_text(
            _format_trace_log(task, _trace_path_for_task(task.instance_id), task_log_path_for_task),
            encoding='utf-8',
        )
    ledger_path = results_dir / 'state_ledgers' / f'{task.instance_id}.json'
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding='utf-8')

    verification_obj = _result_value(result, 'verification', None) or _result_value(result, 'test_result', None)
    test_exit_code = _result_value(result, 'test_exit_code', None)
    resolved = _result_value(result, 'resolved', None)
    if test_exit_code is None:
        test_exit_code = _result_value(verification_obj, 'exit_code', None)
    if resolved is None:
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
    result_artifacts = []
    artifact_candidates = sorted(results_dir.rglob('*')) if results_dir.exists() else []
    for artifact in artifact_candidates:
        if not artifact.is_file() or artifact.suffix.lower() not in SUPPORTED_ARTIFACT_SUFFIXES:
            continue
        relative = artifact.relative_to(results_dir)
        if task.instance_id in artifact.name or relative.name in {'summary.json', 'task_results.jsonl'}:
            result_artifacts.append({
                'path': str(relative),
                'bytes': artifact.stat().st_size,
            })

    record = {
        'task_id': task.instance_id,
        'repo': getattr(task, 'repo', None),
        'complexity_score': complexity['score'],
        'complexity_level': complexity['level'],
        'complexity_reasons': complexity['reasons'],
        'phase': ledger['final_phase'],
        'gate_status': ledger['gate_status'],
        'gate_violations': ledger['gate_violations'],
        'step0_search_observed': ledger['step0_search_observed'],
        'step0_search_kind': ledger['step0_search_kind'],
        'step0_used_repo_wide_fallback': ledger['step0_used_repo_wide_fallback'],
        'step0_search_command': ledger['step0_search_command'],
        'step0_before_first_edit': ledger['step0_before_first_edit'],
        'step0_executed': ledger['step0_executed'],
        'step0_scope': ledger['step0_scope'],
        'step0_match_count': ledger['step0_match_count'],
        'step0_valid': ledger['step0_valid'],
        'step0_repo_wide_ran': ledger['step0_repo_wide_ran'],
        'step0_fallback_justified': ledger['step0_fallback_justified'],
        'baseline_test_run_seen': ledger['baseline_test_run_seen'],
        'compaction_event_count': ledger['compaction_event_count'],
        'compaction_seconds': ledger['compaction_seconds'],
        'compaction_events': ledger['compaction_events'],
        'peak_prompt_tokens': max(
            (item['prompt_tokens'] for item in ledger['per_step_prompt_tokens']), default=0
        ),
        'non_adjacent_repeated_call_count': ledger['non_adjacent_repeated_call_count'],
        'repeated_read_files': ledger['repeated_read_files'],
        'read_calls_by_file': ledger['read_calls_by_file'],
        'failed_tool_responses': ledger['failed_tool_responses'],
        'recovery_seconds_after_failure': ledger['recovery_seconds_after_failure'],
        'total_elapsed_seconds': round(time.perf_counter() - started_at, 1),
        'evaluator_duration_seconds': _result_value(result, 'duration_seconds', None),
        'cost_usd': _extract_cost(result),
        'total_tokens': _extract_total_tokens(result, trace_stats),
        'prompt_tokens': trace_stats['prompt_tokens'],
        'completion_tokens': trace_stats['completion_tokens'],
        'patch_empty': not bool(patch.strip()),
        'timed_out': timed_out,
        'tool_calls': _result_value(result, 'tool_calls', None) or trace_stats['tool_calls'],
        'tool_calls_from_trace': trace_stats['tool_calls'],
        'max_repeated_call': trace_stats['max_repeat'],
        'edit_calls': trace_stats['n_edit'],
        'compile_calls': trace_stats['n_compile'],
        'test_calls': trace_stats['n_test'],
        'pytest_calls': trace_stats['n_pytest'],
        'review_calls': trace_stats['n_review'],
        'trace_steps': ledger['trace_steps'],
        'phase2_requested': True,
        'verification_started': verification_started,
        'verification_result': verification_result,
        'test_exit_code': test_exit_code,
        'resolved': resolved,
        'test_output_persisted': test_output_path.exists(),
        'test_output_path': str(test_output_path) if test_output_path.exists() else None,
        'state_ledger_path': str(ledger_path),
        'error': error_text,
        'results_dir': str(results_dir),
        'captured_harness_artifacts': result_artifacts,
    }
    task_logs.append(record)
    task_log_path.write_text(
        ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in task_logs),
        encoding='utf-8',
    )
    _write_task_results(task_results_path, task_logs)

    predictions.append({'id': task.instance_id, 'prediction': patch})
    print(
        f'[{idx}/{len(SAMPLE_TASKS)}] {task.instance_id} | '
        f'complexity={complexity["score"]}/{complexity["level"]} | '
        f'phase={ledger["final_phase"]} | gate={ledger["gate_status"]} | '
        f'tools={record["tool_calls"]} (repeat_max={trace_stats["max_repeat"]}) | '
        f'edit/compile/test={trace_stats["n_edit"]}/{trace_stats["n_compile"]}/{trace_stats["n_test"]} | '
        f'resolved={resolved} | elapsed={record["total_elapsed_seconds"]:.1f}s | '
        f'cost_usd={record["cost_usd"]} | tokens={record["total_tokens"]}'
    )

summary = _write_summary(summary_path, task_logs, effective_config)
submission_df = pd.DataFrame(predictions, columns=['id', 'prediction'])
task_log_df = pd.DataFrame(task_logs)
summary_view_columns = [
    'task_id', 'complexity_score', 'complexity_level', 'phase', 'gate_status',
    'tool_calls', 'max_repeated_call', 'edit_calls', 'compile_calls', 'test_calls',
    'verification_result', 'resolved', 'total_elapsed_seconds', 'cost_usd', 'total_tokens',
]
print(f'Per-task metrics saved to: {task_log_path}')
print(f'Canonical task results saved to: {task_results_path}')
print(f'Aggregate summary saved to: {summary_path}')
print(f'Full evaluator logs saved under: {task_log_dir}')
print('Notebook output is summary-only; full model/tool/file details remain in the saved log and trace files.')
print(task_log_df[[column for column in summary_view_columns if column in task_log_df.columns]].to_string(index=False))

# ---------------------------------------------------------------------------
# This module is not a standalone script.  run_pipeline.py (or an equivalent
# driver) executes it with exec() against a namespace that supplies the paths and
# the loaded task list, because the harness API is not importable in isolation.
# This module-level check also fires when the file is run directly.
# ---------------------------------------------------------------------------
_missing_namespace = sorted(
    name for name in (
        'AGENT_DIR', 'DATA_DIR', 'WORKING_DIR', 'TASKS_PATH',
        'GRAPH_DIR', 'EMBEDDINGS_DIR', 'models', 'adapters', 'tasks',
    )
    if globals().get(name) is None
)
if _missing_namespace:
    raise RuntimeError(
        'run_evaluation.py must be executed by run_pipeline.py, which injects the '
        f'shared namespace; missing {_missing_namespace}. '
        'Run `python run_pipeline.py --model-dir <dir>` instead.'
    )

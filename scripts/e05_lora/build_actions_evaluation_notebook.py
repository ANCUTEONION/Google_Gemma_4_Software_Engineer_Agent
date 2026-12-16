"""Build a small base/LoRA comparison with source-first CPU environment checks."""
import copy
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'notebook/e05-submission-fixed-task-lora-ablation.ipynb'
OUTPUT = ROOT / 'notebook/e05-017-native-actions-lora-evaluation.ipynb'
TRAINING_KERNEL = 'shenjiancong/e05-017-native-actions-lora'
DEFAULT_SUBMISSION = ('/kaggle/input/notebooks/' + TRAINING_KERNEL
                      + '/REPLACE_WITH_RUN_DIRECTORY/submission.zip')

CPU_RUNTIME_HELPERS = textwrap.dedent(r'''
import email.parser
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import zipfile
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename


def plan_cpu_runtime(wheelhouse_dir, supported_tags=None, installed_versions=None,
                     python_version=None):
    # swegemma.__init__ imports Evaluator and ADK broadly, but none of its
    # modules import the declared model-training libraries for verification.
    roots = ('swegemma', 'adk-submission', 'adk-eval-core', 'google-adk', 'google-genai', 'litellm')
    model_only = {'torchvision', 'transformers', 'tokenizers', 'safetensors', 'accelerate'}
    gpu_packages = {'torch', 'torchvision', 'torchaudio', 'vllm', 'triton',
                    'bitsandbytes', 'compressed-tensors', 'quack-kernels'}
    supported = set(sys_tags()) if supported_tags is None else set(supported_tags)
    installed = ({canonicalize_name(d.metadata['Name']): d.version
                  for d in importlib.metadata.distributions() if d.metadata['Name']}
                 if installed_versions is None else dict(installed_versions))
    python_version = python_version or platform.python_version()
    marker_env = default_environment()
    marker_env.update(python_version='.'.join(python_version.split('.')[:2]),
                      python_full_version=python_version, extra='')
    compatible, incompatible = {}, {}
    for path in sorted(Path(wheelhouse_dir).glob('*.whl')):
        # GPU packages never enter the install plan, even if tagged abi3.
        package = canonicalize_name(path.name.split('-', 1)[0])
        if package in gpu_packages or package.startswith(('nvidia-', 'flashinfer-', 'cutlass')):
            continue
        package, wheel_version, _, tags = parse_wheel_filename(path.name)
        if not supported.intersection(tags):
            incompatible.setdefault(package, []).append(path.name)
            continue
        with zipfile.ZipFile(path) as archive:
            metadata_path = next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            metadata = email.parser.BytesParser().parsebytes(archive.read(metadata_path))
        if metadata.get('Requires-Python') and not SpecifierSet(metadata['Requires-Python']).contains(python_version):
            incompatible.setdefault(package, []).append(path.name)
            continue
        if package in compatible:
            raise ValueError('Multiple compatible CPU wheels for ' + package)
        compatible[package] = (path, str(wheel_version), metadata)
    selected, host, issues, omitted = {}, {}, [], []
    pending = [(None, Requirement(name)) for name in roots]
    processed = set()
    while pending:
        parent, req = pending.pop(0)
        if req.marker and not req.marker.evaluate(marker_env):
            continue
        package = canonicalize_name(req.name)
        if (parent == 'swegemma' and package in model_only) or package in gpu_packages:
            omitted.append({'parent': parent, 'requirement': str(req),
                            'reason': 'Unused model dependency in CPU verification-only mode'})
            continue
        candidate = compatible.get(package)
        if candidate and req.specifier.contains(candidate[1]):
            path, wheel_version, metadata = candidate
            selected[package] = {'package': package, 'path': str(path), 'name': path.name,
                                 'version': wheel_version, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            if package not in processed:
                processed.add(package)
                pending.extend((package, Requirement(value)) for value in metadata.get_all('Requires-Dist', []))
        elif package in installed:
            host[package] = installed[package]
            if not req.specifier.contains(installed[package]):
                issues.append({'parent': parent, 'requirement': str(req), 'installed': installed[package]})
        else:
            issues.append({'parent': parent, 'requirement': str(req), 'installed': None})
    return {'roots': list(roots), 'wheels': list(selected.values()),
            'host_dependencies': host, 'dependency_issues': issues,
            'omitted_model_dependencies': omitted, 'incompatible_wheels': incompatible,
            'preserved_host_versions': {name: installed.get(name) for name in ('torch', 'torchvision', 'vllm')},
            'unavailable_roots': [name for name in roots if name not in selected and
                                  (name != 'litellm' or name not in host)]}
''').strip() + '\n'

CPU_RUNTIME_SETUP = CPU_RUNTIME_HELPERS + '\n' + textwrap.dedent(r'''
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

if any(name in sys.modules for name in ('adk_submission', 'swegemma', 'google.adk', 'litellm')):
    raise RuntimeError('Restart the session before reinstalling the official CPU verifier runtime')
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
WORKING_DIR = Path('/kaggle/working') / ('submission_inference_' + RUN_ID)
WORKING_DIR.mkdir(parents=True, exist_ok=False)
print('CPU control outputs:', WORKING_DIR)
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
WHEELHOUSE_DIR = choose_input(WHEELHOUSE_PATH,
    Path('/kaggle/input').rglob('gemma-4-developer-agent-wheelhouse'), 'WHEELHOUSE_PATH')
CPU_RUNTIME_PLAN = plan_cpu_runtime(WHEELHOUSE_DIR)
(WORKING_DIR / 'cpu_runtime_plan.json').write_text(
    json.dumps(CPU_RUNTIME_PLAN, indent=2), encoding='utf-8')
ENVIRONMENT = {
    'mode': 'cpu_verification_only', 'python': sys.version, 'platform': platform.platform(),
    'wheelhouse': str(WHEELHOUSE_DIR), 'matches_pinned_inference_environment': False,
    'inference_runtime_reference': {'python': '3.12', 'torch': '2.10.0'},
    'comparison_scope': 'Same official verifier, source-first execution, task inputs and patches; host Python/dependencies may differ',
    'runtime_plan': CPU_RUNTIME_PLAN, 'status': 'planning',
}

def save_cpu_environment():
    ENVIRONMENT['versions'] = {canonicalize_name(d.metadata['Name']): d.version
                               for d in importlib.metadata.distributions() if d.metadata['Name']}
    (WORKING_DIR / 'environment.json').write_text(
        json.dumps(ENVIRONMENT, indent=2), encoding='utf-8')

save_cpu_environment()
if CPU_RUNTIME_PLAN['unavailable_roots']:
    ENVIRONMENT['status'] = 'cpu_runtime_unavailable'
    save_cpu_environment()
    raise RuntimeError('cpu_runtime_unavailable: compatible official wheel or host distribution missing for '
                       + ', '.join(CPU_RUNTIME_PLAN['unavailable_roots'])
                       + '; see cpu_runtime_plan.json; use the pinned Python3.12 allocation without starting a model')
install_log = WORKING_DIR / 'wheelhouse_install.log'
with install_log.open('w', encoding='utf-8') as stream:
    completed = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
        '--no-deps', '--force-reinstall', *[row['path'] for row in CPU_RUNTIME_PLAN['wheels']]],
        stdout=stream, stderr=subprocess.STDOUT)
if completed.returncode:
    ENVIRONMENT['status'] = 'cpu_runtime_unavailable'
    save_cpu_environment()
    raise RuntimeError('cpu_runtime_unavailable: offline CPU dependency installation failed; see ' + str(install_log))
importlib.invalidate_caches()
# Check actual broad package imports in a fresh interpreter. Do not replace
# unsupported modules or alter official verifier behavior to make this pass.
probe_code = (
    'import json,sys; import swegemma,adk_submission,google.adk,litellm; '
    'from swegemma.harness.verification import verify_task; '
    'from swegemma.sandbox import SubprocessManager; '
    'import pytest,requests,httpx,rich,fastapi; '
    'print(json.dumps({"verifier_module":verify_task.__module__, '
    '"manager_class":SubprocessManager.__name__, '
    '"imported_model_modules":[n for n in ("torch","transformers","vllm") if n in sys.modules]}))'
)
probe_log = WORKING_DIR / 'cpu_runtime_import_probe.log'
with probe_log.open('w', encoding='utf-8') as stream:
    probe = subprocess.run([sys.executable, '-s', '-c', probe_code],
        stdout=stream, stderr=subprocess.STDOUT, timeout=180)
ENVIRONMENT['import_probe_exit_code'] = probe.returncode
ENVIRONMENT['status'] = 'ready' if probe.returncode == 0 else 'cpu_runtime_unavailable'
save_cpu_environment()
if probe.returncode:
    print(probe_log.read_text(encoding='utf-8', errors='replace')[-12000:])
    raise RuntimeError('cpu_runtime_unavailable: official CPU imports failed; see ' + str(probe_log)
                       + '; use the pinned Python3.12 allocation without starting a model')
print(json.dumps({'mode': ENVIRONMENT['mode'], 'python': sys.version,
    'torch_preserved': ENVIRONMENT['versions'].get('torch'),
    'installed_wheels': [row['name'] for row in CPU_RUNTIME_PLAN['wheels']],
    'dependency_issues': CPU_RUNTIME_PLAN['dependency_issues']}, indent=2))
''').strip() + '\n'

# These exact helpers are embedded in the notebook and exercised by CPU tests.
ENVIRONMENT_HELPERS = textwrap.dedent(r'''
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import re
import shlex
import time
import traceback
import xml.etree.ElementTree as ET


def fingerprint_task_inputs(tasks, data_dir, resolve_snapshot):
    root = Path(data_dir).resolve()
    files, rows = {}, []

    def record(path):
        if path is None:
            return None
        path = Path(path).resolve()
        name = path.relative_to(root).as_posix()
        if name not in files:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(2**20), b''):
                    digest.update(chunk)
            files[name] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
        return name

    record(root / 'tasks.jsonl')
    for task in tasks:
        snapshot, base, patch = resolve_snapshot(root / 'snapshots', task.instance_id, task.repo)
        row = {'task_id': task.instance_id, 'snapshot': record(snapshot),
               'base_snapshot': record(base), 'snapshot_patch': record(patch)}
        short, slug = task.repo.rsplit('/', 1)[-1], task.repo.replace('/', '_')
        commit = getattr(task, 'base_commit', None)
        names = ([short + '_' + commit, slug + '_' + commit] if commit else []) + [slug, short]
        # Record every existing candidate, including files that affect tool
        # availability; do not assume an uploaded Dataset version was pinned.
        row['graph_inputs'] = [record(root / 'graphs' / (name + '.json'))
                               for name in dict.fromkeys(names)
                               if (root / 'graphs' / (name + '.json')).is_file()]
        row['embedding_inputs'] = [record(root / 'embeddings' / (name + '.npz'))
                                   for name in dict.fromkeys(names)
                                   if (root / 'embeddings' / (name + '.npz')).is_file()]
        rows.append(row)
    return {'files': files, 'tasks': rows}


def install_source_first_execution(manager_class):
    # Preserve the concrete class name: official setup helpers intentionally
    # skip editable/dependency installation for SubprocessManager.
    if getattr(manager_class.exec, '_e05_source_first', False):
        return manager_class.exec._e05_origin_state
    original_exec = manager_class.exec
    origin_state = {'module': None, 'control': None}

    def source_first_exec(self, sandbox_id, command, *, timeout=None):
        prefix = 'export PYTHONPATH=/workspace/src:/workspace; '
        module = origin_state['module']
        if module and re.search(r'\bpytest\b', command):
            # Executed only for the CPU patch controls. Paths remain
            # virtual here so the official exec translates them per sandbox.
            script = (
                'import importlib,json; from pathlib import Path; '
                f'm=importlib.import_module({module!r}); '
                'p=Path(m.__file__).resolve(); ws=Path("/workspace").resolve(); '
                'assert p.is_relative_to(ws), f"Wrong source import: {p}"; '
                'print("LOCAL_SOURCE_IMPORT "+json.dumps({"module":m.__name__,"path":str(p)}))'
            )
            prefix += 'python3 -s -c ' + shlex.quote(script) + ' && '
        result = original_exec(self, sandbox_id, prefix + command, timeout=timeout)
        control = origin_state['control']
        junit = re.search(r'--junitxml(?:=|\s+)(/tmp/_swegemma_junit_[0-9a-f]+\.xml)\b', command)
        if control is not None and junit and re.search(r'\bpython3\s+-s\s+-m\s+pytest\b', command):
            # The official verifier only reads XML on exit zero, then removes
            # its sandbox in finally. Capture evidence before returning the
            # unchanged real pytest result, including for expected failures.
            control.update(sandbox_id=sandbox_id, pytest_command=command,
                           pytest_exit_code=result.exit_code,
                           pytest_status=getattr(result, 'status', None),
                           pytest_timed_out=getattr(result, 'timed_out', False))
            try:
                directory = Path(control['directory'])
                directory.mkdir(parents=True, exist_ok=True)
                for name in ('stdout', 'stderr'):
                    (directory / ('pytest_' + name + '.log')).write_text(
                        getattr(result, name, '') or '', encoding='utf-8')
                xml_result = original_exec(self, sandbox_id,
                    'cat ' + shlex.quote(junit.group(1)) + ' 2>/dev/null || true', timeout=30)
                (directory / 'junit.xml').write_text(xml_result.stdout or '', encoding='utf-8')
                control['junit_capture_exit_code'] = xml_result.exit_code
            except Exception:
                control['capture_error'] = traceback.format_exc()
        return result

    source_first_exec._e05_source_first = True
    source_first_exec._e05_origin_state = origin_state
    manager_class.exec = source_first_exec
    return origin_state


def control_test_requirements(task):
    # Official Task.__post_init__ normalizes these fields to tuple[str, ...].
    fail_to_pass = list(getattr(task, 'FAIL_TO_PASS', ()))
    pass_to_pass = list(getattr(task, 'PASS_TO_PASS', ()))
    source = 'task_node_lists'
    if not fail_to_pass and not pass_to_pass:
        fail_to_pass = _extract_test_functions_from_patch(task.test_patch)
        source = 'official_test_patch_function_fallback'
    return fail_to_pass, pass_to_pass, source


def patch_control_metrics(records, report):
    effective_ids = set(report['effective_task_ids'])
    effective = [row for row in records if row['task_id'] in effective_ids]
    resolved = sum(row['task_success'] for row in effective)
    raw_resolved = sum(row['task_success'] for row in records)
    return {
        'resolved_count': resolved,
        'resolution_rate': resolved / len(effective) if effective else None,
        'effective_completed_task_count': len(effective),
        'effective_selected_task_count': len(effective_ids),
        'effective_task_ids': report['effective_task_ids'],
        'excluded_non_discriminating_task_ids': [row['task_id'] for row in report['tasks']
                                                 if row['status'] == 'non_discriminating'],
        'raw_resolved_count': raw_resolved,
        'raw_resolution_rate': raw_resolved / len(records) if records else None,
    }


def classify_patch_control(task, mode, result, xml_content, capture=None):
    fail_to_pass, pass_to_pass, source = control_test_requirements(task)
    verdict = {'status': 'environment_invalid', 'reason': None,
               'required_nodes_source': source, 'fail_to_pass': fail_to_pass,
               'pass_to_pass': pass_to_pass, 'required_node_outcomes': {},
               'failed_fail_to_pass': [], 'non_required_skips': []}

    def invalid(reason):
        verdict['reason'] = reason
        return verdict

    if not fail_to_pass:
        return invalid('No FAIL_TO_PASS nodes available to establish discrimination')
    text = (result.test_output or '') + '\n' + (result.error or '')
    if re.search(r'ModuleNotFoundError|ImportError|ERROR collecting|collection failed|'
                 r'errors? during collection|TimeoutExpired|timed out', text, re.IGNORECASE):
        return invalid('Import, collection, or timeout failure in control output')
    if result.test_exit_code not in (0, 1) or (capture and (
            capture.get('pytest_timed_out') or capture.get('pytest_status') == 'timeout'
            or capture.get('capture_error') or capture.get('junit_capture_exit_code', 0) != 0)):
        return invalid('Control execution or JUnit capture failed')
    if result.error:
        return invalid('Official verifier error: ' + result.error)
    if not xml_content or not xml_content.strip():
        return invalid('Missing or empty JUnit XML report')
    try:
        root = ET.fromstring(xml_content)
        suites = [root] if root.tag == 'testsuite' else list(root.findall('.//testsuite'))
        cases = list(root.iter('testcase'))
        total = sum(int(s.get('tests', '0')) for s in suites)
        if not suites or not cases or total <= 0:
            return invalid('Zero tests or missing testsuite in JUnit XML')
        if total != len(cases):
            return invalid('JUnit testcase count disagrees with suite totals')
        if any(int(s.get('errors', '0')) for s in suites):
            return invalid('Errors in JUnit XML')
    except (ET.ParseError, ValueError) as error:
        return invalid('Malformed JUnit XML report: ' + str(error))

    outcomes, skipped = [], []
    for case in cases:
        state = ('error' if case.find('error') is not None else
                 'skipped' if case.find('skipped') is not None else
                 'failure' if case.find('failure') is not None else 'passed')
        if state == 'error':
            return invalid('Error testcase in JUnit XML')
        name, classname = case.get('name', ''), case.get('classname', '')
        if not name:
            return invalid('Unnamed JUnit testcase')
        outcomes.append((classname, name, state))
        if state == 'skipped':
            skip = case.find('skipped')
            skipped.append({'classname': classname, 'name': name,
                            'reason': skip.get('message', '') or (skip.text or '')})
    verdict['testcase_counts'] = {state: sum(row[2] == state for row in outcomes)
                                  for state in ('passed', 'failure', 'skipped')}
    if sum(int(s.get('failures', '0')) for s in suites) != verdict['testcase_counts']['failure']:
        return invalid('JUnit failure count disagrees with testcase outcomes')
    if sum(int(s.get('skipped', '0')) for s in suites) != verdict['testcase_counts']['skipped']:
        return invalid('JUnit skipped count disagrees with testcase outcomes')

    def canonical(node):
        # Normalize pytest file/class node IDs and JUnit's dotted classname.
        head, bracket, parameter = node.partition('[')
        return (head.replace('\\', '/').replace('.py::', '::').replace('/', '.').replace('::', '.')
                + bracket + parameter)

    def matches(classname, name, requirement):
        req = canonical(requirement)
        node = (classname + '.' if classname else '') + name
        if '.' in req.split('[', 1)[0]:
            # Preserve qualified file/class identity; the official short-name
            # matcher alone would accept an unrelated same-named testcase.
            return node == req or ('[' not in req and node.split('[', 1)[0] == req)
        if '[' in req:
            return name == req
        return _node_matches_requirement(name, requirement, requirement, requirement)

    for requirement in fail_to_pass + pass_to_pass:
        states = [state for cls, name, state in outcomes if matches(cls, name, requirement)]
        verdict['required_node_outcomes'][requirement] = states
        if not states:
            return invalid('Required test node did not execute: ' + requirement)
        if 'skipped' in states:
            return invalid('Required test node was skipped: ' + requirement)
    # Existing platform/version-specific tests may legitimately skip. Only
    # mandatory nodes establish whether these patches discriminate the task.
    verdict['non_required_skips'] = skipped
    if any(state != 'passed' for req in pass_to_pass
           for state in verdict['required_node_outcomes'][req]):
        return invalid('PASS_TO_PASS regression')
    failed = [req for req in fail_to_pass if 'failure' in verdict['required_node_outcomes'][req]]
    verdict['failed_fail_to_pass'] = failed
    failures = verdict['testcase_counts']['failure']
    if mode == 'gold':
        valid, reason = _validate_junit_xml(xml_content, tuple(fail_to_pass), tuple(pass_to_pass), task.test_patch)
        if result.resolved is not True or result.test_exit_code != 0 or failures or not valid:
            return invalid(reason or 'Gold patch did not resolve with all required tests passing')
        verdict.update(status='passed', reason='Gold patch passed all required tests')
    elif result.test_exit_code == 0 and not failures and result.resolved is True:
        verdict.update(status='non_discriminating', reason='Empty patch passed all required tests')
    elif result.test_exit_code == 1 and failed:
        verdict.update(status='passed', reason='Empty patch executed failing FAIL_TO_PASS tests')
    else:
        return invalid('Empty patch did not demonstrate a target assertion failure')
    return verdict


async def run_reference_preflight(tasks, config, working_dir, manager, origin_state,
                                  verify_task, resolve_snapshot, input_fingerprints=None,
                                  runtime_environment=None):
    # Each official verify_task call creates a fresh sandbox. Public reference
    # patches are used here only, never in a model request or agent workspace.
    output = Path(working_dir) / 'reference_preflight'
    output.mkdir(parents=True, exist_ok=True)
    reference_config = copy.copy(config)
    reference_config.results_dir = output
    report = {'passed': False, 'status': 'checking', 'agent_evaluation': False,
              'purpose': 'independent_empty_and_gold_patch_cpu_controls', 'tasks': [],
              'reference_patches_sent_to_agent': False, 'effective_task_ids': [],
              'effective_denominator': 0, 'input_fingerprints': input_fingerprints,
              'runtime_environment': runtime_environment}
    if input_fingerprints is not None:
        report['input_fingerprints_sha256'] = hashlib.sha256(
            json.dumps(input_fingerprints, sort_keys=True).encode('utf-8')).hexdigest()

    def save():
        (output / 'environment_preflight.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    try:
        for task in tasks:
            safe_id = task.instance_id.replace('/', '__')
            row = {'task_id': task.instance_id, 'repo': task.repo, 'controls': {},
                   'patch_sha256': {name: hashlib.sha256(value.encode('utf-8')).hexdigest()
                       for name, value in (('empty', ''), ('gold', task.patch), ('test_patch', task.test_patch))}}
            report['tasks'].append(row)
            for mode, patch in (('empty', ''), ('gold', task.patch)):
                directory = output / safe_id / mode
                directory.mkdir(parents=True, exist_ok=True)
                for name in ('junit.xml', 'pytest_stdout.log', 'pytest_stderr.log'):
                    (directory / name).unlink(missing_ok=True)
                capture = {'directory': directory}
                origin_state['control'] = capture
                try:
                    if not task.patch.strip():
                        raise ValueError('A public reference patch is required for CPU controls')
                    module = {'psf/requests': 'requests', 'fastapi/fastapi': 'fastapi',
                              'textualize/rich': 'rich', 'encode/httpx': 'httpx'}.get(task.repo.lower())
                    if module is None:
                        raise ValueError('Add an explicit source-import check for repository ' + task.repo)
                    origin_state['module'] = module
                    snapshot, base_snapshot, snapshot_patch = resolve_snapshot(
                        config.snapshots_dir, task.instance_id, task.repo)
                    result = await verify_task(manager, reference_config, task, snapshot,
                        agent_patch=patch, agent_error=None, trace=None,
                        start_time=time.perf_counter(), base_snapshot_path=base_snapshot,
                        patch_path=snapshot_patch)
                    raw = (result.model_dump(mode='json') if hasattr(result, 'model_dump') else vars(result))
                    text = result.test_output or ''
                    xml_path = directory / 'junit.xml'
                    xml = xml_path.read_text(encoding='utf-8') if xml_path.is_file() else ''
                    control = classify_patch_control(task, mode, result, xml, capture)
                    control.update(resolved=result.resolved, test_exit_code=result.test_exit_code,
                                   error=result.error)
                except Exception:
                    text = traceback.format_exc()
                    raw = {'error': text}
                    control = {'status': 'environment_invalid', 'reason': text,
                               'resolved': False, 'test_exit_code': None, 'error': text}
                finally:
                    origin_state['control'] = None
                (directory / 'test_output.log').write_text(text, encoding='utf-8')
                (directory / 'result.json').write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
                control.update({key: value for key, value in capture.items() if key != 'directory'})
                control['artifacts'] = {name: str(directory / name) for name in (
                    'test_output.log', 'result.json', 'junit.xml', 'pytest_stdout.log', 'pytest_stderr.log')}
                row['controls'][mode] = control
                save()
            empty, gold = row['controls']['empty'], row['controls']['gold']
            row['status'] = ('environment_invalid' if gold['status'] != 'passed' or
                             empty['status'] == 'environment_invalid' else empty['status'])
            if (empty.get('sandbox_id') and empty.get('sandbox_id') == gold.get('sandbox_id')):
                row.update(status='environment_invalid', reason='Controls reused a sandbox')
            row['passed'] = row['status'] != 'environment_invalid'
            if row['status'] == 'passed':
                report['effective_task_ids'].append(task.instance_id)
            report['effective_denominator'] = len(report['effective_task_ids'])
            save()
        if any(row['status'] == 'environment_invalid' for row in report['tasks']):
            report['status'] = 'environment_invalid'
            save()
            raise RuntimeError('environment_invalid: CPU empty/gold patch controls failed; inspect ' + str(output))
        report.update(passed=True, status='passed')
        save()
        return report
    finally:
        origin_state['module'] = None
        origin_state['control'] = None
        manager.cleanup_all()
''').strip() + '\n'

ENVIRONMENT_PREFLIGHT = textwrap.dedent('''
REFERENCE_ENVIRONMENT_VERIFIED = False
from concurrent.futures import ThreadPoolExecutor
from swegemma.config import EvalConfig
from swegemma.sandbox import SubprocessManager
from swegemma.deduplication import resolve_task_snapshot_paths
from swegemma.harness.verification import (
    verify_task, _extract_test_functions_from_patch, _node_matches_requirement, _validate_junit_xml)

TASK_INPUT_FINGERPRINTS = fingerprint_task_inputs(SAMPLE_TASKS, DATA_DIR, resolve_task_snapshot_paths)
(WORKING_DIR / 'task_input_fingerprints.json').write_text(
    json.dumps(TASK_INPUT_FINGERPRINTS, indent=2), encoding='utf-8')
INPUT_MANIFEST['task_inputs_sha256'] = hashlib.sha256(
    json.dumps(TASK_INPUT_FINGERPRINTS, sort_keys=True).encode('utf-8')).hexdigest()
ORIGIN_STATE = install_source_first_execution(SubprocessManager)
REFERENCE_CONFIG = EvalConfig(
    tasks_path=TASKS_PATH, snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=WORKING_DIR / 'reference_preflight', submission_dir=AGENT_DIR,
    models=None, sandbox='subprocess', wheels_dir=DATA_DIR / 'wheels',
    timeout_seconds=int(eval_effective['timeout_seconds']),
    verification_timeout_seconds=int(eval_effective['timeout_seconds']),
    limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
    verbose=False,
)
# IPython already runs an event loop; use a separate thread for asyncio.run.
with ThreadPoolExecutor(max_workers=1) as reference_pool:
    REFERENCE_ENVIRONMENT_REPORT = reference_pool.submit(asyncio.run,
        run_reference_preflight(SAMPLE_TASKS, REFERENCE_CONFIG, WORKING_DIR,
            SubprocessManager(timeout_seconds=int(eval_effective['timeout_seconds'])),
            ORIGIN_STATE, verify_task, resolve_task_snapshot_paths, TASK_INPUT_FINGERPRINTS,
            ENVIRONMENT)).result()
REFERENCE_ENVIRONMENT_VERIFIED = REFERENCE_ENVIRONMENT_REPORT['passed'] is True
INPUT_MANIFEST['evaluation_environment'] = {
    'source_first_pythonpath': '/workspace/src:/workspace',
    'reference_preflight_passed': REFERENCE_ENVIRONMENT_VERIFIED,
    'patch_controls': 'independent_empty_and_gold',
    'effective_task_ids': REFERENCE_ENVIRONMENT_REPORT['effective_task_ids'],
    'effective_denominator': REFERENCE_ENVIRONMENT_REPORT['effective_denominator'],
    'reference_report': str(WORKING_DIR / 'reference_preflight/environment_preflight.json'),
    'reference_patches_sent_to_agent': False,
    'runtime_environment_report': str(WORKING_DIR / 'environment.json'),
    'cpu_verification_only': CONTROL_ONLY,
}
INPUT_MANIFEST['control_only'] = CONTROL_ONLY
(WORKING_DIR / 'input_manifest.json').write_text(
    json.dumps(INPUT_MANIFEST, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(REFERENCE_ENVIRONMENT_REPORT, ensure_ascii=False, indent=2))
''').strip() + '\n'


def kernel_metadata(use_lora=True, control_only=False):
    """CLI metadata reuses the working Python3.12 inference image, not training's."""
    metadata = json.loads((ROOT / 'notebook/e05-submission-fixed-task-inference-kaggle/kernel-metadata.json').read_text(encoding='utf-8'))
    mode = 'lora' if use_lora else 'base'
    metadata.update(id='shenjiancong/e05-native-actions-evaluation-' + mode,
                    title='E05 Native Actions Evaluation ' + mode.title(),
                    code_file=OUTPUT.name, is_private=True,
                    # Exact server-returned image of the working inference v3.
                    # The public registry alias is silently replaced on push.
                    docker_image='gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461',
                    dataset_sources=['metric/gemma-4-developer-agent-wheelhouse'],
                    kernel_sources=[TRAINING_KERNEL])
    if control_only:
        metadata.update(id='shenjiancong/e05-native-actions-cpu-patch-controls',
                        title='E05 Native Actions CPU Patch Controls',
                        enable_gpu=False, model_sources=[])
        metadata.pop('machine_shape', None)
    return metadata


def build_notebook(output=OUTPUT, use_lora=True, submission_path=DEFAULT_SUBMISSION,
                   control_only=False):
    if type(use_lora) is not bool:
        raise ValueError('use_lora must be a boolean')
    if type(control_only) is not bool:
        raise ValueError('control_only must be a boolean')
    book = copy.deepcopy(json.loads(SOURCE.read_text(encoding='utf-8')))

    def text(index):
        return ''.join(book['cells'][index]['source'])

    def put(index, source):
        book['cells'][index]['source'] = source.splitlines(keepends=True)

    put(0, '''# E05 0.17 · Native Actions LoRA · 小规模对照

先训练，再在此 Notebook 测试，通过后再考虑官方提交。本文件不训练、不自动提交。
沿用原 E05 配置、提示词、任务顺序、采样与预算；仅切换 LoRA。
先在 CPU 两个独立沙箱验证空补丁和公开参考补丁，检查源码导入路径与必需测试节点。
环境无效则在加载模型前停止；空补丁通过的题标为 non_discriminating 并排除出有效分母。
参考补丁仅用于环境预检，不进入模型上下文或 agent 工作区。

Inputs：比赛数据、官方 Wheelhouse、Google Gemma4 **w4a16-ct V2**，以及
`shenjiancong/e05-017-native-actions-lora` 的 Notebook Output。
无需将训练输出另建 Dataset。把首格 SUBMISSION_ZIP 改为该输出中实际运行目录的
`submission.zip` 完整路径。显式填写 ZIP 路径，避免多个运行/备份目录被误选。

GPU L4×4、Internet Off、沿用已验证的 07-01 Original/Python3.12 推理环境。
默认 USE_LORA=True；换为 False 后在新会话跑同五题，进行配对比较。
CONTROL_ONLY=True 时只运行 CPU 双对照，跳过模型、服务、推理和停止服务各格；无需模型 Input。
''')
    settings = text(1).replace('USE_LORA = False', 'USE_LORA = ' + str(use_lora), 1)
    settings = 'CONTROL_ONLY = ' + str(control_only) + '\n' + settings
    if control_only:
        settings = settings.replace('TASK_COUNT = 5', 'TASK_COUNT = 10', 1)
    settings = '\n'.join('SUBMISSION_ZIP = ' + repr(str(submission_path))
                         if line.startswith('SUBMISSION_ZIP = ') else line
                         for line in settings.splitlines()) + '\n'
    put(1, settings)
    if control_only:
        put(3, '## 1. CPU 验证器依赖（不安装模型/GPU wheels）\n\n'
               '使用兼容的官方纯 Python/CPU wheels 与宿主依赖，不要求 torch 2.10。\n'
               '环境与原 Python3.12 推理环境不同，完整版本和依赖差异写入 environment.json。\n'
               '宽导入检查或真实测试不兼容时保留证据并停止，不启动模型。\n')
        put(4, CPU_RUNTIME_SETUP)
    # CPU control jobs still validate and fingerprint the exact submission
    # budgets, but do not require or discover model weights.
    setup = text(6)
    model_start = setup.index('    MODEL_PATH = choose_input(')
    model_end = setup.index('    EVAL_CONFIG_PATH = ', model_start)
    setup = (setup[:model_start] + '    MODEL_PATH = None\n    if not CONTROL_ONLY:\n'
             + textwrap.indent(setup[model_start:model_end], '    ') + setup[model_end:])
    put(6, setup)
    put(8, "if not globals().get('REFERENCE_ENVIRONMENT_VERIFIED'):\n"
           "    raise RuntimeError('environment_invalid: run reference CPU preflight before loading the model')\n"
           + text(8))
    put(11, '''## 5. 相同五题推理与官方 Phase 2 验证

CPU 空补丁/参考补丁双对照已通过；Phase1 与 Phase2 均优先导入当前沙箱源码。
保留旧 Notebook 的日志、测试输出、补丁与指标，不改变 agent 提示词和预算。
这些固定题已用于诊断，不能作为独立泛化验证集，也不等于官方排行榜得分。
''')
    evaluation = text(12).replace(
        "'verification_environment': 'official public data subprocess; no dependency repairs applied'",
        "'verification_environment': 'source-first subprocess; independent empty/gold CPU controls passed'")
    evaluation = evaluation.replace(
        "        'resolved_count':sum(record['task_success'] for record in records),\n"
        "        'resolution_rate':sum(record['task_success'] for record in records)/len(records) if records else 0.0,",
        "        **patch_control_metrics(records, REFERENCE_ENVIRONMENT_REPORT),")
    evaluation = evaluation.replace(
        "print(f'Task success: {summary[\"resolved_count\"]}/{summary[\"completed_task_count\"]} '\n"
        "      f'({summary[\"resolution_rate\"]:.1%}); official leaderboard scoring was not run.')",
        "print('Effective task success:', summary['resolved_count'], '/', summary['effective_completed_task_count'],\n"
        "      'rate:', summary['resolution_rate'], '; official leaderboard scoring was not run.')")
    put(12, evaluation)
    for index in (8, 10, 12, 14):
        put(index, 'if not CONTROL_ONLY:\n' + textwrap.indent(text(index), '    '))
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
    environment_cells = [
        {'cell_type': 'markdown', 'id': 'actions-reference-info', 'metadata': {}, 'source': [
            '## 2b. 源码优先导入与独立 CPU 环境预检\n',
            '\n',
            '官方 subprocess 模式不做 editable 安装，原 PYTHONPATH 也不含 src。\n',
            '本格统一设置 /workspace/src:/workspace，防止导入宿主已安装的 Requests。\n',
            '每题空补丁和参考补丁分别调用官方验证器，使用相同 test_patch 与全新沙箱。\n',
            '保存 pytest 原始结果、JUnit XML、日志、补丁哈希与输入指纹；查看 reference_preflight/。\n',
            '环境错误标为 environment_invalid，在加载模型前停止；空补丁通过的题排除出有效分母。\n']},
        {'cell_type': 'code', 'id': 'actions-reference-preflight', 'metadata': {},
         'source': (ENVIRONMENT_HELPERS + '\n' + ENVIRONMENT_PREFLIGHT).splitlines(keepends=True),
         'execution_count': None, 'outputs': []},
    ]
    book['cells'][7:7] = environment_cells
    # KernelVersion sourceId is numeric. Until the remote version ID is known,
    # attach the training output through CLI kernel_sources or the Input UI.
    book['metadata']['e05_native_actions_evaluation'] = {
        'training_kernel': TRAINING_KERNEL, 'use_lora': use_lora,
        'control_only': control_only, 'patch_controls': 'independent_empty_and_gold',
        'reference_patches_sent_to_agent': False,
    }
    book['metadata']['kaggle']['dataSources'] = [
        item for item in book['metadata']['kaggle'].get('dataSources', [])
        if item.get('sourceType') != 'datasetVersion' or item.get('sourceId') == 20645374
    ]
    if control_only:
        book['metadata']['kaggle'].update(isGpuEnabled=False, accelerator='none')
        book['metadata']['kaggle']['dataSources'] = [
            item for item in book['metadata']['kaggle']['dataSources']
            if item.get('sourceType') != 'modelInstanceVersion'
        ]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    print(build_notebook())

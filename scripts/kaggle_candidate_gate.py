"""Check the fixed ten-task candidate, then submit its pinned Kaggle output once.

Usage: python scripts/kaggle_candidate_gate.py CONFIG.json [--once | --run]
The default --once reads only. --run holds a local lock and checks every 60s.
Evidence embeds raw input_manifest, summary, environment, server_startup and
payload_integrity objects, plus schema_version=1, kernel_ref and the SHA256 of
the root output submission.zip. No notebook push or harness change is made.
"""

import argparse
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time


TASK_IDS = ['fastapi_14986', 'requests_7427', 'requests_7315', 'requests_7309',
            'requests_7205', 'rich_4077', 'rich_4079', 'rich_4076', 'rich_4075',
            'fastapi_14258']
PAYLOAD_FILES = {'agent.yaml', 'eval_config.yaml', 'configs/sampling.yaml', 'prompts/system.md'}
INPUTS_SHA256 = '9179f47abee799df067c28cf3dbb389b3c0349fe0097cb2785a17465b3a265be'
ENV_PACKAGES = {'torch', 'transformers', 'vllm', 'swegemma', 'adk-submission', 'google-adk', 'litellm'}


class GateError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_config(config):
    require(config.get('competition') == 'gemma-4-developer-agent', 'Wrong competition.')
    require(type(config.get('wait_submission_ref')) is int and config['wait_submission_ref'] == 58727334,
            'Pin the approved predecessor submission ID 58727334.')
    require(re.fullmatch(r'shenjiancong/[a-zA-Z0-9_-]+/[1-9][0-9]*', config.get('candidate_kernel_ref', '')),
            'Use a pinned shenjiancong/slug/version-number candidate.')
    require(config.get('task_ids') == TASK_IDS, 'Use the exact ordered baseline ten tasks.')
    require(config.get('baseline_resolved') == 4 and config.get('baseline_elapsed_seconds') == 2635.3
            and config.get('max_time_ratio') == 1.1, 'Approved gate is >4 resolved and <=2635.3*1.10 seconds.')
    hashes = config.get('candidate_payload_sha256', {})
    require(isinstance(hashes, dict) and set(hashes) == PAYLOAD_FILES, 'Candidate must contain the exact four runtime files.')
    for value in [config.get('candidate_zip_sha256'), *hashes.values()]:
        require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid candidate SHA256.')
    for key in ('evidence_path', 'state_path'):
        require(isinstance(config.get(key), str) and Path(config[key]).is_absolute(), key + ' must be absolute.')
    require(config['evidence_path'] != config['state_path'], 'Evidence and state paths must differ.')
    versions = config.get('expected_environment_versions', {})
    require(isinstance(versions, dict) and set(versions) == ENV_PACKAGES
            and all(isinstance(v, str) and v for v in versions.values()), 'Pin all seven runtime package versions.')
    for key in ('expected_model_source', 'expected_machine_shape', 'expected_docker_image'):
        require(isinstance(config.get(key), str) and bool(config[key]), 'Missing ' + key)


def evaluate_evidence(config, evidence):
    require(evidence.get('schema_version') == 1, 'Unsupported evidence schema.')
    require(evidence.get('kernel_ref') == config['candidate_kernel_ref'], 'Evidence belongs to another candidate version.')
    zip_hash = config['candidate_zip_sha256']
    require(evidence.get('submission_zip_sha256') == zip_hash, 'Final output ZIP hash mismatch.')
    manifest = evidence.get('input_manifest', {})
    require(manifest.get('selected_task_ids') == TASK_IDS, 'Manifest task order mismatch.')
    require(manifest.get('submission_sha256') == zip_hash, 'Input ZIP hash mismatch.')
    for key in ('source_payload_sha256', 'payload_sha256'):
        require(manifest.get(key) == config['candidate_payload_sha256'], key + ' mismatch.')
    require(manifest.get('use_lora') is False, 'LoRA must be disabled.')
    for key in ('source_root_adapter', 'root_adapter'):
        require(key in manifest and manifest[key] is None, key + ' must be null.')
    for key in ('source_adapters', 'adapters'):
        require(manifest.get(key) == [], key + ' must be empty.')
    require(manifest.get('adapter_configs') == {}, 'Unexpected adapter configuration.')
    require(manifest.get('model') == config['expected_model_source'], 'Runtime model source mismatch.')
    require(manifest.get('task_inputs_sha256') == INPUTS_SHA256, 'Task input fingerprint differs from baseline.')
    execution = manifest.get('evaluation_environment', {})
    require(execution.get('source_first_pythonpath') == '/workspace/src:/workspace'
            and execution.get('reference_preflight_passed') is True
            and execution.get('reference_patches_sent_to_agent') is False,
            'Source-first verification preflight is not established.')
    require(evidence.get('environment', {}).get('versions') == config['expected_environment_versions'],
            'Runtime package versions mismatch.')
    server = evidence.get('server_startup', {})
    gpus = server.get('gpus', [])
    require(server.get('status') == 'started' and isinstance(gpus, list) and len(gpus) == 4
            and all(isinstance(g, str) and re.fullmatch(r'(NVIDIA )?L4', g) for g in gpus)
            and type(server.get('tp')) is int and server['tp'] == 4,
            'Expected a successful four-L4, TP=4 server startup.')
    require(server.get('use_lora') is False and server.get('enable_lora') is False
            and server.get('adapters') == [], 'Server must run without LoRA.')
    integrity = evidence.get('payload_integrity', {})
    require(integrity.get('unchanged') is True and integrity.get('use_lora') is False
            and integrity.get('actual_sha256') == config['candidate_payload_sha256'],
            'Effective runtime payload changed during evaluation.')
    summary = evidence.get('summary', {})
    execution_config = summary.get('configuration', {})
    require(execution_config.get('input_manifest') == manifest
            and execution_config.get('selected_task_ids') == TASK_IDS
            and execution_config.get('use_lora') is False
            and execution_config.get('adapter_manifest') == [], 'Summary configuration mismatch.')
    for key in ('evaluation', 'sampling'):
        require(execution_config.get(key) == manifest.get(key), 'Summary ' + key + ' mismatch.')
    tasks = summary.get('tasks', [])
    require(isinstance(tasks, list) and [t.get('task_id') for t in tasks] == TASK_IDS,
            'Summary must contain exactly the ordered ten tasks.')
    elapsed = Decimal('0')
    resolved = 0
    for task in tasks:
        value = task.get('total_elapsed_seconds')
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                'Invalid per-task total_elapsed_seconds.')
        elapsed += Decimal(str(value))
        resolved += task.get('resolved') is True and task.get('verification_result') == 'passed'
    require(summary.get('selected_task_count') == summary.get('completed_task_count') == 10
            and summary.get('resolved_count') == resolved, 'Summary counts differ from the actual task rows.')
    maximum = Decimal(str(config['baseline_elapsed_seconds'])) * Decimal(str(config['max_time_ratio']))
    require(resolved > config['baseline_resolved'], f'Candidate resolved {resolved}/10; must exceed 4.')
    require(elapsed <= maximum, f'Candidate took {elapsed}s; maximum is {maximum}s.')
    return {'resolved': resolved, 'total_elapsed_seconds': float(elapsed), 'max_elapsed_seconds': float(maximum)}


def save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.new')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def state_lock(state_path):
    import msvcrt

    path = Path(state_path).with_suffix('.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if not path.stat().st_size:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def status_name(value):
    return getattr(value, 'name', value)


def check_once(config, runner, allow_submit=False):
    """One check; caller must hold state_lock for the entire --run lifetime."""
    validate_config(config)
    config_hash = digest_object(config)
    state_path = Path(config['state_path'])
    state = read_json(state_path) if state_path.exists() else {'config_sha256': config_hash, 'phase': 'waiting'}
    require(state.get('config_sha256') == config_hash, 'Configuration changed; do not reset an armed submission state.')
    if state.get('phase') == 'submitted':
        return state
    require(state.get('phase') not in ('submitting', 'uncertain'),
            'Submission outcome is uncertain. Reconcile Kaggle before any further submission; no automatic retry.')
    if allow_submit and not state_path.exists():
        save_state(state_path, state)
    evidence_path = Path(config['evidence_path'])
    if not evidence_path.exists():
        if not allow_submit:
            return {'phase': 'waiting_evidence'}
        candidate = runner.candidate(config['candidate_kernel_ref'])
        kernel_status = status_name(candidate.get('status'))
        if kernel_status in ('QUEUED', 'RUNNING'):
            return {'phase': 'waiting_kernel'}
        require(kernel_status == 'COMPLETE' and not candidate.get('failure_message'),
                'Candidate notebook did not complete successfully.')
        raw_evidence = runner.output_bytes(config['candidate_kernel_ref'], 'pilot_evidence.json')
        downloaded = json.loads(raw_evidence)
        require(downloaded.get('kernel_ref') == config['candidate_kernel_ref'], 'Downloaded evidence version mismatch.')
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = evidence_path.with_suffix('.download')
        temporary.write_bytes(raw_evidence)
        temporary.replace(evidence_path)
    evidence = read_json(evidence_path)
    metrics = evaluate_evidence(config, evidence)
    evidence_hash = digest_object(evidence)
    if state.get('evidence_sha256'):
        require(state['evidence_sha256'] == evidence_hash, 'Evidence changed after the gate was armed.')
    elif allow_submit:
        state['evidence_sha256'] = evidence_hash
        save_state(state_path, state)
    require(runner.username == config['candidate_kernel_ref'].split('/')[0], 'Authenticated account differs from candidate owner.')
    candidate = runner.candidate(config['candidate_kernel_ref'])
    version = int(config['candidate_kernel_ref'].split('/')[2])
    require(candidate.get('ref') == config['candidate_kernel_ref'] and candidate.get('version_number') == version,
            'Kaggle returned another saved candidate version.')
    metadata = candidate.get('metadata', {})
    require(metadata.get('machine_shape') == config['expected_machine_shape']
            and metadata.get('docker_image') == config['expected_docker_image']
            and metadata.get('enable_gpu') is True and metadata.get('enable_internet') is False,
            'Saved candidate runtime metadata mismatch.')
    if 'expected_model_sources' in config:
        require(metadata.get('model_sources') == config['expected_model_sources'], 'Saved model inputs mismatch.')
    kernel_status = status_name(candidate.get('status'))
    if kernel_status in ('QUEUED', 'RUNNING'):
        return {'phase': 'waiting_kernel', **metrics}
    require(kernel_status == 'COMPLETE' and not candidate.get('failure_message'), 'Candidate notebook did not complete successfully.')
    require(runner.output_sha256(config['candidate_kernel_ref'], 'pilot_evidence.json')
            == hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
            'Local evidence differs from the pinned online output.')
    predecessor = runner.submission(config['wait_submission_ref'])
    require(predecessor.ref == config['wait_submission_ref'], 'Kaggle returned another competition submission.')
    predecessor_status = status_name(predecessor.status)
    if predecessor_status == 'PENDING':
        return {'phase': 'waiting_score', **metrics}
    require(predecessor_status == 'COMPLETE' and not predecessor.error_description,
            'Predecessor failed or has an unknown terminal status.')
    score = predecessor.public_score
    try:
        numeric_score = Decimal(str(score))
    except InvalidOperation:
        raise GateError('Predecessor has no numeric public score.') from None
    require(numeric_score.is_finite(), 'Predecessor has no finite public score.')
    rows = runner.submissions(config['competition'])
    require(any(row.ref == config['wait_submission_ref'] for row in rows), 'Predecessor is absent from the configured competition.')
    for row in rows:
        name = status_name(row.status)
        require(name in ('PENDING', 'COMPLETE', 'ERROR'), 'Unknown competition submission status.')
        if row.ref != config['wait_submission_ref'] and name == 'PENDING':
            return {'phase': 'waiting_other_submission', 'blocking_submission_ref': row.ref, **metrics}
    require(runner.output_sha256(config['candidate_kernel_ref'], 'submission.zip') == config['candidate_zip_sha256'],
            'Pinned root output submission.zip differs from the evaluated candidate.')
    require(runner.remaining(config['competition']) > 0, 'No competition submission allowance remains.')
    if not allow_submit:
        return {'phase': 'ready', 'predecessor_public_score': str(score), **metrics}
    state.update(phase='submitting', candidate_kernel_ref=config['candidate_kernel_ref'],
                 candidate_zip_sha256=config['candidate_zip_sha256'], predecessor_public_score=str(score), **metrics)
    state['message'] = f"40calls-ten-{config_hash[:12]}-{int(time.time())}"
    save_state(state_path, state)
    owner, slug, _ = config['candidate_kernel_ref'].split('/')
    try:
        response = runner.submit(config['competition'], owner + '/' + slug, version, 'submission.zip', state['message'])
        require(type(response.ref) is int and response.ref > 0, 'No valid competition submission ID was returned.')
    except Exception as error:
        state['phase'] = 'uncertain'
        # Preserve intent, but never log request URLs, credentials or raw network responses.
        state['error_type'] = type(error).__name__
        save_state(state_path, state)
        raise GateError('Submission outcome is uncertain; no automatic retry. Check the saved message on Kaggle.') from None
    state.update(phase='submitted', submission_ref=response.ref)
    save_state(state_path, state)
    return state


class KaggleRunner:
    def __init__(self, api):
        self.api = api
        self.username = api.get_config_value(api.CONFIG_NAME_USER)

    def candidate(self, ref):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest

        owner, slug, version = ref.split('/')
        request, status_request = ApiGetKernelRequest(), ApiGetKernelSessionStatusRequest()
        for item in (request, status_request):
            item.user_name, item.kernel_slug, item.version_label = owner, slug, 'v' + version
        with self.api.build_kaggle_client() as client:
            service = client.kernels.kernels_api_client
            metadata = service.get_kernel(request).metadata
            status = service.get_kernel_session_status(status_request)
        return {'ref': ref, 'version_number': metadata.current_version_number,
                'status': status.status, 'failure_message': status.failure_message,
                'metadata': {**{key: getattr(metadata, key) for key in
                              ('machine_shape', 'docker_image', 'enable_gpu', 'enable_internet')},
                             'model_sources': list(metadata.model_data_sources)}}

    def submission(self, ref):
        from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionRequest

        request = ApiGetSubmissionRequest()
        request.ref = ref
        with self.api.build_kaggle_client() as client:
            return client.competitions.competition_api_client.get_submission(request)

    def submissions(self, competition):
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest

        rows, token = [], ''
        with self.api.build_kaggle_client() as client:
            while True:
                request = ApiListSubmissionsRequest()
                request.competition_name, request.page_size, request.page_token = competition, 100, token
                response = client.competitions.competition_api_client.list_submissions(request)
                rows.extend(response.submissions or [])
                if not response.next_page_token:
                    return rows
                require(response.next_page_token != token, 'Repeated submission pagination token.')
                token = response.next_page_token

    def output_bytes(self, ref, filename):
        import requests
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

        owner, slug, version = ref.split('/')
        token, matches = '', []
        with self.api.build_kaggle_client() as client:
            while True:
                request = ApiListKernelSessionOutputRequest()
                request.user_name, request.kernel_slug, request.version_label = owner, slug, 'v' + version
                request.page_size, request.page_token = 100, token
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
                matches.extend(item for item in response.files or [] if item.file_name == filename)
                if not response.next_page_token:
                    break
                require(response.next_page_token != token, 'Repeated output pagination token.')
                token = response.next_page_token
        require(len(matches) == 1, 'Pinned version must contain exactly one root ' + filename + '.')
        with requests.get(matches[0].url, timeout=60) as response:
            response.raise_for_status()
            return response.content

    def output_sha256(self, ref, filename):
        return hashlib.sha256(self.output_bytes(ref, filename)).hexdigest()

    def remaining(self, competition):
        return self.api.competition_get_submission_limits(competition).num_allowed_now

    def submit(self, competition, kernel, version, file_name, message):
        return self.api.competition_submit_code(file_name=file_name, message=message, competition=competition,
                                                kernel=kernel, kernel_version=version, quiet=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--once', action='store_true', help='Check once, without submitting or changing local state (default).')
    mode.add_argument('--run', action='store_true', help='Enable one competition submission after every gate passes.')
    args = parser.parse_args()
    config = read_json(args.config)
    validate_config(config)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    runner = KaggleRunner(api)
    if not args.run:
        print(json.dumps(check_once(config, runner), sort_keys=True))
        return
    with state_lock(Path(config['state_path'])):
        while True:
            try:
                result = check_once(config, runner, allow_submit=True)
            except GateError:
                raise
            except Exception as error:
                print(json.dumps({'phase': 'read_error', 'error_type': type(error).__name__}), flush=True)
                time.sleep(60)
                continue
            print(json.dumps(result, sort_keys=True), flush=True)
            if result['phase'] == 'submitted':
                return
            time.sleep(60)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        # Signed URLs and HTTP headers may contain secrets; keep raw exceptions out of logs.
        print(f'{type(error).__name__}: ' + (str(error) if isinstance(error, GateError) else 'check failed; no automatic submission retry.'))
        raise SystemExit(1)

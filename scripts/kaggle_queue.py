"""Run saved Gemma code v14 then v16, both in the confirmed v16 environment."""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WAIT = 'shenjiancong/single-agent-skill/15'
SOURCE_VERSIONS = ['shenjiancong/single-agent-skill/14', 'shenjiancong/single-agent-skill/16']
DOCKER_IMAGE = 'gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9'
PREFIX = 'getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills-graph-6min-nav-batched-compact'
LOG = logging.getLogger('kaggle_queue')


def prepare_jobs(username, staging, saved_versions=None, environment=None):
    if not saved_versions or not environment:
        raise RuntimeError('Verified saved-version code and environment are required.')
    if [v['ref'] for v in saved_versions] != SOURCE_VERSIONS or environment['ref'] != SOURCE_VERSIONS[1]:
        raise RuntimeError('Expected code v14/v16 and environment v16.')
    settings = environment['metadata']
    if (settings['docker_image'] != DOCKER_IMAGE or settings['machine_shape'] != 'NvidiaL4'
            or not settings['enable_gpu'] or settings['enable_internet']):
        raise RuntimeError('Environment differs from the confirmed v16 image / L4 configuration.')
    required = {
        'dataset_sources': {'shenjiancong/single-agent-skill-output', 'metric/gemma-4-developer-agent-wheelhouse'},
        'competition_sources': {'gemma-4-developer-agent'},
        'model_sources': {'google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'},
    }
    for version in saved_versions:
        for key, expected in required.items():
            if not expected.issubset({s.lower() for s in version['metadata'][key]}):
                raise RuntimeError(f'{version["ref"]}: missing required {key}.')

    def code_cells(notebook):
        return [''.join(c['source']).replace('\r\n', '\n').strip()
                for c in notebook['cells'] if c['cell_type'] == 'code']

    jobs = []
    for version, (suffix, title) in zip(saved_versions, (('', 'Gemma4 Nav Compact'), ('-budget', 'Gemma4 Nav Compact Budget'))):
        source = ROOT / 'notebook' / (PREFIX + suffix + '.ipynb')
        if code_cells(json.loads(source.read_text(encoding='utf-8'))) != code_cells(version['source']):
            raise RuntimeError(f'{version["ref"]}: code differs from {source.name}.')
        folder = staging / ('compact' + suffix)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / source.name).write_text(json.dumps(version['source'], ensure_ascii=False, indent=1), encoding='utf-8')
        metadata = {
            'id': username + '/' + title.lower().replace(' ', '-'),
            'title': title,
            'code_file': source.name,
            'language': 'python',
            'kernel_type': 'notebook',
            'is_private': True,
            **{key: settings[key] for key in ('enable_gpu', 'enable_internet', 'machine_shape', 'docker_image')},
            **{key: version['metadata'][key] for key in ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources')},
        }
        (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        jobs.append(folder)
        LOG.info('Prepared %s from %s; image=%s; accelerator=%s', metadata['id'], version['ref'], metadata['docker_image'], metadata['machine_shape'])
    return jobs


def save_state(path, state):
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(path)


def wait_success(runner, ref, poll_seconds, allow_failed=False):
    errors = 0
    while True:
        try:
            response = runner.status(ref)
            errors = 0
        except OSError as error:
            errors += 1
            code = getattr(getattr(error, 'response', None), 'status_code', None)
            if code in (401, 403) or errors >= 5:
                raise
            LOG.warning('Status request failed (%s/5): %s', errors, error)
            time.sleep(poll_seconds)
            continue
        status = getattr(response.status, 'name', str(response.status)).lower()
        LOG.info('%s: %s', ref, status)
        if status == 'complete':
            return
        if allow_failed and status in ('error', 'cancel_acknowledged'):
            LOG.warning('%s ended with %s; proceeding after GPU release delay.', ref, status)
            return
        if status not in ('queued', 'running', 'new_script', 'cancel_requested'):
            raise RuntimeError(f'{ref}: {status}; {response.failure_message}')
        time.sleep(poll_seconds)


def run_queue(runner, wait_for, jobs, state_path, poll_seconds):
    metadata = [json.loads((p / 'kernel-metadata.json').read_text(encoding='utf-8')) for p in jobs]
    ids = [m['id'] for m in metadata]
    configuration = [dict(metadata=m, code_sha256=hashlib.sha256((p / m['code_file']).read_bytes()).hexdigest())
                     for p, m in zip(jobs, metadata)]
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {
        'wait_for': wait_for, 'jobs': ids, 'current_done': False, 'completed': 0, 'runs': {},
    }
    if state['wait_for'] != wait_for or state['jobs'] != ids:
        raise RuntimeError('State belongs to another queue; use a different --state path.')
    if state.get('blocked'):
        raise RuntimeError(state['blocked'])
    if 'configuration' in state and state['configuration'] != configuration:
        raise RuntimeError('Queue configuration changed; use a different --state path after checking existing runs.')
    if 'configuration' not in state and (state['runs'] or state['completed']):
        raise RuntimeError('Old unpinned state has submitted jobs; inspect Kaggle before creating a new queue.')
    state['configuration'] = configuration
    save_state(state_path, state)
    if not state['current_done']:
        wait_success(runner, wait_for, poll_seconds, allow_failed=True)
        state['current_done'] = True
        save_state(state_path, state)
    for index, (folder, ref) in enumerate(zip(jobs, ids)):
        if index < state['completed']:
            continue
        run_ref = state['runs'].get(ref)
        if run_ref == 'submitting':
            raise RuntimeError(
                f'Upload result uncertain for {ref}. Check Kaggle Versions before retrying. '
                'See scripts/KAGGLE_QUEUE.md for recovery.'
            )
        if not run_ref:
            LOG.info('Waiting 60 seconds for GPU release before submitting %s', ref)
            time.sleep(60)
            # Save before the network call: a lost response must not cause duplicate GPU runs.
            state['runs'][ref] = 'submitting'
            save_state(state_path, state)
            result = runner.push(folder)
            if result.error or not result.version_number:
                raise RuntimeError(f'Kaggle rejected the push for {ref}: {result.error}')
            if result.ref and result.ref != ref:
                raise RuntimeError(f'Unexpected notebook returned: {result.ref}; expected {ref}')
            run_ref = f'{ref}/{result.version_number}'
            state['runs'][ref] = run_ref
            save_state(state_path, state)
            invalid = {
                name: getattr(result, 'invalid_' + name + '_sources')
                for name in ('dataset', 'competition', 'kernel', 'model')
                if getattr(result, 'invalid_' + name + '_sources')
            }
            if invalid:
                state['blocked'] = f'Run {run_ref} created with rejected input sources: {invalid}. Check Kaggle.'
                save_state(state_path, state)
                raise RuntimeError(state['blocked'])
            LOG.info('Submitted https://www.kaggle.com/code/%s (version %s)', ref, result.version_number)
        wait_success(runner, run_ref, poll_seconds)
        state['completed'] = index + 1
        save_state(state_path, state)
    LOG.info('Both notebooks completed successfully.')


class KaggleRunner:
    def __init__(self, api):
        self.api = api

    def pin_latest(self, ref):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        parts = ref.split('/')
        if len(parts) == 3:
            return ref
        request = ApiGetKernelRequest()
        request.user_name, request.kernel_slug = parts
        with self.api.build_kaggle_client() as client:
            metadata = client.kernels.kernels_api_client.get_kernel(request).metadata
        version = metadata.current_version_number
        if not version:
            raise RuntimeError('No saved version found for ' + ref)
        return f'{ref}/{version}'

    def status(self, ref):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

        owner, slug, version = ref.split('/')
        request = ApiGetKernelSessionStatusRequest()
        request.user_name = owner
        request.kernel_slug = slug
        # Kaggle CLI 2.2.4 kernels_status ignores the version; use the SDK field directly.
        request.version_label = 'v' + version
        with self.api.build_kaggle_client() as client:
            return client.kernels.kernels_api_client.get_kernel_session_status(request)

    def saved_version(self, ref):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        owner, slug, version = ref.split('/')
        request = ApiGetKernelRequest()
        request.user_name = owner
        request.kernel_slug = slug
        request.version_label = 'v' + version
        with self.api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.get_kernel(request)
        metadata = response.metadata
        if metadata.current_version_number != int(version):
            raise RuntimeError(f'Kaggle returned another version for {ref}.')
        return {
            'ref': ref, 'source': json.loads(response.blob.source),
            'metadata': {
                **{key: getattr(metadata, key) for key in ('machine_shape', 'docker_image', 'enable_gpu', 'enable_internet')},
                **{key + '_sources': list(getattr(metadata, key + '_data_sources'))
                   for key in ('dataset', 'competition', 'kernel', 'model')},
            },
        }

    def push(self, folder):
        return self.api.kernels_push(str(folder))


def notebook_ref(value):
    if value.startswith('https://'):
        parsed = urlparse(value)
        if parsed.hostname not in ('www.kaggle.com', 'kaggle.com') or not parsed.path.startswith('/code/'):
            raise argparse.ArgumentTypeError('Use a Kaggle /code/ URL or owner/notebook[/version].')
        value = parsed.path[len('/code/'):]
    parts = value.strip('/').split('/')
    if len(parts) not in (2, 3) or not all(parts) or (len(parts) == 3 and not parts[2].isdigit()):
        raise argparse.ArgumentTypeError('Use owner/notebook or owner/notebook/version-number.')
    return '/'.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Submit and run the queue (default: check only).')
    mode.add_argument('--dry-run', action='store_true', help='Read saved versions and preview pinned metadata without submitting.')
    parser.add_argument('--wait-for', type=notebook_ref, default=DEFAULT_WAIT)
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('--state', type=Path, default=ROOT / 'tmp/kaggle-queue/state.json')
    args = parser.parse_args()
    if args.poll_seconds < 10:
        parser.error('--poll-seconds must be at least 10.')
    args.state = args.state.resolve()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    LOG.info('Authenticated account: %s', username)
    if username != args.wait_for.split('/')[0]:
        raise RuntimeError(f'Login as {args.wait_for.split("/")[0]} to run this queue.')
    api.quota_view_cli()
    runner = KaggleRunner(api)
    saved = json.loads(args.state.read_text(encoding='utf-8')) if args.state.exists() else None
    wait_for = saved['wait_for'] if saved else runner.pin_latest(args.wait_for)
    if saved and args.wait_for.split('/')[:2] != wait_for.split('/')[:2]:
        raise RuntimeError('The saved queue has a different --wait-for target.')
    if saved and len(args.wait_for.split('/')) == 3 and args.wait_for != wait_for:
        raise RuntimeError('The saved queue monitors another version; use a different --state path.')
    LOG.info('Monitoring saved version: %s (URL query scriptVersionId is not a version number)', wait_for)
    status = runner.status(wait_for)
    LOG.info('Current status: %s; %s', status.status, status.failure_message)
    versions = [runner.saved_version(ref) for ref in SOURCE_VERSIONS]
    if not args.run:
        jobs = prepare_jobs(username, args.state.parent / 'preview', versions, versions[1])
        if args.dry_run:
            for folder in jobs:
                print((folder / 'kernel-metadata.json').read_text(encoding='utf-8'))
        LOG.info('Check only. Add --run to submit code v14 then v16 using the v16 environment.')
        return
    # An OS lock prevents two local queue processes from submitting the same job.
    import msvcrt

    with args.state.with_suffix('.lock').open('a+b') as lock:
        lock.write(b'0')
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            jobs = prepare_jobs(username, args.state.parent / 'staging', versions, versions[1])
            run_queue(runner, wait_for, jobs, args.state, args.poll_seconds)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        LOG.warning('Local queue stopped; submitted Kaggle jobs continue. Re-run the same command to resume.')
        raise SystemExit(130)
    except Exception as error:
        LOG.error('%s: %s', type(error).__name__, error)
        raise SystemExit(1)

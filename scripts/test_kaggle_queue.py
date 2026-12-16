import json
import tempfile
import unittest
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kaggle_queue as queue


class Status(Enum):
    QUEUED = 0
    RUNNING = 1
    COMPLETE = 2
    ERROR = 3
    CANCEL_REQUESTED = 4
    CANCEL_ACKNOWLEDGED = 5


class FakeRunner:
    """Replace only Kaggle network calls; queue and state writes remain real."""

    def __init__(self, statuses, failure_at=None):
        self.statuses = {ref: iter(values) for ref, values in statuses.items()}
        self.events = []
        self.failure_at = failure_at

    def status(self, ref):
        self.events.append(('status', ref))
        value = next(self.statuses[ref])
        if isinstance(value, BaseException):
            raise value
        return SimpleNamespace(status=value, failure_message='test failure')

    def push(self, folder):
        metadata = json.loads((folder / 'kernel-metadata.json').read_text())
        self.events.append(('push', metadata['id']))
        if self.failure_at == metadata['id']:
            raise TimeoutError('Response lost after upload')
        return SimpleNamespace(
            ref=metadata['id'], version_number=7, error='',
            invalid_dataset_sources=[], invalid_competition_sources=[],
            invalid_kernel_sources=[], invalid_model_sources=[],
        )


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / 'state.json'
        self.jobs = []
        for name in ('compact', 'compact-budget'):
            folder = self.root / name
            folder.mkdir()
            (folder / 'kernel-metadata.json').write_text(json.dumps({
                'id': f'user/{name}', 'code_file': 'source.ipynb',
            }))
            (folder / 'source.ipynb').write_text('{"cells": []}')
            self.jobs.append(folder)

    def run_queue(self, runner):
        with patch.object(queue.time, 'sleep'):
            queue.run_queue(runner, 'user/current/3', self.jobs, self.state, 60)

    def test_waits_for_current_and_each_submitted_version_in_order(self):
        runner = FakeRunner({
            'user/current/3': [Status.RUNNING, Status.COMPLETE],
            'user/compact/7': [Status.QUEUED, Status.RUNNING, Status.COMPLETE],
            'user/compact-budget/7': [Status.RUNNING, Status.COMPLETE],
        })
        self.run_queue(runner)
        self.assertEqual(runner.events, [
            ('status', 'user/current/3'), ('status', 'user/current/3'),
            ('push', 'user/compact'),
            ('status', 'user/compact/7'), ('status', 'user/compact/7'),
            ('status', 'user/compact/7'), ('push', 'user/compact-budget'),
            ('status', 'user/compact-budget/7'), ('status', 'user/compact-budget/7'),
        ])
        self.assertEqual(json.loads(self.state.read_text())['completed'], 2)

    def test_unknown_current_state_never_starts_next_notebook(self):
        runner = FakeRunner({'user/current/3': ['unrecognized']})
        with self.assertRaises(RuntimeError):
            self.run_queue(runner)
        self.assertEqual(runner.events, [('status', 'user/current/3')])

    def test_current_error_or_acknowledged_cancel_releases_queue(self):
        for terminal in (Status.ERROR, Status.CANCEL_ACKNOWLEDGED):
            with self.subTest(terminal=terminal):
                self.state.unlink(missing_ok=True)
                runner = FakeRunner({
                    'user/current/3': [Status.CANCEL_REQUESTED, terminal],
                    'user/compact/7': [Status.COMPLETE],
                    'user/compact-budget/7': [Status.COMPLETE],
                })
                self.run_queue(runner)
                self.assertEqual(json.loads(self.state.read_text())['completed'], 2)

    def test_resume_monitors_saved_version_without_resubmitting(self):
        first = FakeRunner({
            'user/current/3': [Status.COMPLETE],
            'user/compact/7': [KeyboardInterrupt()],
        })
        with self.assertRaises(KeyboardInterrupt):
            self.run_queue(first)
        second = FakeRunner({
            'user/compact/7': [Status.COMPLETE],
            'user/compact-budget/7': [Status.COMPLETE],
        })
        self.run_queue(second)
        self.assertEqual(second.events[0], ('status', 'user/compact/7'))
        self.assertNotIn(('push', 'user/compact'), second.events)

    def test_unknown_upload_result_is_not_automatically_resubmitted(self):
        first = FakeRunner({'user/current/3': [Status.COMPLETE]}, failure_at='user/compact')
        with self.assertRaises(TimeoutError):
            self.run_queue(first)
        second = FakeRunner({})
        with self.assertRaisesRegex(RuntimeError, 'uncertain'):
            self.run_queue(second)
        self.assertEqual(second.events, [])

    def test_second_notebook_not_submitted_after_first_fails(self):
        runner = FakeRunner({
            'user/current/3': [Status.COMPLETE],
            'user/compact/7': [Status.ERROR],
        })
        with self.assertRaises(RuntimeError):
            self.run_queue(runner)
        self.assertNotIn(('push', 'user/compact-budget'), runner.events)

    def test_rejected_input_sources_keep_queue_blocked_on_resume(self):
        runner = FakeRunner({'user/current/3': [Status.COMPLETE]})
        original_push = runner.push

        def push_with_invalid_source(folder):
            result = original_push(folder)
            result.invalid_model_sources = ['google/missing-model/other/missing/2']
            return result

        runner.push = push_with_invalid_source
        with self.assertRaisesRegex(RuntimeError, 'rejected input sources'):
            self.run_queue(runner)
        resumed = FakeRunner({
            'user/compact/7': [Status.COMPLETE],
            'user/compact-budget/7': [Status.COMPLETE],
        })
        with self.assertRaisesRegex(RuntimeError, 'rejected input sources'):
            self.run_queue(resumed)
        self.assertEqual(resumed.events, [])

    def test_transient_status_failure_is_retried_without_uploading_again(self):
        runner = FakeRunner({
            'user/current/3': [TimeoutError('network'), Status.COMPLETE],
            'user/compact/7': [Status.COMPLETE],
            'user/compact-budget/7': [Status.COMPLETE],
        })
        self.run_queue(runner)
        self.assertEqual(json.loads(self.state.read_text())['completed'], 2)

    def test_sdk_status_query_carries_exact_version_label(self):
        captured = []

        def get_status(request):
            captured.append(request)
            return SimpleNamespace(status=Status.COMPLETE, failure_message='')

        service = SimpleNamespace(get_kernel_session_status=get_status)
        client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=service))
        api = SimpleNamespace(build_kaggle_client=lambda: nullcontext(client))
        response = queue.KaggleRunner(api).status('shenjiancong/gemma4-nav-compact/7')
        self.assertEqual(response.status, Status.COMPLETE)
        self.assertEqual(captured[0].user_name, 'shenjiancong')
        self.assertEqual(captured[0].kernel_slug, 'gemma4-nav-compact')
        self.assertEqual(captured[0].version_label, 'v7')

    def test_url_script_version_id_is_not_used_as_cli_version_number(self):
        self.assertEqual(queue.notebook_ref(
            'https://www.kaggle.com/code/shenjiancong/single-agent-skill?scriptVersionId=360825352'
        ), 'shenjiancong/single-agent-skill')

    def saved_versions(self):
        versions = []
        for version, suffix in ((14, ''), (16, '-budget')):
            source = queue.ROOT / 'notebook' / (queue.PREFIX + suffix + '.ipynb')
            versions.append({
                'ref': f'shenjiancong/single-agent-skill/{version}',
                'source': json.loads(source.read_text(encoding='utf-8')),
                'metadata': {
                    'machine_shape': 'NvidiaL4', 'enable_gpu': True, 'enable_internet': False,
                    'docker_image': (
                        'gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9'
                        if version == 16 else 'gcr.io/kaggle-private-byod/python@sha256:old-image'
                    ),
                    'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', 'shenjiancong/single-agent-skill-output'],
                    'competition_sources': ['gemma-4-developer-agent'], 'kernel_sources': [],
                    'model_sources': ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2'],
                },
            })
        return versions

    def test_stages_v14_and_v16_code_with_same_exact_v16_environment(self):
        sources = sorted((queue.ROOT / 'notebook').glob('*nav-batched-compact*.ipynb'))
        before = {p: p.read_bytes() for p in sources}
        versions = self.saved_versions()
        jobs = queue.prepare_jobs('shenjiancong', self.root, versions, versions[1])
        self.assertEqual(len(jobs), 2)
        metadata = [json.loads((p / 'kernel-metadata.json').read_text()) for p in jobs]
        self.assertEqual([m['id'] for m in metadata], [
            'shenjiancong/gemma4-nav-compact', 'shenjiancong/gemma4-nav-compact-budget',
        ])
        for folder, item in zip(jobs, metadata):
            self.assertEqual(item['machine_shape'], 'NvidiaL4')
            self.assertFalse(item['enable_internet'])
            self.assertTrue(item['is_private'])
            self.assertEqual(item['docker_image'], 'gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9')
            self.assertIn('gemma-4-developer-agent', item['competition_sources'])
            self.assertIn('shenjiancong/single-agent-skill-output', item['dataset_sources'])
            self.assertIn('google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2', item['model_sources'])
            self.assertTrue((folder / item['code_file']).is_file())
        self.assertEqual(before, {p: p.read_bytes() for p in sources})

    def test_environment_is_required_instead_of_silently_using_latest(self):
        with self.assertRaisesRegex(RuntimeError, 'saved-version'):
            queue.prepare_jobs('shenjiancong', self.root)

    def test_wrong_image_shape_or_missing_input_is_rejected_before_upload(self):
        for field, value in (
            ('docker_image', 'gcr.io/kaggle-images/python:latest'),
            ('machine_shape', 'NvidiaL4X1'),
            ('dataset_sources', ['shenjiancong/single-agent-skill-output']),
        ):
            with self.subTest(field=field):
                versions = self.saved_versions()
                versions[1]['metadata'][field] = value
                with self.assertRaises(RuntimeError):
                    queue.prepare_jobs('shenjiancong', self.root, versions, versions[1])

    def test_saved_code_must_match_corresponding_local_notebook(self):
        versions = self.saved_versions()
        cell = next(c for c in versions[0]['source']['cells'] if c['cell_type'] == 'code')
        cell['source'] = ['raise RuntimeError("wrong notebook")']
        with self.assertRaisesRegex(RuntimeError, 'code differs'):
            queue.prepare_jobs('shenjiancong', self.root, versions, versions[1])

    def test_resuming_after_code_change_is_rejected_before_any_network_call(self):
        first = FakeRunner({'user/current/3': [KeyboardInterrupt()]})
        with self.assertRaises(KeyboardInterrupt):
            self.run_queue(first)
        (self.jobs[0] / 'source.ipynb').write_text('{"cells": [], "changed": true}')
        second = FakeRunner({})
        with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
            self.run_queue(second)
        self.assertEqual(second.events, [])

    def test_push_preserves_staged_machine_shape_and_image(self):
        captured = []

        def push(folder, **kwargs):
            captured.append(kwargs)
            return 'submitted'

        self.assertEqual(queue.KaggleRunner(SimpleNamespace(kernels_push=push)).push(self.jobs[0]), 'submitted')
        self.assertEqual(captured, [{}])


if __name__ == '__main__':
    unittest.main()

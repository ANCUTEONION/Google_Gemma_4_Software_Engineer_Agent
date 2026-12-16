import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import kaggle_candidate_gate as gate
except ModuleNotFoundError:
    gate = None


TASK_IDS = ['fastapi_14986', 'requests_7427', 'requests_7315', 'requests_7309',
            'requests_7205', 'rich_4077', 'rich_4079', 'rich_4076', 'rich_4075',
            'fastapi_14258']
VERSIONS = {name: '1.0' for name in
            ('torch', 'transformers', 'vllm', 'swegemma', 'adk-submission', 'google-adk', 'litellm')}


class FakeRunner:
    """Only external Kaggle reads/writes are replaced; gate and files remain real."""

    def __init__(self, config):
        self.config = config
        self.username = 'shenjiancong'
        self.current = SimpleNamespace(ref=58727334, status='COMPLETE', public_score='0.0',
                                       error_description='', file_name='submission.zip')
        self.others = []
        self.kernel = {
            'ref': config['candidate_kernel_ref'], 'version_number': 1,
            'status': 'COMPLETE', 'failure_message': '',
            'metadata': {'machine_shape': 'NvidiaL4', 'docker_image': 'image@sha256:abc',
                         'enable_gpu': True, 'enable_internet': False,
                         'model_sources': ['google/model/other/base/2']},
        }
        self.sent = []
        self.submit_error = None
        self.response_ref = 60000001
        self.output_hash = config['candidate_zip_sha256']

    def candidate(self, ref):
        if ref != self.config['candidate_kernel_ref']:
            raise AssertionError('Wrong candidate version requested')
        return self.kernel

    def submission(self, ref):
        if ref != 58727334:
            raise AssertionError('The predecessor must be requested by exact submission ID')
        return self.current

    def submissions(self, competition):
        if competition != 'gemma-4-developer-agent':
            raise AssertionError('Wrong competition')
        return [self.current, *self.others]

    def remaining(self, competition):
        return 1

    def output_sha256(self, ref, filename):
        if ref != self.config['candidate_kernel_ref'] or filename not in ('submission.zip', 'pilot_evidence.json'):
            raise AssertionError('Output hash must use the exact saved version and root ZIP')
        if filename == 'pilot_evidence.json':
            return hashlib.sha256(self.evidence_bytes).hexdigest()
        return self.output_hash

    def output_bytes(self, ref, filename):
        if ref != self.config['candidate_kernel_ref'] or filename != 'pilot_evidence.json':
            raise AssertionError('Fetch evidence from the exact saved version')
        return self.evidence_bytes

    def submit(self, competition, kernel, version, file_name, message):
        state = json.loads(Path(self.config['state_path']).read_text(encoding='utf-8'))
        if state['phase'] != 'submitting':
            raise AssertionError('Write intent must be durable before the network call')
        self.sent.append((competition, kernel, version, file_name, message))
        if self.submit_error:
            raise self.submit_error
        return SimpleNamespace(ref=self.response_ref, message='accepted')


class GateTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(gate, 'Candidate gate has not been implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in
                  ('agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/system.md')}
        self.config = {
            'competition': 'gemma-4-developer-agent', 'wait_submission_ref': 58727334,
            'candidate_kernel_ref': 'shenjiancong/gemma4-40calls-ten-pilot/1',
            'candidate_zip_sha256': 'a' * 64, 'candidate_payload_sha256': hashes,
            'task_ids': TASK_IDS, 'baseline_resolved': 4, 'baseline_elapsed_seconds': 2635.3,
            'max_time_ratio': 1.1, 'evidence_path': str(self.root / 'evidence.json'),
            'state_path': str(self.root / 'state.json'),
            'expected_environment_versions': VERSIONS,
            'expected_model_source': '/kaggle/input/models/google/model/other/base/2',
            'expected_machine_shape': 'NvidiaL4', 'expected_docker_image': 'image@sha256:abc',
            'expected_model_sources': ['google/model/other/base/2'],
        }
        manifest = {
            'selected_task_ids': TASK_IDS, 'submission_sha256': 'a' * 64,
            'source_payload_sha256': hashes, 'payload_sha256': hashes,
            'use_lora': False, 'source_root_adapter': None, 'root_adapter': None,
            'source_adapters': [], 'adapters': [], 'model': self.config['expected_model_source'],
            'adapter_configs': {},
            'task_inputs_sha256': '9179f47abee799df067c28cf3dbb389b3c0349fe0097cb2785a17465b3a265be',
            'evaluation_environment': {'source_first_pythonpath': '/workspace/src:/workspace',
                                     'reference_preflight_passed': True,
                                     'reference_patches_sent_to_agent': False},
        }
        self.evidence = {
            'schema_version': 1, 'kernel_ref': self.config['candidate_kernel_ref'],
            'submission_zip_sha256': 'a' * 64, 'input_manifest': manifest,
            'summary': {'tasks': [
                {'task_id': task, 'resolved': i < 5, 'verification_result': 'passed',
                 'task_success': False, 'total_elapsed_seconds': 280.0}
                for i, task in enumerate(TASK_IDS)],
                'selected_task_count': 10, 'completed_task_count': 10, 'resolved_count': 5,
                'configuration': {'input_manifest': copy.deepcopy(manifest),
                                  'selected_task_ids': TASK_IDS,
                                  'use_lora': False, 'adapter_manifest': []}},
            'environment': {'versions': VERSIONS},
            'server_startup': {'status': 'started', 'gpus': ['NVIDIA L4'] * 4, 'tp': 4,
                               'use_lora': False, 'enable_lora': False, 'adapters': []},
            'payload_integrity': {'unchanged': True, 'actual_sha256': hashes, 'use_lora': False},
        }
        self.runner = FakeRunner(self.config)
        self.write_evidence()

    def write_evidence(self):
        Path(self.config['evidence_path']).write_text(json.dumps(self.evidence), encoding='utf-8')
        self.runner.evidence_bytes = Path(self.config['evidence_path']).read_bytes()

    def test_summary_counts_must_match_actual_ten_rows(self):
        for key, value in [('selected_task_count', 9), ('completed_task_count', 9), ('resolved_count', 6)]:
            with self.subTest(key=key):
                original = self.evidence['summary'][key]
                self.evidence['summary'][key] = value
                with self.assertRaises(gate.GateError):
                    self.check(True)
                self.evidence['summary'][key] = original
        self.assertEqual(self.runner.sent, [])

    def test_local_evidence_must_match_pinned_online_output(self):
        self.runner.evidence_bytes = b'{}'
        with self.assertRaises(gate.GateError):
            gate.check_once(self.config, self.runner, allow_submit=True)
        self.assertEqual(self.runner.sent, [])

    def test_run_downloads_evidence_after_kernel_completes_and_waits_for_score(self):
        Path(self.config['evidence_path']).unlink()
        self.runner.current.status = 'PENDING'
        result = gate.check_once(self.config, self.runner, allow_submit=True)
        self.assertEqual(result['phase'], 'waiting_score')
        self.assertEqual(json.loads(Path(self.config['evidence_path']).read_text()), self.evidence)
        self.assertEqual(self.runner.sent, [])

    def check(self, submit=False):
        self.write_evidence()
        return gate.check_once(self.config, self.runner, allow_submit=submit)

    def test_recomputes_success_and_sum_and_accepts_exact_time_boundary(self):
        for task in self.evidence['summary']['tasks']:
            task['total_elapsed_seconds'] = 0
        self.evidence['summary']['tasks'][0]['total_elapsed_seconds'] = 2898.83
        result = self.check()
        self.assertEqual(result['phase'], 'ready')
        self.assertEqual(result['resolved'], 5)
        self.assertAlmostEqual(result['total_elapsed_seconds'], 2898.83)
        self.assertFalse(Path(self.config['state_path']).exists())
        self.assertEqual(self.runner.sent, [])

    def test_time_just_above_boundary_or_only_four_successes_rejects(self):
        self.evidence['summary']['tasks'][0]['total_elapsed_seconds'] += 99
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.evidence['summary']['tasks'][0]['total_elapsed_seconds'] = 280
        self.evidence['summary']['tasks'][4]['resolved'] = 'true'
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_resolved_without_passed_verification_does_not_count(self):
        self.evidence['summary']['tasks'][4]['verification_result'] = 'failed'
        self.evidence['summary']['tasks'][4]['task_success'] = True
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_missing_reordered_or_duplicate_tasks_and_invalid_times_reject(self):
        original = copy.deepcopy(self.evidence)
        changes = [lambda t: t.pop(), lambda t: t.reverse(),
                   lambda t: t[1].update(task_id=TASK_IDS[0]),
                   lambda t: t[0].update(total_elapsed_seconds=float('nan')),
                   lambda t: t[0].update(total_elapsed_seconds=-1),
                   lambda t: t[0].update(total_elapsed_seconds=True)]
        for change in changes:
            with self.subTest(change=change):
                self.evidence = copy.deepcopy(original)
                change(self.evidence['summary']['tasks'])
                with self.assertRaises(gate.GateError):
                    self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_wrong_version_hash_lora_runtime_or_source_inputs_reject(self):
        original = copy.deepcopy(self.evidence)
        changes = [
            lambda e: e.update(kernel_ref='shenjiancong/gemma4-40calls-ten-pilot/2'),
            lambda e: e.update(submission_zip_sha256='b' * 64),
            lambda e: e['payload_integrity'].update(unchanged=False),
            lambda e: e['input_manifest'].update(use_lora=True),
            lambda e: e['input_manifest'].update(root_adapter='adapter'),
            lambda e: e['input_manifest'].update(task_inputs_sha256='b' * 64),
            lambda e: e['input_manifest'].update(payload_sha256={}),
            lambda e: e['input_manifest']['evaluation_environment'].update(reference_preflight_passed=False),
            lambda e: e['server_startup'].update(tp=1),
            lambda e: e['server_startup'].update(gpus=['A100'] * 4),
            lambda e: e['environment']['versions'].update(vllm='wrong'),
        ]
        for change in changes:
            with self.subTest(change=change):
                self.evidence = copy.deepcopy(original)
                change(self.evidence)
                with self.assertRaises(gate.GateError):
                    self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_pending_predecessor_or_other_pending_submission_blocks(self):
        self.runner.current.status = 'PENDING'
        self.assertEqual(self.check(True)['phase'], 'waiting_score')
        self.runner.current.status = 'COMPLETE'
        self.runner.others = [SimpleNamespace(ref=999, status='PENDING')]
        self.assertEqual(self.check(True)['phase'], 'waiting_other_submission')
        self.assertEqual(self.runner.sent, [])

    def test_complete_with_empty_nonfinite_score_or_error_never_submits(self):
        for score, error in [('', ''), ('NaN', ''), ('inf', ''), ('0.22', 'Runtime exceeded')]:
            with self.subTest(score=score, error=error):
                self.runner.current.public_score = score
                self.runner.current.error_description = error
                with self.assertRaises(gate.GateError):
                    self.check(True)
        self.runner.current.status = 'ERROR'
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_zero_score_submits_exact_version_once_and_persists_ref(self):
        result = self.check(True)
        self.assertEqual(result['phase'], 'submitted')
        self.assertEqual(result['submission_ref'], 60000001)
        self.assertEqual(self.runner.sent[0][:4], ('gemma-4-developer-agent',
                         'shenjiancong/gemma4-40calls-ten-pilot', 1, 'submission.zip'))
        self.assertEqual(self.check(True), result)
        self.assertEqual(len(self.runner.sent), 1)

    def test_lost_or_invalid_submit_response_is_never_automatically_retried(self):
        for response in (TimeoutError('lost response'), 0):
            with self.subTest(response=response):
                Path(self.config['state_path']).unlink(missing_ok=True)
                self.runner.sent.clear()
                self.runner.submit_error = response if isinstance(response, Exception) else None
                self.runner.response_ref = 0
                with self.assertRaises(gate.GateError):
                    self.check(True)
                self.assertEqual(json.loads(Path(self.config['state_path']).read_text())['phase'], 'uncertain')
                with self.assertRaises(gate.GateError):
                    self.check(True)
                self.assertEqual(len(self.runner.sent), 1)

    def test_edited_config_cannot_resume_existing_state(self):
        self.runner.current.status = 'PENDING'
        self.check(True)
        self.config['candidate_zip_sha256'] = 'b' * 64
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_pinned_kernel_pending_error_wrong_version_or_metadata_blocks(self):
        self.runner.kernel['status'] = 'RUNNING'
        self.assertEqual(self.check(True)['phase'], 'waiting_kernel')
        self.runner.kernel['status'] = 'ERROR'
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.runner.kernel['status'] = 'COMPLETE'
        self.runner.kernel['version_number'] = 2
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.runner.kernel['version_number'] = 1
        self.runner.kernel['metadata']['docker_image'] = 'another-image'
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])

    def test_missing_evidence_waits_without_writing_external_or_local_state_in_once(self):
        Path(self.config['evidence_path']).unlink()
        self.assertEqual(gate.check_once(self.config, self.runner)['phase'], 'waiting_evidence')
        self.assertFalse(Path(self.config['state_path']).exists())
        self.assertEqual(self.runner.sent, [])

    def test_os_lock_rejects_second_submitter(self):
        with gate.state_lock(Path(self.config['state_path'])):
            with self.assertRaises((OSError, gate.GateError)):
                with gate.state_lock(Path(self.config['state_path'])):
                    self.fail('A second submitter acquired the same lock')

    def test_remote_root_output_zip_must_match_evaluated_candidate(self):
        self.runner.output_hash = 'b' * 64
        with self.assertRaises(gate.GateError):
            self.check(True)
        self.assertEqual(self.runner.sent, [])


if __name__ == '__main__':
    unittest.main()

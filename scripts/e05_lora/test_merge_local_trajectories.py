import copy
from pathlib import Path
import unittest

from scripts.e05_lora import merge_local_trajectories as merge


def trajectory():
    return {'steps': [
        {'source': 'system', 'message': 'system'},
        {'source': 'user', 'message': 'problem'},
        {'source': 'agent', 'step_id': 3, 'message': 'prior prose',
         'tool_calls': [{'tool_call_id': 'a', 'function_name': 'read_file',
                         'arguments': {'filepath': 'pkg.py'}}],
         'observation': {'content': '{"status":"error","error_message":"not found"}',
                         'extra': {'tool_name': 'read_file'}}},
        {'source': 'agent', 'step_id': 4, 'message': 'target prose must not leak',
         'tool_calls': [{'tool_call_id': 'b', 'function_name': 'read_file',
                         'arguments': {'filepath': 'pkg.py', 'start_line': 1}}],
         'observation': {'content': '{"status":"ok","content":"target result must not leak"}',
                         'extra': {'tool_name': 'read_file'}}}]}


class AtifTests(unittest.TestCase):
    def test_only_prior_steps_condition_the_target(self):
        source = trajectory()
        original = copy.deepcopy(source)
        turns = list(merge.atif_turns(source))
        self.assertEqual(source, original)
        self.assertEqual(len(turns), 2)
        messages = turns[1]['messages']
        self.assertEqual(messages[2], {'role': 'assistant', 'content': 'prior prose'})
        self.assertEqual(messages[-1]['role'], 'tool')
        self.assertIn('not found', messages[-1]['content'])
        self.assertNotIn('target prose', str(messages))
        self.assertNotIn('target result', str(messages))

    def test_reject_ambiguous_response_pair(self):
        row = trajectory()
        row['steps'][2]['tool_calls'] *= 2
        with self.assertRaisesRegex(ValueError, 'single'):
            list(merge.atif_turns(row))

    def test_reject_wrong_observation_tool(self):
        row = trajectory()
        row['steps'][2]['observation']['extra']['tool_name'] = 'edit_file'
        with self.assertRaisesRegex(ValueError, 'tool name'):
            list(merge.atif_turns(row))

    def test_reject_duplicate_call_id(self):
        row = trajectory()
        row['steps'][3]['tool_calls'][0]['tool_call_id'] = 'a'
        with self.assertRaisesRegex(ValueError, 'call id'):
            list(merge.atif_turns(row))

    def test_submit_followed_only_by_readonly_command_is_stable(self):
        turns = [{'call': {'function': {'name': 'submit_patch', 'arguments': {}}}},
                 {'call': {'function': {'name': 'run_command', 'arguments': {'command': 'git diff'}}}}]
        self.assertTrue(merge.submission_stable(turns, 0))

    def test_submit_followed_by_mutation_is_unstable(self):
        turns = [{'call': {'function': {'name': 'submit_patch', 'arguments': {}}}},
                 {'call': {'function': {'name': 'run_command', 'arguments': {'command': 'rm pkg.py'}}}}]
        self.assertFalse(merge.submission_stable(turns, 0))


class MergeTests(unittest.TestCase):
    def row(self, sample, recovery=False, split='train', issue='task', base='base'):
        return dict(sample_id=sample, repo='repo/a', issue=issue, action_sha256='same',
                    recovery=recovery, split=split, base_commit=base)

    def test_keep_old_context_unless_new_recovers_error(self):
        old = self.row('old')
        plain = self.row('plain')
        recovery = self.row('recovery', recovery=True)
        unique, links = merge.merge_unique([old], [plain, recovery])
        self.assertEqual([r['sample_id'] for r in unique], ['recovery'])
        self.assertEqual({r['sample_id'] for r in links}, {'old', 'plain'})
        self.assertTrue(all(r['kept_sample_id'] == 'recovery' for r in links))
        unique, _ = merge.merge_unique([old], [plain])
        self.assertEqual(unique, [old])

    def test_preserve_unselected_manifest_validation_groups(self):
        old = self.row('old', issue='old', base='elsewhere')
        local = self.row('new', issue='previously_unexported', base='b')
        anchors = [{'repo': 'repo/a', 'issue': 'manifest_validation',
                    'base_commit': 'b', 'split': 'validation'}]
        merge.lock_splits([old, local], [old] + anchors)
        self.assertEqual(old['split'], 'train')
        self.assertEqual(local['split'], 'validation')

    def test_conflicting_old_base_splits_are_an_error(self):
        rows = [self.row('a', issue='a'), self.row('b', split='validation', issue='b')]
        with self.assertRaisesRegex(ValueError, 'split'):
            merge.lock_splits(rows, rows)


class RecoveryTests(unittest.TestCase):
    def history(self, path):
        return [dict(name='run_command', args={'command':'pytest tests/test_a.py'},
                     result={'status':'ok', 'exit_code':1, 'stdout':'1 failed'}, call_id='fail', turn=1),
                dict(name='edit_file', args={'filepath':path,'old_string':'a','new_string':'b'},
                     result={'status':'ok','occurrences':1}, call_id='edit',turn=2)]

    def test_modified_test_cannot_prove_recovery(self):
        evidence, reason = merge.local_recovery('run_command',
            {'command':'pytest tests/test_a.py','command_kind':'verify'},
            {'status':'ok','exit_code':0,'stdout':'1 passed'},self.history('tests/test_a.py'),{})
        self.assertIsNone(evidence)
        self.assertEqual(reason, 'test_changed_between_failure_and_pass')

    def test_source_edit_then_same_test_pass_keeps_evidence(self):
        evidence, reason = merge.local_recovery('run_command',
            {'command':'pytest tests/test_a.py','command_kind':'verify'},
            {'status':'ok','exit_code':0,'stdout':'1 passed'},self.history('pkg/a.py'),{})
        self.assertEqual(evidence['error_call_id'],'fail')
        self.assertIsNone(reason)

    def test_native_clamped_range_failure_then_valid_read(self):
        history=[dict(name='read_file',args={'filepath':'pkg.py','start_line':220,'end_line':245},
                      result={'status':'error','error_type':'ValueError',
                              'error_message':'start_line (220) cannot be greater than end_line (164)'},
                      call_id='fail',turn=1)]
        result={'status':'ok','filepath':'pkg.py','content':'a\nb\n','start_line':131,
                'end_line':132,'total_lines':164,'is_truncated':False}
        args={'filepath':'pkg.py','start_line':131,'end_line':132}
        evidence,_=merge.local_recovery('read_file',args,result,history,{})
        self.assertEqual(evidence['kind'],'verified_read_range_correction')
        result['content']='a\n'
        self.assertIsNotNone(merge.local_recovery('read_file',args,result,history,{})[0])
        result['total_lines']=165
        self.assertIsNone(merge.local_recovery('read_file',args,result,history,{})[0])


class RealEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[2]
        cls.tokenizer = merge.load_renderer(cls.root)

    def test_mask_boundary_and_single_action_roundtrip(self):
        turn = list(merge.atif_turns(trajectory()))[1]
        ids, start, text = merge.encode_action(self.tokenizer, [], turn)
        decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        self.assertNotIn('target prose', decoded)
        self.assertNotIn('target result', decoded)
        self.assertIn('not found', decoded)
        self.assertEqual(self.tokenizer.decode(ids[start:], skip_special_tokens=False), text)
        self.assertTrue(text.startswith('<|tool_call>call:read_file{'))
        self.assertTrue(text.endswith('<tool_call|><|tool_response>'))
        self.assertEqual(ids[-2:], [49, 50])
        self.assertEqual(ids[start:].count(48), 1)

    def test_injected_protocol_tokens_cannot_be_labels(self):
        turn = list(merge.atif_turns(trajectory()))[0]
        turn['call']['function']['arguments'] = {'filepath': 'pkg<|tool_call>.py'}
        with self.assertRaisesRegex(ValueError, 'boundary|complete Gemma'):
            merge.encode_action(self.tokenizer, [], turn)


if __name__ == '__main__':
    unittest.main()

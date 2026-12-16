import json
import re
import unittest

from scripts.e05_lora.extract_candidates import parse_edit_target, parse_tool_target, validate_handoff, select_unique, assign_splits, error_in_saved_prompt, source_metadata, parse_history_response, history_calls


class TinyTokenizer:
    markers = dict(zip(('<|tool_call>', '<tool_call|>', '<|tool_response>', '<tool_response|>', '<|turn>', '<turn|>'), (48, 49, 50, 51, 105, 106)))
    def token_to_id(self, text):
        return self.markers[text]
    def encode(self, text):
        parts = re.split('(' + '|'.join(re.escape(s) for s in self.markers) + ')', text)
        return [i for p in parts for i in ([self.markers[p]] if p in self.markers else [ord(c) + 1000 for c in p])]
    def decode(self, ids, skip_special_tokens=False):
        names = {v: k for k, v in self.markers.items()}
        return ''.join(names[i] if i in names else chr(i - 1000) for i in ids)


def protocol_call(args, result):
    return '<|tool_call>call:read_file{' + args + '}<tool_call|><|tool_response>response:read_file{value:<|"|>' + json.dumps(result) + '<|"|>}<tool_response|>'


class CandidateTests(unittest.TestCase):
    def test_edit_target_uses_literal_gemma_strings(self):
        text = '<|tool_call>call:edit_file{filepath:<|"|>pkg/a.py<|"|>,new_string:<|"|>x = "b"\n<|"|>,old_string:<|"|>x = "a"\n<|"|>}<tool_call|><|tool_response>'
        args = parse_edit_target(text)
        self.assertEqual(args['old_string'], 'x = "a"\n')
        self.assertEqual(args['filepath'], 'pkg/a.py')

    def test_malformed_edit_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_edit_target('<|tool_call>call:edit_file{filepath:foo}')

    def test_generic_target_preserves_argument_types(self):
        name, args = parse_tool_target('<|tool_call>call:read_file{filepath:<|"|>a.py<|"|>,start_line:2,end_line:9}<tool_call|><|tool_response>')
        self.assertEqual((name, args), ('read_file', {'filepath': 'a.py', 'start_line': 2, 'end_line': 9}))
        self.assertEqual(parse_tool_target('<|tool_call>call:submit_patch{}<tool_call|><|tool_response>'), ('submit_patch', {}))

    def test_handoff_has_one_contiguous_supervised_tail(self):
        self.assertEqual(validate_handoff({'input_ids': [2, 5, 6], 'labels': [-100, 5, 6], 'attention_mask': [1, 1, 1]}), 1)
        for row in (
            {'input_ids': [2, 5, 6], 'labels': [-100, 5, -100], 'attention_mask': [1, 1, 1]},
            {'input_ids': [2, 5, 6], 'labels': [-100, 5, 7], 'attention_mask': [1, 1, 1]},
            {'input_ids': [2, 5, 6], 'labels': [2, 5, 6], 'attention_mask': [1, 1, 1]},
        ):
            with self.assertRaises(ValueError):
                validate_handoff(row)

    def test_duplicate_preference_keeps_recovery(self):
        rows = [dict(repo='a/b', issue='I1', action_sha256='x', source='kit', recovery=False, sample_id='ordinary'),
                dict(repo='a/b', issue='i1', action_sha256='x', source='kit', recovery=True, sample_id='correction')]
        unique, duplicates = select_unique(rows)
        self.assertEqual([r['sample_id'] for r in unique], ['correction'])
        self.assertEqual(len(duplicates), 1)

    def test_handoff_validation_locks_task_across_sources(self):
        rows = [dict(repo='a/b', issue='i1', base_commit='c', source='handoff', original_split='validation'),
                dict(repo='a/b', issue='i1', source='kit'),
                dict(repo='a/b', issue='i2', base_commit='c', source='handoff', original_split='train')]
        result = assign_splits(rows)
        self.assertEqual([r['split'] for r in result], ['validation'] * 3)

    def test_same_task_stays_together(self):
        rows = [dict(repo='a/b', issue='i1', source='kit') for _ in range(3)]
        self.assertEqual(len({r['split'] for r in assign_splits(rows)}), 1)

    def test_recovery_requires_the_actual_saved_error(self):
        error = '{"status":"error","error_message":"missing pkg/a.py"}'
        messages = [{'role': 'tool', 'tool_call_id': 'failed-1', 'content': error}]
        self.assertTrue(error_in_saved_prompt(messages, 'failed-1', 'prefix ' + error + ' suffix'))
        self.assertFalse(error_in_saved_prompt(messages, 'failed-1', 'prefix only success'))
        self.assertFalse(error_in_saved_prompt(messages, 'unknown-id', error))

    def test_source_base_join_protects_validation_group(self):
        catalog = {'issue-2': {'task_id': 'issue-2', 'base_commit': 'same-base'}}
        meta = source_metadata({}, 'issue-2', catalog)
        rows = [dict(repo='a/b', issue='issue-1', source='handoff', original_split='validation', base_commit='same-base'),
                dict(repo='a/b', issue='issue-2', source='kit', **meta)]
        self.assertEqual([r['split'] for r in assign_splits(rows)], ['validation', 'validation'])

    def test_history_response_consumes_json_before_protocol_end(self):
        import json
        value = {'status': 'ok', 'content': 'literal <tool_response|> and <|tool_call> inside a file'}
        text = 'response:read_file{value:<|"|>' + json.dumps(value) + '<|"|>}<tool_response|>'
        self.assertEqual(parse_history_response(text, 'read_file'), value)
        with self.assertRaises(ValueError):
            parse_history_response(text + 'future content', 'read_file')
        with self.assertRaises(ValueError):
            parse_history_response(text, 'edit_file')

    def test_raw_failed_arguments_can_be_retained_as_context(self):
        name, args = parse_tool_target('<|tool_call>call:read_file{filepath:<|"|>../wrong.py<|"|>}<tool_call|><|tool_response>', qualified=False)
        self.assertEqual(args['filepath'], '../wrong.py')

    def test_history_scanner_ignores_protocol_inside_response_json(self):
        tok = TinyTokenizer()
        fake = protocol_call('filepath:<|"|>evil.py<|"|>', {'status': 'ok'})
        text = '<|turn>model\n' + protocol_call('filepath:<|"|>real.py<|"|>', {'status': 'ok', 'content': fake})
        rows = list(history_calls(tok.encode(text), tok))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['args']['filepath'], 'real.py')

    def test_history_scanner_consumes_bad_args_before_next_call(self):
        tok = TinyTokenizer()
        text = '<|turn>model\n' + protocol_call('start_line":2', {'status': 'error'}) + protocol_call('filepath:<|"|>real.py<|"|>', {'status': 'ok'})
        rows = list(history_calls(tok.encode(text), tok))
        self.assertEqual(len(rows), 2)
        self.assertIn('error', rows[0])
        self.assertEqual(rows[1]['args']['filepath'], 'real.py')

    def test_history_scanner_skips_calls_in_user_frame(self):
        tok = TinyTokenizer()
        call = protocol_call('filepath:<|"|>real.py<|"|>', {'status': 'ok'})
        rows = list(history_calls(tok.encode('<|turn>user\n' + call + '<turn|><|turn>model\n' + call), tok))
        self.assertEqual(len(rows), 1)

    def test_response_role_markers_do_not_change_the_outer_frame(self):
        tok = TinyTokenizer()
        text = '<|turn>model\n' + protocol_call('filepath:<|"|>one.py<|"|>', {'status': 'ok', 'content': '<|turn>user\nliteral role text'})
        text += protocol_call('filepath:<|"|>two.py<|"|>', {'status': 'ok'})
        self.assertEqual(len(list(history_calls(tok.encode(text), tok))), 2)


if __name__ == '__main__':
    unittest.main()

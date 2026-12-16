"""Independently verify a closed ATIF merge without executing trajectory data.

The original independent verifier supplies its argument/target/evidence scanners.
This module never imports the merger or either dataset extraction implementation.
All local inputs are rendered again from an independent traversal of source steps.
"""
import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import tarfile


TENSORS = {'input_ids', 'attention_mask', 'labels'}
CHECKS = Counter()
TOOLS = {'read_file', 'run_command', 'edit_file', 'write_file', 'submit_patch', 'get_status'}


def require(value, message):
    if not value:
        raise ValueError(message)
    CHECKS['assertions'] += 1


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            require(bool(line.strip()), f'Blank row: {path.name}:{line_number}')
            yield line_number, json.loads(line)


def load_prior_verifier(path):
    spec = importlib.util.spec_from_file_location('prior_independent_verifier', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_fingerprint(row):
    return {name: digest(row[name]) for name in sorted(TENSORS)}


def metadata(row):
    return {key: value for key, value in row.items() if key not in TENSORS}


def tensor_check(row, tokenizer, scanner):
    sample = row['sample_id']
    ids, labels, mask = (row[k] for k in ('input_ids', 'labels', 'attention_mask'))
    require(bool(ids) and len(ids) == len(labels) == len(mask), 'Tensor lengths: ' + sample)
    require(all(type(x) is int and x >= 0 for x in ids), 'Invalid input ID: ' + sample)
    require(all(type(x) is int for x in labels + mask), 'Noninteger tensor: ' + sample)
    start = next((i for i, x in enumerate(labels) if x != -100), None)
    require(start is not None and start > 0, 'Missing supervised target: ' + sample)
    require(labels == [-100] * start + ids[start:] and mask == [1] * len(ids),
            'Only the final contiguous tool tail may be supervised: ' + sample)
    require(len(ids) == row['context_tokens'] <= 32768
            and len(ids) - start == row['supervised_tokens'] <= 8192,
            'Length limit/count mismatch: ' + sample)
    require(digest(ids) == row['input_ids_sha256'], 'Input hash mismatch: ' + sample)
    tail = tokenizer.decode(ids[start:], skip_special_tokens=False)
    name, arguments = scanner.parse_target(tail)
    require(name == row['tool_name'] and tail == row['target_text'], 'Target differs: ' + sample)
    qualified = scanner.qualify(name, arguments)
    expected = scanner.qualify(name, row['arguments'])
    require(qualified is not None and expected is not None, 'Unqualified action: ' + sample)
    require(scanner.action_digest(name, qualified) == scanner.action_digest(name, expected)
            == row['action_sha256'], 'Action arguments/hash differ: ' + sample)
    call = tokenizer.token_to_id('<|tool_call>')
    require(ids[start] == call and ids[start:].count(call) == 1,
            'Ambiguous supervised tool boundary: ' + sample)
    return start, tensor_fingerprint(row)


def choose_unique(source_rows):
    selected = {}
    for row in sorted(source_rows, key=lambda item: not item['recovery']):
        key = row['repo'], row['issue'].lower(), row['action_sha256']
        selected.setdefault(key, row)
    return list(selected.values())


def tables(source_rows, scanner):
    result = {'tools': dict(Counter(r['tool_name'] for r in source_rows)), 'by_tier': {},
              'command_kinds_by_tier': {}, 'command_kinds': {}, 'recovery_by_tier': {}}
    for tier in sorted({r['tier'] for r in source_rows}):
        selected = [r for r in source_rows if r['tier'] == tier]
        result['by_tier'][tier] = dict(total=len(selected), **dict(Counter(r['tool_name'] for r in selected)))
        result['command_kinds_by_tier'][tier] = dict(Counter(
            scanner.command_kind(r['arguments']['command']) for r in selected if r['tool_name'] == 'run_command'))
        result['recovery_by_tier'][tier] = dict(Counter(r['evidence']['kind'] for r in selected if r['recovery']))
    result['command_kinds'] = dict(sum((Counter(x) for x in result['command_kinds_by_tier'].values()), Counter()))
    return result


def verify_splits(old, added, manifest, index, scanner):
    """Find connected components with a graph, independently of the merge union-find."""
    anchors = old + [dict(repo=scanner.repository(t['repo']), issue=issue,
                          base_commit=t['base_commit'], split=t['split']) for issue, t in manifest.items()]
    graph, frozen = defaultdict(set), defaultdict(set)
    for row in old + added + anchors:
        task = ('task', row['repo'], row['issue'].lower())
        graph[task]
        if row.get('base_commit'):
            base = ('base', row['repo'], row['base_commit'])
            graph[task].add(base)
            graph[base].add(task)
    for row in anchors:
        frozen[('task', row['repo'], row['issue'].lower())].add(row['split'])
    component_by_node, flags = {}, {}
    for node in graph:
        if node in component_by_node:
            continue
        component, todo = set(), [node]
        while todo:
            item = todo.pop()
            if item not in component:
                component.add(item)
                todo.extend(graph[item])
        assignments = set().union(*(frozen[item] for item in component))
        require(len(assignments) <= 1, 'Frozen task/base split conflict')
        component_key = frozenset(component)
        flags[component_key] = assignments
        for item in component:
            component_by_node[item] = component_key
    chosen_group = {}
    for row in added + list(index.values()):
        task = ('task', row['repo'], row['issue'].lower())
        component = component_by_node[task]
        frozen_splits = flags[component]
        held = int(hashlib.sha256(('e05-extract-42:' + row['repo']).encode()).hexdigest(), 16) % 10 == 0
        expected = next(iter(frozen_splits)) if frozen_splits else ('validation' if held else 'train')
        require(row['split'] == expected, 'Task/base split leakage: ' + row['sample_id'])
        group = tuple(row['split_group'])
        require(group in component, 'Split group outside component')
        require(chosen_group.setdefault(component, group) == group, 'Inconsistent component group')
    for row in old:
        if row['sample_id'] in index:
            require(row['split'] == index[row['sample_id']]['split'], 'Old split changed')
    return {'manifest_tasks': len(manifest), 'locked_old_candidates': len(old),
            'connected_components': len(flags), 'task_base_isolation_passed': True}


def verify_receipts(root, output, existing, report, prior, prior_receipt, archive):
    require(prior_receipt.get('passed') is True, 'Previous verification did not pass')
    require(prior_receipt['report_sha256'] == file_hash(existing / 'report.json'), 'Previous report changed')
    require(prior_receipt['verifier_sha256'] == file_hash(existing / 'verify_extraction.py'), 'Previous verifier changed')
    require(prior_receipt['recovery_review_sha256'] == file_hash(existing / 'recovery_review.jsonl'),
            'Previous recovery review changed')
    expected_paths = [existing / n for n in ('report.json', 'verification.json', 'candidates.jsonl',
        'combined_train.jsonl.gz', 'combined_validation.jsonl.gz', 'clean_train.jsonl.gz', 'clean_validation.jsonl.gz')]
    source = root / 'lora/trajectories-60-2026-11-25'
    expected_paths += [source / n for n in ('trajectories.jsonl', 'tasks.json', 'report.json')]
    expected_paths += [archive, root / 'tmp/e05_lora_training_v1/data/tokenizer.json',
                       output / 'rendering/chat_template.jinja', output / 'rendering/tools.json']
    require(set(report['input_files']) == {str(p.relative_to(root)) for p in expected_paths},
            'Unexpected source receipt membership')
    verified = {}
    for name, receipt in report['input_files'].items():
        path = root / name
        require(path.stat().st_size == receipt['bytes'] and file_hash(path) == receipt['sha256'],
                'Merge source receipt mismatch: ' + name)
        verified[name] = receipt['sha256']
    fallback_count = 0
    with tarfile.open(archive) as stream:
        for name, receipt in prior['source_files'].items():
            path = root / name
            if path.is_file():
                size, value = path.stat().st_size, file_hash(path)
            else:
                require('e05-dataset-handoff-2026-11-23_60_track' in name,
                        'Prior source unavailable: ' + name)
                member = stream.getmember(path.name)
                data = stream.extractfile(member).read()
                size, value = len(data), hashlib.sha256(data).hexdigest()
                fallback_count += 1
            require(size == receipt['bytes'] and value == receipt['sha256'], 'Prior source changed: ' + name)
            verified[name] = value
    manifest_path = root / 'tmp/e05_mixed_lora/kit/lora_manifest.json'
    require(file_hash(manifest_path) == prior['kit_manifest_sha256'], 'Kit manifest changed')
    for name, receipt in read_json(manifest_path)['files'].items():
        if name in {'lora_native_resolved.jsonl', 'lora_external_A.jsonl'} or name.startswith(('lora_external_B.part', 'lora_external_B2.part')):
            path = manifest_path.parent / name
            require(path.stat().st_size == receipt['bytes'] and file_hash(path) == receipt['sha256'], 'Kit publication mismatch')
    public_path = root / 'gemma-4-developer-agent/tasks.jsonl'
    require(file_hash(public_path) == prior['public_task_file_sha256'], 'Public task list changed')
    require(report['tokenizer_sha256'] == prior['tokenizer_sha256'] == file_hash(root / 'tmp/e05_lora_training_v1/data/tokenizer.json'),
            'Tokenizer identity changed')
    require(report['public_repositories'] == prior['public_repositories'], 'Public repo membership changed')
    return {'merge_input_files': len(report['input_files']), 'prior_source_files': len(prior['source_files']),
            'prior_handoff_members_verified_from_archive': fallback_count, 'all_hashes_recomputed': True,
            'previous_verification_report_sha256': prior_receipt['report_sha256'], 'verified_source_sha256': verified}


def local_recovery_proof(name, qualified, result, history, states, scanner):
    proof = scanner.recovery_candidate(name, qualified, result, history, states)
    if proof and name == 'run_command':
        failed_position = next(i for i, h in enumerate(history) if h['call_id'] == proof['error_call_id'])
        source_edits = 0
        for previous in history[failed_position + 1:]:
            if previous['name'] in {'edit_file', 'write_file'} and scanner.is_ok(previous['name'], previous['result']):
                raw = previous['arguments']
                path = scanner.workspace_path(raw.get('filepath')) if isinstance(raw, dict) else None
                if path is None:
                    return None, 'unknown_mutation_between_failure_and_pass'
                parts = path.lower().split('/')
                if (set(parts[:-1]) & {'test', 'tests', 'testing', '__tests__'}
                        or parts[-1].startswith('test_') or parts[-1].endswith('_test.py') or parts[-1] == 'conftest.py'):
                    return None, 'test_changed_between_failure_and_pass'
                source_edits += scanner.qualify(previous['name'], raw) is not None
            elif previous['name'] == 'run_command' and scanner.qualify('run_command', previous['arguments']) is None:
                return None, 'unknown_command_between_failure_and_pass'
        if not source_edits:
            return None, 'no_source_edit_between_failure_and_pass'
    if proof or name != 'read_file':
        return proof, None
    # Reprove the native clamped-range exception using its raw fields, rather than
    # trusting an adapter's range label or the corrected call's success flag.
    for previous in reversed(history):
        if previous['name'] != 'read_file' or previous.get('recovered') or not scanner.is_error(previous['result']):
            continue
        before, failed = previous['arguments'], previous['result']
        if not isinstance(before, dict):
            continue
        match = re.fullmatch(r'start_line \((\d+)\) cannot be greater than end_line \((\d+)\)', str(failed.get('error_message', '')))
        total, start, end = (result.get(k) for k in ('total_lines', 'start_line', 'end_line'))
        text = result.get('content')
        if not (match and failed.get('error_type') == 'ValueError'
                and scanner.workspace_path(before.get('filepath')) == qualified['filepath']
                and scanner.workspace_path(result.get('filepath')) == qualified['filepath'] and before != qualified
                and all(type(x) is int for x in (total, start, end, before.get('start_line'), before.get('end_line')))
                and total >= 1 and int(match[1]) == before['start_line']
                and before['start_line'] > int(match[2]) == min(before['end_line'], total)
                and 1 <= start <= end <= total and qualified.get('start_line', 1) == start
                and qualified.get('end_line', end) == end and result.get('is_truncated') is False
                and isinstance(text, str) and end - start + 1 in {len(text.splitlines()), len(text.split('\n'))}):
            continue
        return dict(kind='verified_read_range_correction', scope='recorded_native_tool_contract',
                    error_call_id=previous['call_id'], error_turn=previous['turn'],
                    error_observation_sha256=digest(failed), success_observation_sha256=digest(result),
                    filepath=qualified['filepath'], total_lines=total, captured_content_sha256=digest(text)), None
    return None, None


def independent_local_proofs(root, output, source, local_index, scanner, tokenizer, renderer, tools, manifest, old_report):
    """Walk prior steps only; target prose/observation and grading fields never enter messages."""
    expected, excluded, reviews, source_audit, demotions = {}, [], [], [], []
    raw_tools, stages, seeds = Counter(), Counter(), Counter()
    records = [r for _, r in rows(source / 'trajectories.jsonl')]
    tasks = read_json(source / 'tasks.json')
    sentinel = '__E05_INDEPENDENT_ACTION_BOUNDARY_84ef960c__'
    template_args = dict(tools=tools, enable_thinking=False, add_generation_prompt=False, tokenize=False)
    for line_number, record in enumerate(records, 1):
        print(f'Verifying source {line_number}/{len(records)}: {record["task_id"]}/seed_{record["seed"]}', flush=True)
        issue, seed, repo = record['task_id'], record['seed'], scanner.repository(record['repo'])
        seeds[str(seed)] += 1
        require(all(record[k] == tasks[issue][k] for k in ('repo', 'base_commit', 'problem_statement')), 'ATIF task metadata mismatch')
        require(repo == scanner.repository(manifest[issue]['repo']) and record['base_commit'] == manifest[issue]['base_commit'], 'ATIF manifest mismatch')
        outcome = record['outcome']
        require(outcome.get('status') == 'completed' and outcome.get('verification_exit_code') == 0
                and all(outcome.get(k) is True for k in ('resolved', 'verification_resolved', 'seed_verified', 'source_only')),
                'ATIF success label mismatch')
        require([s['source'] for s in record['steps'][:2]] == ['system', 'user'], 'Initial instructions out of order')
        require([s['step_id'] for s in record['steps']] == list(range(1, len(record['steps']) + 1)), 'Step IDs not contiguous')
        structured = [(i, s['tool_calls'][0]) for i, s in enumerate(record['steps']) if s.get('tool_calls')]
        require(all(len(s.get('tool_calls') or []) == 1 for s in record['steps'] if s.get('tool_calls')), 'Multiple calls in one step')
        stable_turns = [(i, {}, [{'function': {'name': c['function_name'], 'arguments': c['arguments']}}], {}) for i, c in structured]
        old_audit = [a for a in old_report['audit'] if a['task_id'] == issue and a['seed'] == seed]
        source_audit.append(dict(line=line_number, issue=issue, seed=seed, outcome=outcome,
                                 source_trace=record['source_trace'], old_export_audit=old_audit))
        messages, message_origins, history, states = [], [], [], {}
        seen_calls, submitted, call_number = set(), False, 0
        for step_index, step in enumerate(record['steps']):
            content, role = step.get('message', ''), step['source']
            require(isinstance(content, str), 'Nontext ATIF content')
            if role in ('system', 'user'):
                messages.append({'role': role, 'content': content})
                message_origins.append((step_index, 'message'))
                continue
            require(role == 'agent', 'Unknown ATIF role')
            if not step.get('tool_calls'):
                messages.append({'role': 'assistant', 'content': content})
                message_origins.append((step_index, 'message'))
                continue
            call = step['tool_calls'][0]
            name, raw, call_id = call['function_name'], call['arguments'], call['tool_call_id']
            require(call_id not in seen_calls and bool(call_id), 'Duplicate or empty ATIF call ID')
            seen_calls.add(call_id)
            require(step['observation']['extra']['tool_name'] == name, 'ATIF observation name mismatch')
            result = json.loads(step['observation']['content'])
            require(isinstance(result, dict) and isinstance(raw, dict), 'Invalid ATIF call/observation object')
            raw_tools[name] += 1
            stages['raw_calls'] += 1
            ok, qualified = scanner.is_ok(name, result), scanner.qualify(name, raw)
            stages['recorded_success'] += ok
            proof, demotion = local_recovery_proof(name, qualified, result, history, states, scanner) if qualified is not None and ok else (None, None)
            if demotion:
                demotions.append(dict(source_line=line_number, issue=issue, seed=seed,
                                      step_id=step['step_id'], tool_name=name, reason=demotion))
            old_state = states.get(qualified.get('filepath')) if qualified is not None else None
            history.append(dict(name=name, arguments=raw, result=result, call_id=call_id,
                                turn=step_index, file_state=old_state))
            scanner.update_states(name, qualified, result, states)
            reason = ('after_first_submit' if submitted else 'unqualified_arguments' if qualified is None
                      else 'failed_or_unknown_result' if not ok else
                      'submit_followed_by_possible_mutation' if name == 'submit_patch' and not scanner.stable_submission(stable_turns, call_number) else None)
            submitted = submitted or name == 'submit_patch'
            call_number += 1
            sample = f'local-atif:{line_number}:{step["step_id"]}'
            request_call = {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': copy.deepcopy(raw)}}
            ids, start, target = None, None, None
            if reason is None:
                # A plain marker assistant message independently establishes the body boundary.
                # Every conditioning message is tagged with an earlier source step. No field
                # from tasks.patch/test_patch, outcome/final_patch, or the current step is read
                # into this message list. This proves provenance, even when strings recur.
                require(all(origin[0] < step_index for origin in message_origins), 'Current/future step entered conditioning')
                try:
                    probe = renderer.apply_chat_template(messages + [{'role': 'assistant', 'content': sentinel}], **template_args)
                    if probe.count(sentinel) != 1:
                        raise ValueError('Probe marker not unique')
                    prefix = probe.split(sentinel)[0]
                    rendered = renderer.apply_chat_template(messages + [{'role': 'assistant', 'content': '', 'tool_calls': [request_call]}], **template_args)
                    if not rendered.startswith(prefix):
                        raise ValueError('Target assistant framing differs')
                    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
                    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
                    start = len(prefix_ids)
                    if ids[:start] != prefix_ids or start == len(ids):
                        raise ValueError('Prefix token boundary differs')
                    target = tokenizer.decode(ids[start:], skip_special_tokens=False)
                    parsed_name, parsed_args = scanner.parse_target(target)
                    if (parsed_name != name or scanner.qualify(parsed_name, parsed_args) is None
                            or scanner.action_digest(name, qualified) != scanner.action_digest(parsed_name, parsed_args)
                            or ids[start:].count(tokenizer.token_to_id('<|tool_call>')) != 1):
                        raise ValueError('Target parser does not recover complete intended action')
                except ValueError:
                    reason = 'encoding_rejected'
                if reason is None and (len(ids) > 32768 or len(ids) - start > 8192):
                    reason = 'context_or_action_over_limit'
            coord = dict(source_line=line_number, issue=issue, seed=seed, step_id=step['step_id'], tool_name=name)
            if reason:
                excluded.append(dict(coord, reason=reason))
            else:
                require(sample in local_index, 'Eligible ATIF sample missing: ' + sample)
                meta = local_index[sample]
                require(meta['source_file'] == str((source / 'trajectories.jsonl').relative_to(root))
                        and meta['line'] == line_number and meta['turn'] == step_index and meta['step_id'] == step['step_id']
                        and meta['tool_call_id'] == call_id and meta['arguments'] == raw and meta['tool_name'] == name,
                        'ATIF source coordinates/action mismatch: ' + sample)
                require(meta['repo'] == repo and meta['issue'] == issue and meta['seed'] == seed
                        and meta['base_commit'] == record['base_commit'] and meta['source_trace'] == record['source_trace']
                        and meta['trajectory_id'] == f'{issue}/seed_{seed}', 'ATIF identity mismatch')
                require(meta['source'] == 'local_atif' and meta['tier'] == 'atif_reconstructed'
                        and meta['native_token_ids'] is False and meta['actual_request_available'] is False
                        and meta['original_tool_schema_available'] is False
                        and meta['source_success_independently_replayed'] is False and meta['source_success_label'] is True,
                        'ATIF reconstruction/source claim overstated')
                require(meta['source_outcome'] == outcome and meta['final_patch_sha256'] == digest(record['final_patch']), 'ATIF outcome/patch metadata changed')
                require(meta['reconstruction_settings'].get('enable_thinking') is False
                        and meta['reconstruction_settings'].get('target_prose_removed') is True
                        and meta['reconstruction_settings'].get('target_reasoning_removed') is True, 'ATIF target reconstruction settings changed')
                require(meta['old_export_audit_reasons'] == sorted({a.get('reason', a.get('status', 'unknown')) for a in old_audit}), 'Old audit reasons changed')
                require(meta['target_text'] == target and meta['action_sha256'] == scanner.action_digest(name, qualified)
                        and meta['context_tokens'] == len(ids) and meta['supervised_tokens'] == len(ids) - start
                        and meta['input_ids_sha256'] == digest(ids), 'Independent ATIF rendering mismatch: ' + sample)
                require(meta['evidence']['success_observation_sha256'] == digest(result), 'Source observation changed')
                prefix_text = tokenizer.decode(ids[:start], skip_special_tokens=False)
                if proof:
                    previous = next(h for h in history if h['call_id'] == proof['error_call_id'])
                    raw_error = next(m['content'] for m in messages if m.get('role') == 'tool' and m.get('tool_call_id') == proof['error_call_id'])
                    require(previous['turn'] < step_index and scanner.is_error(previous['result']), 'Recovery failure is not earlier')
                    if raw_error not in prefix_text:
                        proof = None
                    else:
                        proof['error_visible_in_conditioning'] = True
                        previous['recovered'] = True
                        require(all(meta['evidence'].get(k) == v for k, v in proof.items()), 'Recovery fact mismatch: ' + sample)
                        reviews.append(dict(sample_id=sample, source_file=meta['source_file'], line=line_number,
                            step_id=step['step_id'], kind=proof['kind'], error_call_id=proof['error_call_id'],
                            error_turn=proof['error_turn'], target_turn=step_index, raw_error_json=raw_error,
                            reproved_evidence=proof, failed_json_visible_in_actual_input=True,
                            prior_source_step_ids=[record['steps'][i]['step_id'] for i in sorted({x[0] for x in message_origins})],
                            conditioning_message_origins=[dict(step_index=i, component=part) for i, part in message_origins],
                            source_outcome_claim_only=True, actual_request_replayed=False, passed=True))
                require(meta['recovery'] == (proof is not None), 'ATIF recovery classification mismatch')
                if proof is None:
                    require(meta['evidence'] == dict(kind='recorded_atif_tool_success', independently_replayed=False,
                            success_observation_sha256=digest(result)), 'Ordinary ATIF success evidence changed')
                expected[sample] = dict(input_hash=digest(ids), labels_hash=digest([-100] * start + ids[start:]),
                    mask_hash=digest([1] * len(ids)), loss_start=start, prefix_hash=digest(ids[:start]),
                    prior_source_steps=step_index, conditioning_message_count=len(messages))
            # Only after constructing and verifying this target does its visible text,
            # structured call, and observation become history for the following target.
            if content:
                messages.append({'role': 'assistant', 'content': content})
                message_origins.append((step_index, 'message'))
            messages.extend([{'role': 'assistant', 'content': '', 'tool_calls': [request_call]},
                             {'role': 'tool', 'name': name, 'tool_call_id': call_id, 'content': step['observation']['content']}])
            message_origins.extend([(step_index, 'tool_call'), (step_index, 'observation')])
    require(set(expected) == set(local_index), 'Local index contains an ineligible action')
    return expected, excluded, reviews, source_audit, dict(raw_tools), dict(stages), dict(seeds), demotions


def verify(root, existing, source, output):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    require((output / 'report.json').is_file(), 'Merge report is not closed/available')
    report, prior = read_json(output / 'report.json'), read_json(existing / 'report.json')
    prior_receipt = read_json(existing / 'verification.json')
    scanner = load_prior_verifier(existing / 'verify_extraction.py')
    archive = root / 'lora/e05-dataset-handoff-2026-11-23_60_edit_action.tar.gz'
    receipts = verify_receipts(root, output, existing, report, prior, prior_receipt, archive)
    with tarfile.open(archive) as stream:
        manifest = json.load(stream.extractfile('tasks.json'))['tasks']
        old_report = json.load(stream.extractfile('report.json'))
        original_tensors = {f'handoff:{split}:{line}': tensor_fingerprint(json.loads(raw))
            for split in ('train', 'validation') for line, raw in enumerate(stream.extractfile(split + '.jsonl'), 1)}
    require(len(manifest) == 75 and len(original_tensors) == 60, 'Original manifest/sample count changed')
    old = [r for _, r in rows(existing / 'candidates.jsonl')]
    old_index = {r['sample_id']: r for r in old}
    added = [r for _, r in rows(output / 'local_index.jsonl')]
    local_index = {r['sample_id']: r for r in added}
    index_rows = [r for _, r in rows(output / 'candidates.jsonl')]
    index = {r['sample_id']: r for r in index_rows}
    require(len(old) == len(old_index) == 18502 and len(added) == len(local_index)
            and len(index_rows) == len(index) and not set(old_index) & set(local_index), 'Duplicate sample IDs')
    expected_rows = choose_unique(old + added)
    require([r['sample_id'] for r in expected_rows] == [r['sample_id'] for r in index_rows], 'Wrong dedup winners/order')
    require(len({(r['repo'], r['issue'].lower(), r['action_sha256']) for r in index_rows}) == len(index), 'Duplicate action keys retained')
    winner = {(r['repo'], r['issue'].lower(), r['action_sha256']): r['sample_id'] for r in index_rows}
    expected_links = [dict(sample_id=r['sample_id'], kept_sample_id=winner[r['repo'], r['issue'].lower(), r['action_sha256']])
        for r in old + added if winner[r['repo'], r['issue'].lower(), r['action_sha256']] != r['sample_id']]
    require([r for _, r in rows(output / 'merge_duplicates.jsonl')] == expected_links, 'Merge duplicate ledger differs')
    require(set(original_tensors) <= set(index), 'An original 60 edit was removed')
    require({r['sample_id'] for r in old if r['recovery']} <= set(index), 'An original recovery sample was removed')
    for sample in set(old_index) & set(index):
        require({k: v for k, v in old_index[sample].items() if k != 'split_group'}
                == {k: v for k, v in index[sample].items() if k != 'split_group'}, 'Old candidate metadata changed')
    for sample in set(local_index) & set(index):
        require(local_index[sample] == index[sample], 'Local candidate metadata changed after selection')
    split_checks = verify_splits(old, added, manifest, index, scanner)
    public = {scanner.repository(r['repo']) for _, r in rows(root / 'gemma-4-developer-agent/tasks.jsonl')}
    require(sorted(public) == report['public_repositories'], 'Public repository list differs')
    for row in old + added + index_rows:
        require(row['public_repository_overlap'] == (row['repo'] in public), 'Wrong public overlap flag')
    require(all(r['repo'] in public for r in added), 'Unexpected local clean eligibility')
    token_path = root / 'tmp/e05_lora_training_v1/data/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(token_path))
    template = (output / 'rendering/chat_template.jinja').read_text(encoding='utf-8')
    require(template == (root / 'lora/e05-trajectory-collection/.work/gemma-template/chat_template.jinja').read_text(encoding='utf-8'), 'Reference template copy differs')
    renderer = PreTrainedTokenizerFast(tokenizer_file=str(token_path), bos_token='<bos>', eos_token='<eos>', chat_template=template)
    tools = read_json(output / 'rendering/tools.json')
    with (root / 'tmp/e05_mixed_lora/kit/lora_native_resolved.jsonl').open(encoding='utf-8') as stream:
        native_first = json.loads(next(stream))
    reference_tools = [t for t in native_first['sft_examples'][0]['request']['tools'] if t['function']['name'] in TOOLS]
    require(tools == reference_tools and {t['function']['name'] for t in tools} == TOOLS, 'Reference tools changed')
    local_proofs, exclusions, reviews, source_audit, raw_tools, stages, seeds, demotions = independent_local_proofs(
        root, output, source, local_index, scanner, tokenizer, renderer, tools, manifest, old_report)
    require(demotions == [r for _, r in rows(output / 'recovery_demotions.jsonl')]
            and report['recovery_demotions'] == len(demotions), 'Recovery demotions differ from independent source proof')
    actual_exclusions = [r for _, r in rows(output / 'local_exclusions.jsonl')]
    normalized_exclusions = [dict(r, reason='encoding_rejected' if r['reason'].startswith('encoding_rejected:') else r['reason']) for r in actual_exclusions]
    require(exclusions == normalized_exclusions, 'Independent eligibility/exclusion ledger mismatch')
    require(source_audit == read_json(output / 'source_trajectory_audit.json'), 'Source audit ledger differs')
    prior_hashes, pool_hashes = {}, {}
    for filename in ('combined_train', 'combined_validation'):
        print('Verifying all baseline tensors: ' + filename, flush=True)
        for _, row in rows(existing / (filename + '.jsonl.gz')):
            sample = row['sample_id']
            require(sample in old_index and sample not in prior_hashes and metadata(row) == old_index[sample], 'Baseline index/shard mismatch')
            _, hashes = tensor_check(row, tokenizer, scanner)
            require(row['split'] == filename.removeprefix('combined_'), 'Baseline split mismatch')
            if sample in original_tensors:
                require(hashes == original_tensors[sample], 'Original handoff tensors changed in baseline')
            prior_hashes[sample] = hashes
    require(set(prior_hashes) == set(old_index), 'Baseline tensor coverage incomplete')
    for _, row in rows(output / 'local_candidates.jsonl.gz'):
        sample = row['sample_id']
        require(sample in local_index and sample not in pool_hashes, 'Unknown/duplicate local tensor row')
        require({k: v for k, v in metadata(row).items() if k not in {'split', 'split_group'}}
                == {k: v for k, v in local_index[sample].items() if k not in {'split', 'split_group'}}, 'Local pool/index metadata mismatch')
        start, hashes = tensor_check(row, tokenizer, scanner)
        proof = local_proofs[sample]
        require(start == proof['loss_start'] and hashes == {'input_ids': proof['input_hash'],
                'labels': proof['labels_hash'], 'attention_mask': proof['mask_hash']}, 'Local pool differs from independent source rendering')
        pool_hashes[sample] = hashes
    require(set(pool_hashes) == set(local_index), 'Local tensor pool coverage incomplete')
    combined_hashes, members = {}, {}
    for filename in ('combined_train', 'combined_validation', 'clean_train', 'clean_validation', 'recovery'):
        print('Verifying merged shard: ' + filename, flush=True)
        seen = set()
        for _, row in rows(output / (filename + '.jsonl.gz')):
            sample = row['sample_id']
            require(sample in index and sample not in seen and metadata(row) == index[sample], 'Shard/index mismatch')
            seen.add(sample)
            _, tensors = tensor_check(row, tokenizer, scanner)
            row_hash = digest(row)
            if filename.startswith('combined_'):
                require(sample not in combined_hashes and row['split'] == filename.removeprefix('combined_'), 'Combined split leakage')
                require(tensors == (pool_hashes[sample] if sample in local_index else prior_hashes[sample]), 'Source tensors changed')
                combined_hashes[sample] = row_hash
            else:
                require(combined_hashes.get(sample) == row_hash, 'Subset tensor/metadata row differs from combined')
                if filename.startswith('clean_'):
                    require(row['source'] != 'local_atif', 'Local ATIF action entered clean split')
            CHECKS[filename + '_rows'] += 1
        members[filename] = seen
    require(set(combined_hashes) == set(index), 'Combined membership incomplete')
    for split in ('train', 'validation'):
        require(members['combined_' + split] == {r['sample_id'] for r in index_rows if r['split'] == split}, 'Combined membership mismatch')
        require(members['clean_' + split] == {r['sample_id'] for r in index_rows if r['split'] == split and r['repo'] not in public}, 'Clean membership mismatch')
    require(members['recovery'] == {r['sample_id'] for r in index_rows if r['recovery']}, 'Recovery membership mismatch')
    local_retained = [r for r in index_rows if r['source'] == 'local_atif']
    local_unique = choose_unique(added)
    selections = {'baseline': old, 'local_before_dedup': added, 'local_unique': local_unique,
                  'local_retained': local_retained, 'all': index_rows, 'recovery': [r for r in index_rows if r['recovery']]}
    for name, selected in selections.items():
        require(scanner.summarize(selected) == report[name], 'Summary mismatch: ' + name)
    for name in ('combined_train', 'combined_validation', 'clean_train', 'clean_validation'):
        require(scanner.summarize(index[s] for s in members[name]) == report['splits'][name], 'Split summary mismatch')
    for name, selected in (('tables', index_rows), ('baseline_tables', old), ('local_tables', added), ('local_retained_tables', local_retained)):
        require(tables(selected, scanner) == report[name], 'Tool/source/command/recovery table mismatch: ' + name)
    require(report['source_trajectories'] == len(source_audit) and report['source_tasks'] == len({r['issue'] for r in source_audit})
            and report['source_by_seed'] == seeds and report['source_stages'] == stages and report['raw_tools'] == raw_tools,
            'Source trajectory/call counts mismatch')
    require(report['local_rejected'] == dict(Counter(r['reason'] for r in actual_exclusions)), 'Rejection counts mismatch')
    require(report['local_internal_duplicates'] == len(added) - len(local_unique)
            and report['baseline_replaced'] == len(set(old_index) - set(index))
            and report['net_added'] == len(index) - len(old) and report['merge_duplicates'] == len(expected_links), 'Incremental counts mismatch')
    require(report['recovery_kinds'] == dict(Counter(r['evidence']['kind'] for r in index_rows if r['recovery'])), 'Recovery counts mismatch')
    require(report['limits'] == {'max_context': 32768, 'max_supervised_action': 8192, 'truncate': False}, 'Length policy changed')
    for review in reviews:
        review['retained_after_merge'] = review['sample_id'] in index
        review['split'] = local_index[review['sample_id']]['split']
    require({r['sample_id'] for r in reviews if r['retained_after_merge']}
            == {r['sample_id'] for r in local_retained if r['recovery']}, 'Local recovery review coverage incomplete')
    review_path = output / 'local_recovery_review.jsonl'
    with review_path.open('w', encoding='utf-8') as stream:
        for review in reviews:
            stream.write(json.dumps(review, ensure_ascii=False) + '\n')
    audit_source = root / 'tmp/e05_merge_audit/merged-source-audit.json'
    require(audit_source.is_file(), 'Read-only source audit missing')
    audit = read_json(audit_source)
    require(len(audit['handoff_relation']['old_export_rejections_for_8_selected_attempts']) == 8, 'Auxiliary patch policy audit changed')
    audit_target = output / 'merged-source-audit.json'
    shutil.copyfile(audit_source, audit_target)
    return dict(passed=True, checks=dict(CHECKS), scanner_assertions=scanner.CHECKS['assertions'],
        source_receipts=receipts, split_checks=split_checks, baseline_tensors_checked=len(prior_hashes),
        original_handoff_edits_immutable=len(original_tensors), local_source_renderings_checked=len(local_proofs),
        local_pool_tensors_checked=len(pool_hashes), index_actions=len(index), duplicates=len(expected_links),
        recovery_demotions_reproved=len(demotions),
        local_recovery_reviews=len(reviews), retained_local_recovery_reviews=sum(r['retained_after_merge'] for r in reviews),
        recovery_review_sha256=file_hash(review_path), source_audit_sha256=file_hash(audit_target),
        verifier_sha256=file_hash(Path(__file__)), report_sha256=file_hash(output / 'report.json'),
        source_boundary_proof='Each conditioning message is derived only from a strictly earlier ATIF step; the final assistant consists solely of its structured call. An independent assistant-body probe and full source rerender reproduce every local input, loss start, and tensor fingerprint. Current observations, target prose, future steps, final patch, and tasks reference patches are never inputs to message construction.',
        reconstruction_scope='ATIF reconstruction with explicitly referenced schemas/template; not original requests, served IDs, hidden reasoning, or independent test replay.',
        prior_scope='Prior recorded verification and every original source receipt are checked; every baseline tensor is revalidated and retained tensors are compared in full. Prior external source semantic validation is not rerun.',
        scope='Offline recorded-evidence and output-integrity checks only. No commands from source trajectories were executed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--existing', default='lora/e05-action-extraction-2026-11-25')
    parser.add_argument('--source', default='lora/trajectories-60-2026-11-25')
    parser.add_argument('--output', default='lora/e05-action-extraction-2026-11-25-merged')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    paths = {key: (root / getattr(args, key)).resolve() for key in ('existing', 'source', 'output')}
    require(paths['output'].is_dir() and (paths['output'] / 'report.json').is_file(), 'Wait until merge report is closed')
    result = {'passed': False}
    try:
        result = verify(root, **paths)
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error), checks=dict(CHECKS))
    result['verified_at_utc'] = datetime.now(timezone.utc).isoformat()
    (paths['output'] / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()

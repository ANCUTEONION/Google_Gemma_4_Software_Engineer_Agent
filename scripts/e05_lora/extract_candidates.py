"""Offline candidate extraction. Never execute trajectories or change saved IDs."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics

from . import prepare_mixed as mixed
from .prepare_actions import TOOLS, _hash, _result_ok, _stable_submission

FILES = dict(mixed.FILES, **{f'lora_external_B2.part{i:03d}.jsonl': 'external_B2' for i in range(4)})


def error_in_saved_prompt(messages, call_id, decoded_prompt):
    return any(m.get('role') == 'tool' and m.get('tool_call_id') == call_id
               and isinstance(m.get('content'), str) and bool(m['content'])
               and m['content'] in decoded_prompt for m in messages)


def source_metadata(record, issue, native_catalog):
    source = dict(native_catalog.get(issue.lower(), {}), **record)
    result = {k: source.get(k) for k in ('base_commit', 'source_revision', 'source_row_sha256', 'generating_model')}
    result['source_dataset'] = source.get('source') or source.get('source_dataset')
    return result


def parse_tool_target(text, qualified=True):
    match = re.match(r'<\|tool_call>call:([a-z_]+)\{', text)
    suffix = '}<tool_call|><|tool_response>'
    if not match or not text.endswith(suffix):
        raise ValueError('Not one complete Gemma tool call')
    name, body, args = match[1], text[match.end():-len(suffix)], {}
    while body:
        match = re.match(r'([a-z_]+):', body)
        if not match or match[1] in args:
            raise ValueError('Invalid or duplicate edit argument')
        key, body = match[1], body[match.end():]
        if body.startswith('<|"|>'):
            end = body.find('<|"|>', 5)
            if end < 0:
                raise ValueError('Unclosed Gemma string')
            value, body = body[5:end], body[end + 5:]
        else:
            match = re.match(r'(true|false|null|-?\d+)(?=,|$)', body)
            if not match:
                raise ValueError('Unexpected non-string argument')
            value, body = json.loads(match[1]), body[match.end():]
        args[key] = value
        if body:
            if not body.startswith(','):
                raise ValueError('Invalid separator')
            body = body[1:]
    if qualified and mixed._mixed_args(name, args) is None:
        raise ValueError('Unqualified edit target')
    return name, args


def parse_history_response(text, name):
    prefix = f'response:{name}' + '{value:<|"|>'
    if not text.startswith(prefix):
        raise ValueError('Response tool name or wrapper mismatch')
    value, end = json.JSONDecoder().raw_decode(text, len(prefix))
    if not isinstance(value, dict) or text[end:] != '<|"|>}<tool_response|>':
        raise ValueError('Response JSON does not consume its exact wrapper')
    return value


def history_calls(ids, tokenizer):
    """Consume whole responses before seeking another call, including rejects."""
    call_id, close_id, response_id, response_end_id = [tokenizer.token_to_id(t) for t in
        ('<|tool_call>', '<tool_call|>', '<|tool_response>', '<tool_response|>')]
    cursor, turn, model_frame = 0, 0, False
    turn_marker = tokenizer.token_to_id('<|turn>')
    turn_end_marker = tokenizer.token_to_id('<turn|>')
    while cursor < len(ids):
        try:
            start = ids.index(call_id, cursor)
            close = ids.index(close_id, start + 1)
        except ValueError:
            return
        # Calls in user/system text are data. Start only inside a model turn.
        # The consumed tool JSON is opaque, including any role-marker literals.
        frame = next((i for i in range(start - 1, cursor - 1, -1)
                      if ids[i] in {turn_marker, turn_end_marker}), None)
        if frame is not None:
            role = tokenizer.decode(ids[frame + 1:min(start, frame + 17)], skip_special_tokens=False)
            model_frame = ids[frame] == turn_marker and bool(re.match(r'model(?:\n|<\|channel>)', role))
        if not model_frame:
            cursor = start + 1
            continue
        end = close + 2
        if close + 1 >= len(ids) or ids[close + 1] != response_id:
            yield {'error': 'malformed_context_call_boundary', 'token_start': start}
            return
        target = tokenizer.decode(ids[start:end], skip_special_tokens=False)
        parse_error = None
        try:
            name, args = parse_tool_target(target, qualified=False)
        except ValueError:
            # Still consume the full same-name response of a malformed call;
            # its content must never become a new assistant protocol stream.
            match = re.match(r'<\|tool_call>call:([a-z_]+)\{', target)
            if not match:
                yield {'error': 'unparseable_context_call', 'token_start': start}
                return
            name, args, parse_error = match[1], None, 'unparseable_context_call'
        at, response = end, None
        while at < len(ids):
            try:
                at = ids.index(response_end_id, at)
            except ValueError:
                break
            text = tokenizer.decode(ids[end:at + 1], skip_special_tokens=False)
            try:
                response = parse_history_response(text, name)
                break
            except ValueError:
                at += 1
        if response is None:
            # The existing supervised final edit has no result in its input.
            if end != len(ids):
                yield {'error': 'missing_or_invalid_context_response', 'token_start': start}
            return
        item = dict(turn=turn, token_start=start, token_end=end, response_token_end=at + 1,
                    name=name, args=args, result=response, target_text=target)
        if parse_error:
            item['error'] = parse_error
        yield item
        turn += 1
        cursor = at + 1


def parse_edit_target(text):
    name, args = parse_tool_target(text)
    if name != 'edit_file':
        raise ValueError('Not edit_file')
    return args


def validate_handoff(row):
    ids, labels, mask = (row[k] for k in ('input_ids', 'labels', 'attention_mask'))
    if (not ids or len(ids) != len(labels) or len(ids) != len(mask)
            or any(type(t) is not int or t < 0 for t in ids) or any(t != 1 for t in mask)):
        raise ValueError('Invalid handoff sequence or attention mask')
    start = next((i for i, t in enumerate(labels) if t != -100), None)
    if start is None or start == 0 or labels[start:] != ids[start:]:
        raise ValueError('Labels must supervise exactly the final action tail')
    return start


def action_hash(name, args):
    args = {k: v for k, v in args.items() if k != 'command_kind'}
    if args.get('allow_multiple') is False:
        del args['allow_multiple']
    return _hash([name, args])


def select_unique(rows):
    unique, duplicates = {}, []
    for row in sorted(rows, key=lambda r: (not r['recovery'], r['source'] != 'handoff',
                                          r.get('tier') != 'reconstructed_edit', r.get('tier') != 'native_resolved')):
        key = row['repo'], row['issue'].lower(), row['action_sha256']
        if key in unique:
            duplicates.append(dict(sample_id=row['sample_id'], kept_sample_id=unique[key]['sample_id']))
        else:
            unique[key] = row
    return list(unique.values()), duplicates


def assign_splits(rows):
    # Union task identities with every known repo/base group before assigning.
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]
    for row in rows:
        task = ('task', row['repo'], row['issue'].lower())
        find(task)
        if row.get('base_commit'):
            base = ('base', row['repo'], row['base_commit'])
            parent[find(task)] = find(base)
    flags = defaultdict(set)
    for row in rows:
        if row['source'] == 'handoff':
            flags[find(('task', row['repo'], row['issue'].lower()))].add(row['original_split'])
    for row in rows:
        group = find(('task', row['repo'], row['issue'].lower()))
        choices = flags[group]
        # Validation wins over an original train label in a connected group.
        held_repo = int(hashlib.sha256(('e05-extract-42:' + row['repo']).encode()).hexdigest(), 16) % 10 == 0
        row['split'] = 'validation' if 'validation' in choices or (not choices and held_repo) else 'train'
        row['split_group'] = list(group)
    return rows


def summary(rows):
    lengths = [r['context_tokens'] for r in rows]
    return dict(actions=len(rows), tasks=len({(r['repo'], r['issue'].lower()) for r in rows}),
                unique_input_sequences=len({r['input_ids_sha256'] for r in rows}),
                repositories=len({r['repo'] for r in rows}),
                trajectories=len({(r['source'], r['trajectory_id']) for r in rows}),
                recovery_actions=sum(r['recovery'] for r in rows),
                by_tool=dict(Counter(r['tool_name'] for r in rows)),
                by_tier=dict(Counter(r['tier'] for r in rows)),
                by_source=dict(Counter(r['source'] if r['source'] == 'handoff' else r['tier'] for r in rows)),
                context_tokens=sum(lengths), supervised_tokens=sum(r['supervised_tokens'] for r in rows),
                context_mean=statistics.mean(lengths) if lengths else 0,
                context_median=statistics.median(lengths) if lengths else 0,
                context_max=max(lengths, default=0),
                at_8192=sum(n <= 8192 for n in lengths), at_16384=sum(n <= 16384 for n in lengths))


def extract(root, output):
    from tokenizers import Tokenizer
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    kit = root / 'tmp/e05_mixed_lora/kit'
    handoff = root / 'lora/e05-dataset-handoff-2026-11-23_60_track'
    tokenizer_path = root / 'tmp/e05_lora_training_v1/data/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    manifest = json.loads((kit / 'lora_manifest.json').read_text(encoding='utf-8'))['files']
    native_sources = json.loads((kit / 'lora_sources_native.json').read_text(encoding='utf-8'))
    native_catalog = {t['task_id'].lower(): t for t in native_sources['tasks']}
    handoff_report = json.loads((handoff / 'report.json').read_text(encoding='utf-8'))
    tokenizer_hash = mixed._digest_file(tokenizer_path)
    if tokenizer_hash != handoff_report['tokenizer']['files']['tokenizer.json']:
        raise ValueError('Handoff tokenizer identity mismatch')
    receipts = {}
    for name in FILES:
        path = kit / name
        receipt = dict(sha256=mixed._digest_file(path), bytes=path.stat().st_size)
        if any(receipt[k] != manifest[name][k] for k in receipt):
            raise ValueError('Kit manifest mismatch: ' + name)
        receipts[str(path.relative_to(root))] = receipt
    for name in ('lora_sources.json', 'lora_sources_native.json', 'lora_sources_external_A.json',
                 'lora_sources_external_B.json', 'lora_sources_external_B2.json', 'lora_teacher_licence.txt'):
        path = kit / name
        receipts[str(path.relative_to(root))] = dict(sha256=mixed._digest_file(path), bytes=path.stat().st_size)
    for name in ('train.jsonl', 'validation.jsonl', 'tasks.json', 'report.json'):
        path = handoff / name
        receipts[str(path.relative_to(root))] = dict(sha256=mixed._digest_file(path), bytes=path.stat().st_size)
    public_path = root / 'gemma-4-developer-agent/tasks.jsonl'
    public_repos = {mixed._repo(json.loads(line)['repo']) for line in public_path.read_text(encoding='utf-8').splitlines()}
    tasks = json.loads((handoff / 'tasks.json').read_text(encoding='utf-8'))['tasks']
    call_token, close_token, response_token = [tokenizer.token_to_id(t) for t in ('<|tool_call>', '<tool_call|>', '<|tool_response>')]
    metadata, counts, excluded, issues = [], Counter(), Counter(), defaultdict(set)
    pool_path = output / '_candidate_pool.jsonl.gz'
    ledger = (output / 'exclusions.jsonl').open('w', encoding='utf-8')
    pool = gzip.open(pool_path, 'wt', encoding='utf-8', compresslevel=1)
    def reject(reason, coord):
        excluded[reason] += 1
        ledger.write(json.dumps(dict(coord, reason=reason), ensure_ascii=False) + '\n')
    def accept(meta, ids, start):
        meta.update(context_tokens=len(ids), supervised_tokens=len(ids) - start,
                    input_ids_sha256=_hash(ids), public_repository_overlap=meta['repo'] in public_repos)
        if len(ids) > 32768 or len(ids) - start > 8192:
            reject('context_or_action_over_limit', meta)
            return False
        metadata.append(meta)
        pool.write(json.dumps(dict(meta, input_ids=ids, loss_start=start), ensure_ascii=False, separators=(',', ':')) + '\n')
        return True
    for split in ('train', 'validation'):
        for line_no, line in enumerate((handoff / (split + '.jsonl')).open(encoding='utf-8'), 1):
            row = json.loads(line)
            counts['handoff_exported_edits'] += 1
            start = validate_handoff(row)
            target = tokenizer.decode(row['input_ids'][start:], skip_special_tokens=False)
            args = parse_edit_target(target)
            p = row['provenance']
            task = tasks[p['task_id']]
            accept(dict(sample_id=f'handoff:{split}:{line_no}', source='handoff', tier='reconstructed_edit',
                        repo=mixed._repo(task['repo']), issue=p['task_id'], base_commit=p['base_commit'],
                        original_split=split, trajectory_id=p['attempt'], provenance=p,
                        source_file=str((handoff / (split + '.jsonl')).relative_to(root)), line=line_no,
                        tool_name='edit_file', arguments=args, target_text=target, recovery=False,
                        action_sha256=action_hash('edit_file', args),
                        evidence={'kind': 'handoff_exporter_surviving_edit', 'independently_replayed': False},
                        tokenizer_identity_sha256=row['tokenizer_identity_sha256'],
                        reconstruction_settings=row['reconstruction_settings'],
                        native_token_ids=False), row['input_ids'], start)
            history, file_state, submitted = [], {}, False
            for step in history_calls(row['input_ids'], tokenizer):
                at = dict(source_file=str((handoff / (split + '.jsonl')).relative_to(root)), line=line_no,
                          token_start=step.get('token_start'))
                if 'error' in step:
                    reject(step['error'], at)
                    file_state.clear()
                    continue
                counts['handoff_context_calls'] += 1
                name, raw, result = step['name'], step['args'], step['result']
                args = mixed._mixed_args(name, raw)
                old_state = file_state.get(args.get('filepath')) if args else None
                call_id = f"context-token:{step['token_start']}"
                evidence = mixed._recovery(name, args, result, history, file_state) if args and _result_ok(name, result) else None
                if evidence:
                    previous = next(h for h in history if h['call_id'] == evidence['error_call_id'])
                    prefix_text = tokenizer.decode(row['input_ids'][:step['token_start']], skip_special_tokens=False)
                    if previous['response_segment'] not in prefix_text:
                        evidence = None
                response_segment = tokenizer.decode(row['input_ids'][step['token_end']:step['response_token_end']], skip_special_tokens=False)
                history.append(dict(name=name, args=raw, result=result, call_id=call_id, turn=step['turn'],
                                    file_state=old_state, response_segment=response_segment))
                if name == 'run_command' or (name in {'write_file', 'edit_file'} and args is None):
                    file_state.clear()
                if args and _result_ok(name, result):
                    path = args.get('filepath')
                    if name == 'read_file':
                        content = mixed._full_read(args, result)
                        if content is not None:
                            file_state[path] = content
                    elif name == 'edit_file' and path in file_state:
                        old = file_state[path]
                        if old.count(args['old_string']) == 1:
                            file_state[path] = old.replace(args['old_string'], args['new_string'], 1)
                        else:
                            del file_state[path]
                    elif name == 'write_file':
                        file_state[path] = args['content']
                if submitted:
                    reject('context_after_first_submit', at)
                    continue
                submitted = name == 'submit_patch'
                if args is None:
                    reject('context_unqualified_arguments_' + name, at)
                    continue
                if not _result_ok(name, result):
                    reject('context_failed_unknown_result_' + name, at)
                    continue
                if name == 'submit_patch':
                    reject('context_submission_final_patch_stability_unknown', at)
                    continue
                if evidence:
                    evidence['error_visible_in_conditioning'] = True
                else:
                    evidence = dict(kind='reconstructed_context_tool_success', scope='recorded_reconstructed_tool_execution', independently_replayed=False)
                evidence['success_observation_sha256'] = _hash(result)
                meta = dict(at, sample_id=f"handoff-context:{split}:{line_no}:{step['token_start']}",
                            source='handoff', tier='reconstructed_context', repo=mixed._repo(task['repo']),
                            issue=p['task_id'], base_commit=p['base_commit'], original_split=split,
                            trajectory_id=p['attempt'], container_target_provenance=p,
                            history_token_start=step['token_start'], history_token_end=step['token_end'],
                            history_response_token_end=step['response_token_end'], history_turn=step['turn'],
                            tool_name=name, arguments=raw, target_text=step['target_text'],
                            action_sha256=action_hash(name, args), recovery='error_call_id' in evidence,
                            evidence=evidence, native_token_ids=False,
                            tokenizer_identity_sha256=row['tokenizer_identity_sha256'],
                            reconstruction_settings=row['reconstruction_settings'])
                if accept(meta, row['input_ids'][:step['token_end']], step['token_start']) and meta['recovery']:
                    previous['recovered'] = True
    for filename, tier in FILES.items():
        native = tier == 'native_resolved'
        print('Extracting ' + filename, flush=True)
        with (kit / filename).open(encoding='utf-8') as stream:
            for line_no, line in enumerate(stream, 1):
                record = json.loads(line)
                counts[tier + '_trajectories'] += 1
                coord = dict(source_file=filename, line=line_no, trajectory_id=record.get('id'))
                if native and (record.get('tier') != tier or record.get('resolved') is not True
                               or record.get('capture_complete') is not True or record.get('incomplete_captures')):
                    reject('unresolved_or_incomplete_native', coord)
                    continue
                if not native and (record.get('source_resolved_label') is not True
                                   or record.get('tier') not in {None, tier, tier.replace('external_', 'external_tier')}):
                    reject('unresolved_or_wrong_external_tier', coord)
                    continue
                repo = mixed._repo(record.get('repository') or record.get('repo'))
                issue = record.get('task_id') or record.get('issue_id') or record.get('instance')
                if not repo or not isinstance(issue, str) or not issue:
                    reject('missing_task_identity', coord)
                    continue
                issues[issue.lower()].add(repo)
                turns = list(mixed._turns(record, native))
                calls_all = [dict(response_message={'tool_calls': t[2]}) for t in turns]
                if not native:
                    acting = sum(len(t[2]) for t in turns)
                    last_submit = bool(turns and len(turns[-1][2]) == 1 and turns[-1][2][0]['function']['name'] == 'submit_patch')
                    if record.get('tool_calls') not in ({acting, acting - 1} if last_submit else {acting}):
                        reject('external_action_count_mismatch', coord)
                        continue
                history, file_state, submitted = [], {}, False
                # Independent exact prefix encodings use the tokenizer's batch API.
                # No prefix is truncated, reconstructed or inferred from another.
                encoded = {}
                if not native:
                    pending = []
                    stopped = False
                    for turn_no, saved, saved_calls, observation, schema in turns:
                        if stopped:
                            break
                        stopped = any(c.get('function', {}).get('name') == 'submit_patch' for c in saved_calls)
                        if len(saved_calls) != 1 or not schema:
                            continue
                        function = saved_calls[0].get('function', {})
                        tool_name = function.get('name')
                        qualified = mixed._mixed_args(tool_name, mixed._object(function.get('arguments')))
                        if (qualified is not None and _result_ok(tool_name, observation)
                                and saved.get('context_tokens', 32769) <= 32768
                                and isinstance(saved.get('prefix'), str) and saved['prefix']):
                            pending.append((turn_no, saved['prefix']))
                    for first in range(0, len(pending), 8):
                        batch = pending[first:first + 8]
                        for item, encoding in zip(batch, tokenizer.encode_batch([p for _, p in batch], add_special_tokens=False)):
                            encoded[item[0]] = encoding.ids
                for index, ex, calls, result, tools in turns:
                    counts[tier + '_assistant_turns'] += 1
                    at = dict(coord, turn=index)
                    if submitted:
                        reject('after_first_submit', at)
                        continue
                    submitted = any(c.get('function', {}).get('name') == 'submit_patch' for c in calls)
                    if len(calls) != 1 or not tools:
                        reject('not_single_tool_or_no_schema', at)
                        continue
                    call = calls[0]
                    name = call.get('function', {}).get('name')
                    raw = mixed._object(call.get('function', {}).get('arguments'))
                    args = mixed._mixed_args(name, raw)
                    old_state = file_state.get(args.get('filepath')) if args else None
                    evidence = mixed._recovery(name, args, result, history, file_state) if args and _result_ok(name, result) else None
                    if evidence and not mixed._error_in_conditioning(record, ex, native, evidence):
                        evidence = None
                        counts['recovery_error_not_in_conditioning'] += 1
                    history.append(dict(name=name, args=raw, result=result, call_id=call.get('id'), turn=index, file_state=old_state))
                    if name == 'run_command' or (name in {'write_file', 'edit_file'} and args is None):
                        file_state.clear()
                    if args and _result_ok(name, result):
                        path = args.get('filepath')
                        if name == 'read_file':
                            content = mixed._full_read(args, result)
                            if content is not None:
                                file_state[path] = content
                        elif name == 'edit_file' and path in file_state:
                            old = file_state[path]
                            if old.count(args['old_string']) == 1:
                                file_state[path] = old.replace(args['old_string'], args['new_string'], 1)
                            else:
                                del file_state[path]
                        elif name == 'write_file':
                            file_state[path] = args['content']
                    if name not in TOOLS or (native and (ex.get('finish_reason') != 'tool_calls' or ex.get('native_tool_schema_violations') != [])):
                        reject('unsupported_truncated_or_schema_invalid', at)
                        continue
                    if args is None:
                        reject('unqualified_arguments_' + name, at)
                        continue
                    if not _result_ok(name, result):
                        reject('failed_unknown_or_missing_result_' + name, at)
                        continue
                    if name == 'submit_patch' and not _stable_submission(calls_all, index):
                        reject('submission_followed_by_possible_mutation', at)
                        continue
                    target = ex.get('completion_token_ids')
                    prompt = ex.get('prompt_token_ids') if native else None
                    if not isinstance(target, list) or not target or any(type(t) is not int or t < 0 for t in target):
                        reject('missing_saved_completion_ids', at)
                        continue
                    if not native:
                        prefix = ex.get('prefix')
                        if not isinstance(prefix, str) or not prefix:
                            reject('missing_external_prefix', at)
                            continue
                        if ex.get('context_tokens', 32769) > 32768:
                            reject('context_or_action_over_limit', at)
                            continue
                        prompt = encoded[index]
                    if not isinstance(prompt, list) or not prompt or any(type(t) is not int or t < 0 for t in prompt):
                        reject('missing_saved_prompt_ids', at)
                        continue
                    if any(ex.get(k) != v for k, v in (('prompt_tokens', len(prompt)), ('completion_tokens', len(target)), ('context_tokens', len(prompt) + len(target)))):
                        reject('token_length_metadata_mismatch', at)
                        continue
                    if target.count(call_token) != 1 or target[-2:] != [close_token, response_token]:
                        reject('invalid_tool_token_boundary', at)
                        continue
                    offset = target.index(call_token)
                    if evidence and not error_in_saved_prompt(
                            ex.get('request', {}).get('messages', []) if native else record.get('messages', []),
                            evidence['error_call_id'], tokenizer.decode(prompt, skip_special_tokens=False)):
                        counts['recovery_error_absent_from_saved_prompt'] += 1
                        evidence = None
                    target_text = tokenizer.decode(target[offset:], skip_special_tokens=False)
                    try:
                        saved_name, saved_args = parse_tool_target(target_text)
                    except ValueError:
                        reject('unparseable_saved_action', at)
                        continue
                    saved_qualified = mixed._mixed_args(saved_name, saved_args)
                    if saved_name != name or action_hash(name, saved_qualified) != action_hash(name, args):
                        reject('saved_target_differs_from_observed_action', at)
                        continue
                    if evidence:
                        evidence['error_visible_in_conditioning'] = True
                    else:
                        evidence = dict(kind='recorded_native_tool_success' if native else 'adapted_source_tool_success', independently_replayed=False)
                    evidence['success_observation_sha256'] = _hash(result)
                    meta = dict(at, sample_id=f'{filename}:{line_no}:{index}', source='kit', tier=tier,
                                repo=repo, issue=issue, tool_name=name, arguments=raw,
                                target_text=target_text,
                                action_sha256=action_hash(name, args), recovery='error_call_id' in evidence,
                                evidence=evidence, native_token_ids=native and ex.get('served_ids_unchanged') is True,
                                served_ids_unchanged=ex.get('served_ids_unchanged'),
                                canonical_target_matches=ex.get('canonical_target_matches'), redactions=ex.get('redactions'),
                                target_arguments_match_observed_action=True,
                                observations_replayed=record.get('observations_replayed'),
                                source_commands_executed=record.get('source_commands_executed'),
                                regraded=record.get('regraded', record.get('regraded_for_packaging')),
                                source_success_label=True, source_revision=record.get('source_revision'),
                                seed=record.get('seed'), tool_call_id=call.get('id'),
                                saved_turn=ex.get('turn'), attempt_rank=record.get('attempt_rank'),
                                action_sequence_sha256=record.get('action_sequence_sha256'),
                                request_sha256=ex.get('request_sha256'), response_sha256=ex.get('response_sha256'),
                                conversion_flags=record.get('conversion_flags'),
                                repository_license=record.get('repository_license'), license=record.get('license'),
                                source_success_field='resolved' if native else 'source_resolved_label')
                    meta.update(source_metadata(record, issue, native_catalog))
                    accepted = accept(meta, prompt + target, len(prompt) + offset)
                    if accepted and meta['recovery']:
                        for previous in history:
                            if previous['call_id'] == evidence['error_call_id']:
                                previous['recovered'] = True
    pool.close()
    conflicts = {issue: sorted(repos) for issue, repos in issues.items() if len(repos) > 1}
    clean = []
    for row in metadata:
        if row['issue'].lower() in conflicts:
            reject('repository_identity_conflict', {'sample_id': row['sample_id']})
        else:
            clean.append(row)
    unique, duplicates = select_unique(clean)
    # Assign splits before dedup too: a dropped validation duplicate must still lock its group.
    assign_splits(clean)
    keep = {r['sample_id']: r for r in unique}
    handles = {name: gzip.open(output / (name + '.jsonl.gz'), 'wt', encoding='utf-8', compresslevel=1)
               for name in ('combined_train', 'combined_validation', 'clean_train', 'clean_validation', 'recovery')}
    for line in gzip.open(pool_path, 'rt', encoding='utf-8'):
        row = json.loads(line)
        meta = keep.get(row['sample_id'])
        if meta is None:
            continue
        row.update(split=meta['split'], split_group=meta['split_group'])
        ids, start = row['input_ids'], row.pop('loss_start')
        row['labels'] = [-100] * start + ids[start:]
        row['attention_mask'] = [1] * len(ids)
        text = json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
        handles['combined_' + row['split']].write(text)
        if not row['public_repository_overlap']:
            handles['clean_' + row['split']].write(text)
        if row['recovery']:
            handles['recovery'].write(text)
    for handle in handles.values():
        handle.close()
    pool_path.unlink()
    ledger.close()
    for filename, rows in (('candidates.jsonl', unique), ('duplicates.jsonl', duplicates)):
        with (output / filename).open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = dict(limits={'max_context': 32768, 'max_supervised_action': 8192, 'truncate': False},
                  tokenizer_sha256=tokenizer_hash, source_files=receipts,
                  kit_manifest_sha256=mixed._digest_file(kit / 'lora_manifest.json'),
                  public_task_file_sha256=mixed._digest_file(public_path), public_repositories=sorted(public_repos),
                  stages=dict(counts), rejected=dict(excluded), duplicates=len(duplicates),
                  repository_identity_conflicts=conflicts, before_dedup=summary(clean), all=summary(unique),
                  handoff=summary([r for r in unique if r['source'] == 'handoff']),
                  handoff_original=summary([r for r in unique if r['tier'] == 'reconstructed_edit']),
                  handoff_history=summary([r for r in unique if r['tier'] == 'reconstructed_context']),
                  kit=summary([r for r in unique if r['source'] == 'kit']),
                  recovery=summary([r for r in unique if r['recovery']]),
                  recovery_kinds=dict(Counter(r['evidence']['kind'] for r in unique if r['recovery'])),
                  splits={name: summary([r for r in unique if r['split'] == split and (not clean_only or not r['public_repository_overlap'])])
                          for name, split, clean_only in [('combined_train','train',False),('combined_validation','validation',False),('clean_train','train',True),('clean_validation','validation',True)]})
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('all', 'handoff', 'kit', 'recovery', 'duplicates')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--output', default='lora/e05-action-extraction-2026-11-25')
    args = parser.parse_args()
    extract(args.root, args.output)

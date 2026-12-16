"""Incrementally merge recorded ATIF actions; never execute source commands."""
import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

from . import extract_candidates as base
from . import prepare_mixed as mixed
from .prepare_actions import TOOLS, _hash, _result_ok, _stable_submission, _workspace_path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def atif_turns(record):
    """Convert earlier ATIF steps only; target prose/result are not conditioning."""
    messages, seen = [], set()
    for index, step in enumerate(record['steps']):
        role, content = step['source'], step.get('message', '')
        if not isinstance(content, str):
            raise ValueError('non-text ATIF message')
        if role in {'system', 'user'}:
            messages.append({'role': role, 'content': content})
            continue
        if role != 'agent':
            raise ValueError('unknown ATIF role')
        calls = step.get('tool_calls') or []
        if not calls:
            messages.append({'role': 'assistant', 'content': content})
            continue
        if len(calls) != 1:
            raise ValueError('single call required for paired ATIF observation')
        raw = calls[0]
        call_id, name = raw.get('tool_call_id'), raw.get('function_name')
        if not call_id or call_id in seen:
            raise ValueError('missing or duplicate call id')
        seen.add(call_id)
        observation = step.get('observation') or {}
        if observation.get('extra', {}).get('tool_name') != name:
            raise ValueError('observation tool name mismatch')
        result = mixed._object(observation.get('content'))
        if result is None:
            raise ValueError('invalid observation JSON')
        call = {'id': call_id, 'type': 'function',
                'function': {'name': name, 'arguments': copy.deepcopy(raw.get('arguments'))}}
        turn = dict(index=index, step_id=step.get('step_id'), call=call,
                    result=result, messages=copy.deepcopy(messages),
                    observation_text=observation['content'])
        yield turn
        # Visible ATIF prose precedes its call. Split assistant messages retain
        # that ordering under the template's consecutive-model continuation.
        if content:
            messages.append({'role': 'assistant', 'content': content})
        messages.append({'role': 'assistant', 'content': '', 'tool_calls': [call]})
        messages.append({'role': 'tool', 'name': name, 'tool_call_id': call_id,
                         'content': observation['content']})


def load_renderer(root):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(
        tokenizer_file=str(root / 'tmp/e05_lora_training_v1/data/tokenizer.json'),
        bos_token='<bos>', eos_token='<eos>',
        chat_template=(root / 'lora/e05-trajectory-collection/.work/gemma-template/chat_template.jinja').read_text(encoding='utf-8'))


def encode_action(tokenizer, tools, turn):
    messages = turn['messages'] + [{'role': 'assistant', 'content': '', 'tool_calls': [turn['call']]}]
    ids = tokenizer.apply_chat_template(messages, tools=tools, enable_thinking=False,
                                         add_generation_prompt=False, tokenize=True, return_dict=False)
    call, close, response = [tokenizer.convert_tokens_to_ids(t) for t in
                            ('<|tool_call>', '<tool_call|>', '<|tool_response>')]
    if not ids or ids[-2:] != [close, response] or call not in ids:
        raise ValueError('invalid target boundary')
    start = len(ids) - 1 - ids[::-1].index(call)
    text = tokenizer.decode(ids[start:], skip_special_tokens=False)
    name, args = base.parse_tool_target(text)
    expected = turn['call']['function']
    qualified = mixed._mixed_args(name, args)
    expected_args = mixed._mixed_args(expected['name'], expected['arguments'])
    if (name != expected['name'] or qualified is None or expected_args is None
            or base.action_hash(name, qualified) != base.action_hash(name, expected_args)
            or ids[start:].count(call) != 1):
        raise ValueError('invalid target boundary or mismatched arguments')
    # The last marker can be injected inside an argument; the parser/argument
    # equality above must still recover the entire intended function call.
    return ids, start, text


def submission_stable(turns, index):
    examples = []
    for turn in turns:
        call = copy.deepcopy(turn['call'])
        call['function']['arguments'] = json.dumps(call['function']['arguments'], ensure_ascii=False)
        examples.append({'response_message': {'tool_calls': [call]}})
    return _stable_submission(examples, index)


def local_recovery(name, args, result, history, file_state):
    evidence = mixed._recovery(name, args, result, history, file_state)
    if evidence and name == 'run_command':
        failed_at = next(i for i,h in enumerate(history) if h['call_id'] == evidence['error_call_id'])
        source_edits = 0
        for step in history[failed_at+1:]:
            if step['name'] in {'edit_file','write_file'} and _result_ok(step['name'],step['result']):
                raw = step['args']
                path = _workspace_path(raw.get('filepath')) if isinstance(raw,dict) else None
                if path is None:
                    return None, 'unknown_mutation_between_failure_and_pass'
                parts, filename = path.lower().split('/'), path.lower().split('/')[-1]
                if (any(p in {'test','tests','testing','__tests__'} for p in parts[:-1])
                        or filename.startswith('test_') or filename.endswith('_test.py') or filename=='conftest.py'):
                    return None, 'test_changed_between_failure_and_pass'
                if mixed._mixed_args(step['name'], raw) is not None:
                    source_edits += 1
            elif step['name'] == 'run_command' and mixed._mixed_args('run_command',step['args']) is None:
                return None, 'unknown_command_between_failure_and_pass'
        if not source_edits:
            return None, 'no_source_edit_between_failure_and_pass'
    if evidence or name != 'read_file':
        return evidence, None
    # Native read_file clamps end_line to file length before range validation.
    # Its exact ValueError differs from the external adapter's view_range text.
    for previous in reversed(history):
        if previous['name'] != 'read_file' or previous.get('recovered'):
            continue
        before, failed = previous['args'], previous['result']
        if not isinstance(before,dict) or not isinstance(failed,dict) or not mixed._error(failed):
            continue
        match = re.fullmatch(r'start_line \((\d+)\) cannot be greater than end_line \((\d+)\)',str(failed.get('error_message','')))
        total, start, end = (result.get(k) for k in ('total_lines','start_line','end_line'))
        if (match and failed.get('error_type')=='ValueError' and _workspace_path(before.get('filepath'))==args['filepath']
                and _workspace_path(result.get('filepath'))==args['filepath'] and before != args
                and all(type(v) is int for v in (total,start,end)) and total >= 1
                and type(before.get('start_line')) is int and type(before.get('end_line')) is int
                and int(match[1])==before['start_line'] > int(match[2])==min(before['end_line'],total)
                and 1 <= start <= end <= total and args.get('start_line',1)==start
                and args.get('end_line',end)==end and result.get('is_truncated') is False
                and isinstance(result.get('content'),str)
                and end-start+1 in {len(result['content'].splitlines()),len(result['content'].split('\n'))}):
            return dict(kind='verified_read_range_correction', scope='recorded_native_tool_contract',
                        error_call_id=previous['call_id'],error_turn=previous['turn'],
                        error_observation_sha256=_hash(failed),success_observation_sha256=_hash(result),
                        filepath=args['filepath'],total_lines=total,captured_content_sha256=_hash(result['content'])),None
    return None,None


def merge_unique(existing, added):
    kept = {}
    for row in sorted(existing + added, key=lambda r: not r['recovery']):
        key = row['repo'], row['issue'].lower(), row['action_sha256']
        kept.setdefault(key, row)
    links = []
    for row in existing + added:
        winner = kept[row['repo'], row['issue'].lower(), row['action_sha256']]
        if row['sample_id'] != winner['sample_id']:
            links.append(dict(sample_id=row['sample_id'], kept_sample_id=winner['sample_id']))
    return list(kept.values()), links


def lock_splits(rows, anchors):
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]
    def task(row):
        return 'task', row['repo'], row['issue'].lower()
    for row in rows + anchors:
        group = task(row)
        find(group)
        if row.get('base_commit'):
            parent[find(group)] = find(('base', row['repo'], row['base_commit']))
    flags = defaultdict(set)
    for row in anchors:
        flags[find(task(row))].add(row['split'])
    if any(len(splits) > 1 for splits in flags.values()):
        raise ValueError('new evidence connects conflicting frozen split anchors')
    for row in rows:
        group = find(task(row))
        choices = flags[group]
        held = int(hashlib.sha256(('e05-extract-42:' + row['repo']).encode()).hexdigest(), 16) % 10 == 0
        row['split'] = next(iter(choices)) if choices else ('validation' if held else 'train')
        row['split_group'] = list(group)


def count_tables(rows):
    tools = Counter(r['tool_name'] for r in rows)
    tiers, commands, recovery = {}, {}, {}
    for tier in sorted({r['tier'] for r in rows}):
        selected = [r for r in rows if r['tier'] == tier]
        tiers[tier] = dict(total=len(selected), **dict(Counter(r['tool_name'] for r in selected)))
        commands[tier] = dict(Counter(mixed._mixed_args(r['tool_name'], r['arguments'])['command_kind']
                                      for r in selected if r['tool_name'] == 'run_command'))
        recovery[tier] = dict(Counter(r['evidence']['kind'] for r in selected if r['recovery']))
    return dict(tools=dict(tools), by_tier=tiers, command_kinds_by_tier=commands,
                command_kinds=dict(sum((Counter(v) for v in commands.values()), Counter())),
                recovery_by_tier=recovery)


def run(root, existing, source, output):
    root, existing, source, output = map(lambda p: Path(p).resolve(), (root, existing, source, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    prior_report = json.loads((existing / 'report.json').read_text(encoding='utf-8'))
    verification = json.loads((existing / 'verification.json').read_text(encoding='utf-8'))
    if verification.get('passed') is not True or verification['report_sha256'] != mixed._digest_file(existing / 'report.json'):
        raise ValueError('existing verification receipt mismatch')
    old = [json.loads(line) for line in (existing / 'candidates.jsonl').open(encoding='utf-8')]
    if len(old) != prior_report['all']['actions'] or len({r['sample_id'] for r in old}) != len(old):
        raise ValueError('existing candidate index mismatch')
    archive = root / 'lora/e05-dataset-handoff-2026-11-23_60_edit_action.tar.gz'
    with tarfile.open(archive) as stream:
        manifest = json.load(stream.extractfile('tasks.json'))['tasks']
        handoff_report = json.load(stream.extractfile('report.json'))
    anchors = old + [dict(repo=mixed._repo(t['repo']), issue=issue,
                         base_commit=t['base_commit'], split=t['split']) for issue, t in manifest.items()]
    tasks = json.loads((source / 'tasks.json').read_text(encoding='utf-8'))
    renderer = load_renderer(root)
    native_file = root / 'tmp/e05_mixed_lora/kit/lora_native_resolved.jsonl'
    with native_file.open(encoding='utf-8') as stream:
        native = json.loads(next(stream))
    tools = [t for t in native['sft_examples'][0]['request']['tools'] if t['function']['name'] in TOOLS]
    if {t['function']['name'] for t in tools} != TOOLS:
        raise ValueError('reference tool schemas incomplete')
    rendering = output / 'rendering'
    rendering.mkdir()
    (rendering / 'chat_template.jinja').write_text(renderer.chat_template, encoding='utf-8')
    write_json(rendering / 'tools.json', tools)
    input_paths = [existing / name for name in ('report.json', 'verification.json', 'candidates.jsonl',
                   'combined_train.jsonl.gz', 'combined_validation.jsonl.gz', 'clean_train.jsonl.gz', 'clean_validation.jsonl.gz')]
    input_paths += [source / name for name in ('trajectories.jsonl', 'tasks.json', 'report.json')]
    input_paths += [archive, root / 'tmp/e05_lora_training_v1/data/tokenizer.json',
                    rendering / 'chat_template.jinja', rendering / 'tools.json']
    receipts = {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=mixed._digest_file(p)) for p in input_paths}
    if mixed._digest_file(root / 'tmp/e05_lora_training_v1/data/tokenizer.json') != prior_report['tokenizer_sha256']:
        raise ValueError('tokenizer changed')
    added, excluded, all_turns, source_rows = [], [], [], []
    pool = output / 'local_candidates.jsonl.gz'
    counts, reasons, demotions = Counter(), Counter(), []
    with gzip.open(pool, 'wt', encoding='utf-8', compresslevel=1) as target:
        for line_no, line in enumerate((source / 'trajectories.jsonl').open(encoding='utf-8'), 1):
            record = json.loads(line)
            outcome = record['outcome']
            if (outcome.get('status') != 'completed' or any(outcome.get(k) is not True for k in
                ('resolved', 'verification_resolved', 'seed_verified', 'source_only')) or outcome.get('verification_exit_code') != 0):
                raise ValueError('source success label mismatch')
            issue, repo, seed = record['task_id'], mixed._repo(record['repo']), record['seed']
            if repo != mixed._repo(tasks[issue]['repo']) or record['base_commit'] != tasks[issue]['base_commit']:
                raise ValueError('source task metadata mismatch')
            if repo != mixed._repo(manifest[issue]['repo']) or record['base_commit'] != manifest[issue]['base_commit']:
                raise ValueError('handoff manifest task metadata mismatch')
            turns = list(atif_turns(record))
            history, file_state, submitted = [], {}, False
            print(f'Local {line_no}: {issue}/seed_{seed}', flush=True)
            audit = [a for a in handoff_report['audit'] if a.get('task_id') == issue and a.get('seed') == seed]
            source_rows.append(dict(line=line_no, issue=issue, seed=seed, outcome=outcome,
                                    source_trace=record['source_trace'], old_export_audit=audit))
            for turn in turns:
                function = turn['call']['function']
                name, raw, result = function['name'], function['arguments'], turn['result']
                args = mixed._mixed_args(name, raw)
                coord = dict(source_line=line_no, issue=issue, seed=seed, step_id=turn['step_id'], tool_name=name)
                counts['raw_calls'] += 1
                counts['recorded_success'] += _result_ok(name, result)
                old_state = file_state.get(args.get('filepath')) if args else None
                evidence, demotion = local_recovery(name, args, result, history, file_state) if args is not None and _result_ok(name, result) else (None,None)
                if demotion:
                    demotions.append(dict(coord, reason=demotion))
                history.append(dict(name=name, args=raw, result=result, call_id=turn['call']['id'],
                                    turn=turn['index'], file_state=old_state))
                if name == 'run_command' or (name in {'write_file', 'edit_file'} and args is None):
                    file_state.clear()
                if args is not None and _result_ok(name, result):
                    path = args.get('filepath')
                    if name == 'read_file':
                        full = mixed._full_read(args, result)
                        if full is not None:
                            file_state[path] = full
                    elif name == 'edit_file' and path in file_state:
                        old_text = file_state[path]
                        if old_text.count(args['old_string']) == 1:
                            file_state[path] = old_text.replace(args['old_string'], args['new_string'], 1)
                        else:
                            del file_state[path]
                    elif name == 'write_file':
                        file_state[path] = args['content']
                reason = None
                if submitted:
                    reason = 'after_first_submit'
                elif args is None:
                    reason = 'unqualified_arguments'
                elif not _result_ok(name, result):
                    reason = 'failed_or_unknown_result'
                elif name == 'submit_patch' and not submission_stable(turns, turns.index(turn)):
                    reason = 'submit_followed_by_possible_mutation'
                submitted = submitted or name == 'submit_patch'
                all_turns.append(dict(coord, result_ok=_result_ok(name, result), arguments_qualified=args is not None))
                if reason is None:
                    try:
                        ids, start, text = encode_action(renderer, tools, turn)
                    except ValueError as error:
                        reason = 'encoding_rejected:' + str(error)
                if reason is None and (len(ids) > 32768 or len(ids) - start > 8192):
                    reason = 'context_or_action_over_limit'
                if reason:
                    reasons[reason] += 1
                    excluded.append(dict(coord, reason=reason))
                    continue
                if evidence:
                    previous = next(h for h in history if h['call_id'] == evidence['error_call_id'])
                    if not base.error_in_saved_prompt(turn['messages'], evidence['error_call_id'], renderer.decode(ids[:start], skip_special_tokens=False)):
                        evidence = None
                is_recovery = evidence is not None
                if evidence:
                    evidence['error_visible_in_conditioning'] = True
                    previous['recovered'] = True
                else:
                    evidence = dict(kind='recorded_atif_tool_success', independently_replayed=False)
                evidence['success_observation_sha256'] = _hash(result)
                meta = dict(sample_id=f'local-atif:{line_no}:{turn["step_id"]}', source='local_atif', tier='atif_reconstructed',
                            source_file=str((source / 'trajectories.jsonl').relative_to(root)), line=line_no,
                            trajectory_id=f'{issue}/seed_{seed}', repo=repo, issue=issue, seed=seed,
                            base_commit=record['base_commit'], source_trace=record['source_trace'],
                            step_id=turn['step_id'], turn=turn['index'], tool_call_id=turn['call']['id'],
                            tool_name=name, arguments=raw, target_text=text,
                            action_sha256=base.action_hash(name, args), recovery=is_recovery, evidence=evidence,
                            native_token_ids=False, source_success_label=True, source_success_independently_replayed=False,
                            actual_request_available=False, original_tool_schema_available=False,
                            reconstruction_settings=dict(enable_thinking=False, target_prose_removed=True,
                                                         target_reasoning_removed=True, history='ATIF prior steps; visible prose before call; no original request compression'),
                            old_export_audit_reasons=sorted({a.get('reason', a.get('status', 'unknown')) for a in audit}),
                            source_outcome=outcome, final_patch_sha256=_hash(record['final_patch']),
                            context_tokens=len(ids), supervised_tokens=len(ids)-start, input_ids_sha256=_hash(ids),
                            public_repository_overlap=repo in prior_report['public_repositories'])
                added.append(meta)
                row = dict(meta, input_ids=ids, attention_mask=[1]*len(ids), labels=[-100]*start+ids[start:])
                target.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    lock_splits(old + added, anchors)
    unique, links = merge_unique(old, added)
    keep = {r['sample_id']: r for r in unique}
    names = ('combined_train', 'combined_validation', 'clean_train', 'clean_validation', 'recovery')
    handles = {n: gzip.open(output / (n+'.jsonl.gz'), 'wt', encoding='utf-8', compresslevel=1) for n in names}
    paths = [existing / (n+'.jsonl.gz') for n in ('combined_train', 'combined_validation')] + [pool]
    written = set()
    try:
        for path in paths:
            print('Merging ' + path.name, flush=True)
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    meta = keep.get(row['sample_id'])
                    if meta is None:
                        continue
                    if row['sample_id'] in written:
                        raise ValueError('duplicate output sample id')
                    written.add(row['sample_id'])
                    row.update(split=meta['split'], split_group=meta['split_group'])
                    text = json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                    handles['combined_'+row['split']].write(text)
                    if not row['public_repository_overlap']:
                        handles['clean_'+row['split']].write(text)
                    if row['recovery']:
                        handles['recovery'].write(text)
    finally:
        for handle in handles.values():
            handle.close()
    if written != keep.keys():
        raise ValueError('output rows do not match candidate index')
    for filename, records in [('candidates.jsonl', unique), ('local_index.jsonl', added),
                              ('merge_duplicates.jsonl', links), ('local_exclusions.jsonl', excluded),
                              ('recovery_demotions.jsonl', demotions)]:
        with (output / filename).open('w', encoding='utf-8') as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    local_unique, local_duplicates = merge_unique([], added)
    retained = [r for r in unique if r['source'] == 'local_atif']
    report = dict(limits=prior_report['limits'], tokenizer_sha256=prior_report['tokenizer_sha256'], input_files=receipts,
                  public_repositories=prior_report['public_repositories'], baseline=prior_report['all'],
                  source_trajectories=len(source_rows), source_tasks=len({r['issue'] for r in source_rows}),
                  source_by_seed=dict(Counter(r['seed'] for r in source_rows)), source_stages=dict(counts),
                  recovery_demotions=len(demotions),
                  raw_tools=dict(Counter(r['tool_name'] for r in all_turns)),
                  local_rejected=dict(reasons), local_before_dedup=base.summary(added),
                  local_unique=base.summary(local_unique), local_internal_duplicates=len(local_duplicates),
                  local_retained=base.summary(retained), baseline_replaced=sum(r['sample_id'] not in keep for r in old),
                  net_added=len(unique)-len(old), merge_duplicates=len(links), all=base.summary(unique),
                  tables=count_tables(unique), baseline_tables=count_tables(old), local_tables=count_tables(added),
                  local_retained_tables=count_tables(retained),
                  recovery=base.summary([r for r in unique if r['recovery']]),
                  recovery_kinds=dict(Counter(r['evidence']['kind'] for r in unique if r['recovery'])),
                  splits={name: base.summary([r for r in unique if r['split']==split and (not clean or not r['public_repository_overlap'])])
                          for name, split, clean in [('combined_train','train',False),('combined_validation','validation',False),
                                                    ('clean_train','train',True),('clean_validation','validation',True)]})
    write_json(output / 'source_trajectory_audit.json', source_rows)
    write_json(output / 'report.json', report)
    print(json.dumps({k:report[k] for k in ('local_before_dedup','local_unique','local_retained','baseline_replaced','net_added','all','recovery_kinds')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--existing', default='lora/e05-action-extraction-2026-11-25')
    parser.add_argument('--source', default='lora/trajectories-60-2026-11-25')
    parser.add_argument('--output', default='lora/e05-action-extraction-2026-11-25-merged')
    run(**vars(parser.parse_args()))

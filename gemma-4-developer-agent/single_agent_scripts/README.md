# Single-agent Gemma 4 Developer Agent

Python extraction of `getting-started-gemma-4-developer-agent-single-age-prompt-improved-skills.ipynb`. Persistent agent configuration lives in the sibling `single_agent_submission/`; these scripts never rewrite prompts, skills or YAML at runtime.

## Files

- `prepare_environment.py` — configure offline vLLM/LiteLLM environment variables and install a supplied wheelhouse.
- `start_server.py` — validate the single-agent submission and start vLLM, loading only `main_lora`.
- `run_evaluation.py` — run Phase 1 inference and Phase 2 `test_patch` verification, preserving task traces, ledgers, summaries, and logs. Also owns the post-run audit and behaviour diagnostics.
- `package_submission.py` — create and validate `submission.zip`.
- `run_pipeline.py` — run server, evaluation, and packaging in one shared process.

## Submission configuration

`single_agent_submission/` holds one root agent with the six harness tools, the system prompt, three declarative skills, and `main_lora`. It is generated from the notebook by `tmp/gen_submission.py`, so the notebook remains the single source of truth.

| Setting | Value |
| :--- | :--- |
| tools | `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch` |
| skills | `skills/task-brief`, `skills/python-edit-verify`, `skills/patch-review` |
| `eval_config.yaml` | `timeout_seconds=60`, `max_tool_calls=100`, `max_turns=100`, `max_time_minutes=8` |
| `configs/sampling.yaml` | `max_output_tokens=8192`, `thinking_budget=4096`, `include_thoughts=true` |

The three skills are declarative guidance only. They load no tools and install no runtime interceptor, so every rule they state is a strong default rather than an enforced constraint — the submission is limited to prompt, skill and adapter changes.

## Audit and behaviour diagnostics

`run_evaluation.py` performs a post-run audit of each Phase 1 trace. It observes tool events only; it never intercepts or blocks an agent action.

Checks that flag genuine waste or ordering problems:

| Violation | Meaning |
| :--- | :--- |
| `missing_first_task_brief_skill` | the first tool call was not `load_skill(skill_name="task-brief")` |
| `missing_step0_tests_search` | production files changed but no Step 0 search of either accepted form was seen |
| `step0_search_after_first_edit` | the Step 0 search ran after the first edit instead of before |
| `missing_python_edit_verify_skill` | a file was changed without loading `python-edit-verify` first |
| `submit_without_patch_review_skill` | `submit_patch` without `patch-review` |
| `non_adjacent_repeated_tool_call` | an identical call re-appeared later in the trace, invisible to the adjacency check |
| `excessive_repeat_reads_of_same_file` | one file read 4 or more times |
| `repeated_failed_edit_payload` | a byte-identical `edit_file` payload was resent after failing |
| `action_before_required_compile` | a non-compile action between a `.py` edit and its `py_compile` |
| `compile_did_not_cover_all_dirty_python_files` | `py_compile` missed a changed file |

### Step 0: scope, validity and the fallback rule

The system prompt mandates a pre-edit search for visible coverage and sanctions exactly one fallback. The audit separates three questions that used to be conflated: **did a search run**, **what did it cover**, and **was the fallback earned**.

| Field | Meaning |
| :--- | :--- |
| `step0_executed` | any search that looked like a Step 0 search ran, valid or not |
| `step0_scope` | `tests` (matched files under `tests/`), `tests_not_found` (searched `tests/`, nothing matched), `repository_root` (only a whole-repo grep), `none` (nothing recognised) |
| `step0_match_count` | paths listed by the first recognised search; `None` when uncountable (`find`, truncated, non-grep) |
| `step0_repo_wide_ran` | a repository-root grep ran at some point, regardless of order |
| `step0_fallback_justified` | `True` only when a `tests/` search ran first **and** listed nothing; `False` when the fallback was taken without earning it; `None` when no fallback happened |
| `step0_valid` | `True` when scope is `tests`, or when the fallback was justified |
| `baseline_test_run_seen` | a `pytest` invocation ran while scope was `tests` |

`step0_search_kind` / `step0_search_command` / `step0_search_step` still record the **first** recognised search, so `step0_scope` and `step0_search_kind` can disagree: a trajectory that searched `tests/` successfully and later grepped the repo root has `step0_search_kind == 'tests_dir'` and `step0_repo_wide_ran == True`.

Scope classification:

| Form | Command shape | Effect |
| :--- | :--- | :--- |
| tests_dir | `grep -rl "<term>" tests/`, `ls tests/`, `find tests/ …` | preferred; `tests/` is where the exact contract is written down |
| repo_wide | `grep -rl "<term>" .` or a piped variant such as `grep -r "<term>" . \| grep -v .git \| head -n 20` | the fallback; valid only if a `tests/` search came first and matched nothing |
| *(none)* | one file, a subtree such as `fastapi/`, or a non-search command | not a Step 0 search |

The bare `.` must terminate a path token, so `grep -n "x" params.py` and `grep -r "x" fastapi/` do **not** qualify. `find` counts for the `tests_dir` form but never as the `repo_wide` fallback, because it does not search file contents.

Violations produced by this area:

| Violation | Fires when |
| :--- | :--- |
| `step0_not_executed` | production files changed and no Step 0 search was recognised |
| `missing_step0_tests_search` | same as above, or `tests/` was searched, matched nothing, and no fallback followed |
| `step0_tests_search_matched_nothing` | `tests/` matched nothing and the agent proceeded without the fallback |
| `step0_repo_wide_without_tests_search` | the fallback was taken without a prior `tests/` search that matched nothing |
| `baseline_test_never_run` | scope is `tests` but no `pytest` run was seen |
| `step0_search_after_first_edit` | the search ran after the first edit instead of before |

A `repository_root` scope is worth watching rather than treating as success: it means the agent could not name the symbol precisely enough to search `tests/` directly, which is the same condition that leaves the exact contract undiscovered.

Command classification decides the rest of the gate, so it distinguishes four python invocation shapes: `py_compile` (compile), `python -m pytest` (test), `python tmp/x.py` (temp_script — read-only, legal in any phase), and anything else (other). The compile stage accepts one optional second stage joined by `&&`, either a short inline check or a pytest run; semicolons, pipelines and fallback branches are rejected.

Per-task diagnostics recorded in the ledger and in `task_metrics.jsonl`:

- `step0_search_observed`, `step0_search_kind`, `step0_used_repo_wide_fallback`, `step0_search_command`, `step0_before_first_edit`
- `step0_executed`, `step0_scope`, `step0_match_count`, `step0_valid`, `step0_repo_wide_ran`, `step0_fallback_justified`, `baseline_test_run_seen`
- `compaction_event_count`, `compaction_events`, `peak_prompt_tokens`, `per_step_prompt_tokens`
- `non_adjacent_repeated_call_count`, `repeated_read_files`, `read_calls_by_file`
- `failed_tool_responses`, `recovery_seconds_after_failure`
- `first_source_edit_seconds`, `calls_before_first_source_edit`, `read_overlap_events`

A `repo_wide` Step 0 is worth watching rather than treating as success: it means the agent could not name the symbol precisely enough to search `tests/` directly, which is the same condition that leaves the exact contract undiscovered.

Context compaction is inferred from a prompt-token drop of at least 4096 immediately after a prompt of at least 8192. It is measured from per-event trace metrics because the compactor's own summary call is not attributed to any step. Each compaction costs roughly 17–30 s of wall clock, so this counter matters: it was 15% of total runtime on the measured runs.

## Usage

```powershell
python .\gemma-4-developer-agent\single_agent_scripts\prepare_environment.py --wheelhouse gemma-4-developer-agent\wheels
python .\gemma-4-developer-agent\single_agent_scripts\run_pipeline.py --model-dir models\gemma-4-31b-it-qat-w4a16-ct
```

Use `--data-dir`, `--submission-dir`, `--model-dir`, and `--run-dir` to override defaults. A syntax-only check is `python -m compileall gemma-4-developer-agent/single_agent_scripts`.

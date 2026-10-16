---
name: test-selection-verification
description: Select the narrowest honest visible-test or disposable verification for the public behavior.
---

# Skill: test-selection-verification

Use this skill after the latest production Python edits compile. Verify only behavior supported by the public problem statement, the checked-out repository, and visible snapshot tests. Never inspect or infer assertions from test_patch, reference patches, hidden answers, or future git history.

## Test priority

Use the first applicable priority level and record exactly what the result proves.

### Priority 1: visible snapshot tests

Prefer tests already present in the checked-out snapshot.

- Direct visible test: an existing test names the changed behavior, symbol, endpoint, option, or regression. Run the narrowest relevant test with pytest, for example:

      python -m pytest path/to/test_file.py -q

- Indirect visible test: if no direct test exists, choose the narrowest existing test that exercises the neighboring behavior. Run it with pytest, for example:

      python -m pytest path/to/indirect_test_file.py -q

  Record that it is indirect evidence; do not relabel it as proof of the exact contract.

### Priority 2: inline verification

If no suitable direct or indirect snapshot test exists, prefer one small inline run_command check using the public API and dummy inputs. Keep it focused and do not create a file merely to make the evidence look like a regression test.

### Priority 3: disposable pytest script

Only when the behavior cannot be checked cleanly inline, create the smallest workspace-relative pytest script, for example tmp/repro_behavior.py. Run it with:

      python -m pytest tmp/repro_behavior.py -q

Delete the script immediately after the pytest run, remove any generated cache that would enter the patch, and label the result REPRO. It is not an original-project regression test.

Prefer one focused command over a whole-suite run when the task has a clear target. If an existing test is unrelated, do not run it merely to increase the apparent amount of evidence.

## Path and test hygiene

Notebook-side helper scripts created outside the agent sandbox belong under /kaggle/working/. Agent file tools cannot assume access to that external path; an agent-created fallback must use a repository-relative disposable path and must be deleted after pytest. Never require an absolute temporary-directory write.

Do not modify existing snapshot tests, pytest.ini, conftest.py, site hooks, fixtures, or harness files to make a check pass. Do not leave a disposable script, cache, log, or generated artifact in the patch. Use dummy data and disposable directories for release or generated-file behavior.

Label each result as REGRESSION only for an existing snapshot test, REPRO for an agent-created disposable check, SYNTAX for py_compile, or ENVIRONMENT_BLOCKED when dependencies, platform, or time prevent verification. A collection/import failure is not a passing test. A syntax pass is not a behavior pass. After a failed check, make only a focused edit, compile it immediately using the python-edit-compile sequence, and rerun the narrowest applicable check.

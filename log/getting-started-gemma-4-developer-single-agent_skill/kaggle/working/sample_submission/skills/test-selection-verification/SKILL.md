---
name: test-selection-verification
description: Select the narrowest honest visible-test or disposable verification for the public behavior.
---

# Skill: test-selection-verification

Use this skill after the latest Python edits compile. Verify only behavior supported by the public problem statement, the checked-out repository, and visible snapshot tests. Never inspect or infer assertions from test_patch, reference patches, hidden answers, or future git history.

## Select the narrowest honest check

Classify the relationship between the requested behavior and the visible snapshot:

1. Direct test: an existing test names the changed behavior, symbol, endpoint, option, or regression. Run the narrowest relevant existing test first, for example:

       python -m pytest path/to/test_file.py -q

2. Indirect test: existing tests exercise neighboring behavior but do not cover the exact contract. Run the most relevant existing test first. Then create a minimal disposable reproduction in /tmp and run it with pytest, for example:

       python -m pytest /tmp/repro_behavior.py -q

3. No relevant test: create the smallest /tmp verification script that exercises the public requirement and run it with python -m pytest /tmp/repro_behavior.py -q. Do not treat python /tmp/repro_behavior.py as a pytest run.

Prefer one focused command over a whole-suite run when the task has a clear target. If an existing test is unrelated, do not run it merely to increase the apparent amount of evidence.

## Test hygiene and interpretation

Do not modify existing tests, pytest.ini, conftest.py, site hooks, or fixtures to make a check pass. Do not add a reproduction under the repository root or tests directory. Use dummy data and disposable directories for release or generated-file behavior. Remove only temporary files created by this task; /tmp files must never enter the submitted patch.

Label each result as REPRO, REGRESSION, SYNTAX, or ENVIRONMENT_BLOCKED. A collection/import failure is not a passing test. A syntax pass is not a behavior pass. If dependencies, platform, or time prevent verification, record the precise blocker and do not claim success. After a failed check, make only a focused edit, compile it immediately using the python-edit-compile skill, and rerun the narrowest relevant check.

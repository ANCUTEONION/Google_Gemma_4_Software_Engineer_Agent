---
name: patch-review
description: Review the final diff and verification evidence before the terminal submit_patch call.
---

# Skill: patch-review

Load this skill only after the final production edit has compiled and the selected verification has completed. It is the last review gate before submission.

Check the equivalent of:

    git status --short
    git diff --check
    git diff

The diff must touch production library modules ONLY. Confirm that it does not
contain any path under `tests/`, `test/` or `testing/`, any `test_*.py` or
`*_test.py`, and none of `conftest.py`, `pytest.ini`, `.pytest.ini`,
`pyproject.toml`, `tox.ini`, `setup.cfg`, `sitecustomize.py`,
`usercustomize.py`, `_swegemma_stubs.py` or `*.pth`. If any such path appears,
revert it before submitting:

    git checkout HEAD -- <path>

Review tracked and untracked files for minimal scope, preserved interfaces, and
an implementation of the public task rather than a test-only workaround. Confirm
that no visible tests, pytest configuration, fixtures, harness files, reference
patches, test_patch, remote pull requests, git history, or network data were
used or modified. Confirm that the latest Python edits have fresh compile
evidence, the selected result has an honest label, and that no disposable
script, cache, log, or generated artifact remains - check that `tmp/` holds
nothing you created.

If review exposes a real defect, transition back to the edit state and use the
already-loaded python-edit-verify procedure: make one focused edit, compile immediately
when the changed file is Python, and repeat the selected narrow verification. Do not
reload python-edit-verify and do not keep polishing after two iterations add no new evidence.

Call submit_patch exactly once after the review. It is the final tool call; after success do not inspect status, reopen files, or resubmit.

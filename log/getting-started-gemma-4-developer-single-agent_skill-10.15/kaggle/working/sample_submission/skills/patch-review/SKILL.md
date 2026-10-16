---
name: patch-review
description: Review the final diff and verification evidence before submitting the patch.
---

# Skill: patch-review

Use this skill after the last production edit has compiled and the narrowest honest verification has completed. The purpose is to prevent a plausible but irrelevant or unsubmitted patch.

## Exact editing recovery

Build edit_file old_string from the most recently read source, keep it short and unique, and preserve surrounding indentation. If edit_file returns FileEditError because old_string is not found, reread only the target range and retry once with an updated anchor. If the second attempt fails, do not repeat the same payload: change the anchor or reassess the hypothesis. Do not use allow_multiple unless the task explicitly requires every occurrence and the replacement is proven safe.

## Pre-submit review

Run the equivalent of all three checks before submit_patch:

    git status --short
    git diff --check
    git diff

Review the resulting diff, including untracked production files, for:

- minimal scope and preservation of existing interfaces;
- no edits to existing snapshot tests, pytest.ini, conftest.py, or harness files;
- no disposable scripts, repository scratch files, __pycache__, logs, or generated artifacts;
- no unrelated formatting or speculative API additions;
- the final Python files have compile evidence after their latest edit;
- a targeted regression/reproduction result or an explicit environment blocker is recorded;
- the patch implements the public task rather than only making a test command green.

If the diff exposes an error, return to focused edit, then immediately compile and verify again. Do not submit a knowingly unverified or unrelated patch. Do not read reference patch or test_patch during review.

submit_patch() is the final tool call. Call it exactly once after this review. When it reports success, provide one short final response and stop: do not call get_status, inspect files_changed, resubmit, or reopen the task.

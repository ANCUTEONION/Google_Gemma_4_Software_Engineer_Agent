---
name: python-edit-verify
description: Select verification before editing, choose edit_file or write_file safely, batch reads and edits, and run the edit-compile-verification loop.
---

# Skill: python-edit-verify

Load this skill immediately before the first file mutation of the task. It combines edit_file syntax, write_file syntax, anchor recovery, verification-level selection, batching rules, and the compile loop. Load it exactly once per task: never reload it, and never load it between a successful edit and its required compile command.

## 0. Protected paths: observe, never edit

The scoring harness resets these paths to the baseline commit before applying
the task's own tests, so edits there are discarded:

- everything under `tests/`, `test/` or `testing/`;
- `test_*.py` and `*_test.py` anywhere in the tree;
- `conftest.py`, `pytest.ini`, `.pytest.ini`, `pyproject.toml`, `tox.ini`,
  `setup.cfg`, `sitecustomize.py`, `usercustomize.py`, `_swegemma_stubs.py`,
  and any `*.pth`.

**Never call edit_file or write_file on any of those paths**, not even to add
one assertion. Do not create a new file under `tests/`. Use them as evidence
only: read them, run them, and reproduce their exact expectations in your
production change.

Edit only production library modules. If you break a protected file, revert it
with `git checkout HEAD -- <path>` instead of repairing it.

## 1. Select the verification level before any mutation

The system bootstrap has already completed the mandatory Step 0 grep and the
third tool call has loaded this skill. Do not repeat Step 0 merely because its
stdout is truncated or broad. Cache its scope, visible paths, and uncertainty.
A scratch_write under tmp/ is not a production EDIT phase transition, but it is
still a Python mutation and must be compiled immediately after it is written.

The only Step 0 search form is:

    grep -rl "<symbol, option, endpoint, error string, or behavior term>" tests/

Do not use a directory listing as behavioral coverage. A repository-wide grep is
supplementary only. If captured stdout reaches the harness output cap, treat the
visible path count as an estimate, not an exact count, and use a narrower follow-up
search with head -n 10 when a relevant test path is still unclear.

Apply the first suitable verification priority after the Step 0 result:

Priority 1 — existing visible tests. Prefer a direct test for the changed behavior;
otherwise use the narrowest indirect test. Read only its assertion region. Run the
baseline before the first production edit and repeat the same target after the final
edit. Label both results REGRESSION and say when the evidence is indirect.

Priority 2 — inline verification. If no suitable visible test exists, run one short
python -c check against the public API and dummy inputs. Label it INLINE.

Priority 3 — disposable pytest. Only when inline checking is not cleanly possible,
write the smallest repository-relative tmp/<repro_script>.py. Run it with python -m
pytest tmp/<repro_script>.py -q and label the result REPRO. Delete the script and its
generated cache immediately afterward. A REPRO is never a project regression test.

The verification level is fixed before the first production edit. A collection or
import error is not a passing test. If the Step 0 result is broad or its relevance
is uncertain, narrow the query before editing; do not substitute a self-authored
script for visible coverage.
## 2. Choose the file tool

Ask one question: does the target already exist and contain content?

- No, or it is empty: use write_file; edit_file cannot create or repair an empty file.
- Yes, and only part of it changes: use edit_file.
- Yes, but nearly every line must be replaced: use write_file only after reading the entire file in this session and being able to reproduce it exactly. Never use whole-file write_file to escape an anchor failure on a production file.

Use repository-relative forward-slash paths only. Do not pass line ranges in filepath. Do not use an absolute temporary path. A repository-relative tmp/<repro_script>.py is inside the current evaluator workspace, which is mounted under /kaggle/working in the notebook runtime.

## 3. edit_file contract and anchor construction

The parameter object is:

    {
      "filepath": "<target_file.py>",
      "old_string": "<literal text copied from the latest read_file result>",
      "new_string": "<replacement text>",
      "allow_multiple": false
    }

Build old_string from the most recent successful read_file output, not from memory. Keep an ordinary anchor short (normally one to three lines), literal, and unique. Include a function, class, field, or other distinctive symbol as context; a generic assignment or blank line is not enough. When deliberately batching several nearby edits in one file, use the shortest contiguous anchor that spans all intended functions or fields instead of making one call per function. Use real line breaks in the value. Do not manually add null-byte, newline, tab, backslash, or quote escape sequences to make the anchor look like a Python or JSON literal. Prefer neighboring plain-code lines that do not contain those characters.

allow_multiple is false by default and should stay false for a localized repair. Set it true only when replacing every occurrence is explicitly intended and safe. For a non-unique anchor, add context upward or downward until it is unique; shrinking the anchor or changing only new_string cannot fix non-uniqueness.

Before calling edit_file, confirm old_string and new_string differ. Identical values produce the error No changes to apply. old_string and new_string are identical. and are a wasted call.

If the harness reports mandatory input parameters are not present: new_string (or old_string or filepath), the argument object is malformed; re-emit exactly the four top-level parameters instead of changing the code hypothesis. If it reports old_string not found, reread the exact target range and copy a new literal anchor. If it reports that the target occurs more than once, add distinctive function, class, or field context; shrinking the anchor cannot fix non-uniqueness. A missing or empty file means that write_file, not edit_file, is required.

If edit_file fails the first time, do not resend the same payload. Reread only the narrow target range and construct a different anchor immediately. Saying that the anchor changed, or changing only new_string, is not changing the anchor. A second failure requires a different insertion point or a reassessment of the hypothesis; do not retry an unchanged anchor three times. The harness may have an undocumented strategy: unescaped fallback, but it is inconsistent and is not a strategy: use real newlines and correct literal anchors instead.

Do not use write_file to escape an anchor problem. Whole-file replacement is permitted only for a genuinely new file or a completely read-and-intentionally rewritten file.

## 4. write_file contract

The parameter object is:

    {
      "filepath": "<new_file.py>",
      "content": "<complete file body>"
    }

write_file replaces the whole file. For a disposable verification file, keep it minimal, compile it immediately, run pytest, then delete it. Do not leave it, a cache, or a log in the submitted workspace.

## 5. Batch reads, searches, and edits

Read one complete contiguous target region that covers all nearby functions or fields needed for the repair. If several changes are in the same file and the region is reasonably bounded, construct one old_string spanning the relevant functions and make one edit_file call. Do not spend one call per adjacent function.

Combine independent search terms in one bounded command, such as grep -RIn -E '<term_a>|<term_b>' <high_value_dir> | head -n 50. Do not force unrelated files into one read_file request: use one bounded search to find them, then read only the necessary range in each file. Never repeat a read or search solely to restate evidence already cached.

## 6. Mandatory edit -> compile -> verify loop

After every successful edit_file or write_file that changes a Python file, the very
next tool call must be run_command for the exact changed path:

    python -m py_compile <target_file.py>

For a selected visible REGRESSION target only, the immediate command may bundle the
regression test after a successful compile:

    python -m py_compile <target_file.py> && python -m pytest <visible_test.py> -q

The bundle is not allowed for INLINE or REPRO. It must contain the exact changed
Python path, exactly one Step 0-visible pytest target, no semicolon, pipe, fallback,
or unrelated command. The audit counts it as both SYNTAX and REGRESSION evidence.

If compilation fails, do not reload this skill and do not call another tool first.
Use the traceback and the already-read context to make one focused corrective edit
with a new literal anchor; make py_compile the immediate next call. Repeat only while
each iteration adds evidence.

If a disposable REPRO script is written, compile it immediately, run pytest, and
delete the script and generated cache. Every later edit invalidates earlier compile
evidence. Before patch review, the latest version of every changed Python file must
have a fresh passing compile.

## 7. Verification and cleanup labels

Record exactly what the selected check proves. Use REGRESSION for an existing visible
test, INLINE for a focused inline command, REPRO for an agent-created pytest script,
SYNTAX for py_compile, and ENVIRONMENT_BLOCKED when the environment prevents honest
verification. Never relabel REPRO as a project regression. Delete all scratch files
and generated caches you created before patch review; no created file may remain in
tmp/.

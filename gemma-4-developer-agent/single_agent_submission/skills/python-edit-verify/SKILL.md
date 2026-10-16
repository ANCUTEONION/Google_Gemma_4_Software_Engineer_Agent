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

Decide and record one level before creating or changing any file. This decision must not be made after a production edit and must not be reversed merely because a later check is inconvenient.

Step 0 is mandatory and runs BEFORE this skill is loaded: search once for
visible coverage of the changed symbol, endpoint, option, or behavior. The
system prompt gives the exact commands and the fallback rule; the accepted
forms are:

    grep -rl "<the symbol, option, or endpoint you are changing>" tests/
    ls tests/

If Step 0 already ran, reuse its recorded result and do not repeat the search.
If it has not run yet, run it now, before any other action. When your first
search listed nothing, one repository-wide
`grep -rl "<distinctive term>" .` is the sanctioned fallback - record which
form you used. Combine terms when useful, for example:

    grep -RIn -E '<term_a>|<term_b>' tests/ | head -n 50

The stdout limit is bounded; use head -n 10 or head -n 50 for broad symbols.
Cache the result and do not issue the same search again without a changed
repository or a narrower correction.

A REPRO script that you write is verification of your own hypothesis. It is
never a discovery tool and never a substitute for the Step 0 baseline.

Apply the first suitable priority:

Priority 1 — existing visible tests: first look for a direct test that names the changed behavior, symbol, endpoint, or option. If no direct test exists, use the narrowest existing indirect test that exercises the nearest related behavior. For either case, run the baseline with python -m pytest <target_test.py> -q before the first production edit and run it again after the final edit. Label the result REGRESSION; annotate an indirect match as indirect evidence and do not claim it proves the exact contract.

Priority 2 — inline verification: if no suitable direct or indirect visible test exists, use one short python -c check with the public API and dummy inputs. Do not create a file merely to make the evidence look like a regression test. Label this result INLINE.

Priority 3 — disposable pytest script: only when the behavior cannot be checked cleanly inline, plan the smallest pytest script at a repository-relative path such as tmp/<repro_script>.py. In the evaluator, that workspace-relative path is physically under the Kaggle working directory; keep the file-tool path relative and never require an absolute external temporary path. Run python -m pytest tmp/<repro_script>.py -q, label the result REPRO, then delete the script and generated cache immediately afterward. It is never an original-project regression test.

The verification level is chosen before the first mutation. If a visible baseline exists, do not create a REPRO script first and use its result to justify skipping the baseline. A collection or import error is not a passing test.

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

After every successful edit_file or write_file that changes a Python file, the very next tool call must be a run_command equivalent to:

    python -m py_compile <target_file.py>

No read, search, skill load, test, status, or submit call may intervene. A safe optional combined form is allowed when an INLINE check has already been selected:

    python -m py_compile <target_file.py> && python -c "<small inline check>"

The combined form must contain no semicolon, pipeline, or fallback branch, and it must still compile the exact changed file. Do not append pytest to the compile command. A successful compile proves syntax only unless the optional inline check also succeeds.

If compilation fails, treat the traceback as new evidence. Do not reload this skill: read only the failing range, make one focused correction with a new literal anchor, and make the compile command the immediate next tool call after that edit. Repeat only while each iteration adds new evidence; otherwise record a blocker or change approach.

If a disposable REPRO script is written, it is also a Python mutation: compile it immediately, then run pytest, then delete it and its generated cache. Every later edit invalidates earlier compile evidence. Before patch review, the latest version of every changed Python file must have a fresh passing compile.

## 7. Verification and cleanup labels

Record exactly what the selected check proves. Use REGRESSION for any existing visible test; annotate an indirect match as indirect evidence. Use INLINE for a focused inline command, REPRO for an agent-created pytest script, SYNTAX for py_compile, and ENVIRONMENT_BLOCKED when dependencies, platform, or time prevent honest verification. Never relabel REPRO as a project regression.

Never edit a protected path (section 0). Delete disposable scripts and generated caches immediately after the pytest command, and leave `tmp/` empty of anything you created. No scratch file may remain at review time.

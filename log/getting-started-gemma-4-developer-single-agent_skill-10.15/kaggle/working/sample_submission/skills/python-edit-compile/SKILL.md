---
name: python-edit-compile
description: Compile each changed Python file immediately after editing it.
---

# Skill: python-edit-compile

Load this skill once before the first production edit to a Python file. The system rule controls the immediate tool order: after a successful Python edit, do not reload this skill or call any other tool before compilation.

## Mandatory immediate sequence

If edit_file or write_file successfully changes a .py file, the very next tool call must be a bounded run_command equivalent to:

    python -m py_compile path/to/the/exact_file.py

Use the exact workspace-relative path that was changed. Do not insert another read, search, test, status check, or submit action between the edit and py_compile. Do not use python path/to/file.py as a substitute for a syntax check because that executes the file.

A disposable Python verification script is also a .py edit: compile it immediately after creation, then run pytest only after the compile command returns.

## Failure recovery

If compilation fails, treat the traceback as the new local evidence. Read only the relevant target range if needed, make a focused correction, and make py_compile the immediate next tool call again. Do not broaden the search until the changed file compiles. If the compiler succeeds, remember that syntax validity does not prove behavioral correctness.

Any later edit to the same file invalidates the earlier compile evidence. Repeat the compile step after the final edit, including edits to tests or disposable verification scripts. Clean any repository __pycache__ or other generated artifact before patch review if it is not ignored and would enter the patch.

Use only repository-relative paths for agent file tools. Do not ask write_file to create an absolute temporary path. The test-selection-verification skill defines when a disposable script is justified and how it is removed.

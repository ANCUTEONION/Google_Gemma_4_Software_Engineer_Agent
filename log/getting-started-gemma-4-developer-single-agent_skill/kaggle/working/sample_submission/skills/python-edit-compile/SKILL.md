---
name: python-edit-compile
description: Compile each changed Python file immediately after editing it.
---

# Skill: python-edit-compile

Use this skill after every successful change to a Python file. Syntax evidence is required before further exploration or testing.

## Mandatory immediate sequence

If edit_file or write_file successfully changes a .py file, the very next tool call must be a bounded command equivalent to:

    python -m py_compile path/to/the/exact_file.py

Use the exact path that was changed. Do not insert another read, search, test, status check, or submit action between the edit and py_compile. For a scratch Python file created with run_command under /tmp, compile that exact /tmp path in the same way. Do not use python path/to/file.py as a substitute for a syntax check because that executes the file.

## Failure recovery

If compilation fails, treat the traceback as the new local evidence. Read only the relevant target range if needed, make a focused correction, and make py_compile the immediate next tool call again. Do not broaden the search until the changed file compiles. If the compiler succeeds, remember that syntax validity does not prove behavioral correctness.

Any later edit to the same file invalidates the earlier compile evidence. Repeat the compile step after the final edit, including edits to tests or temporary verification scripts that are Python files. Clean any repository __pycache__ or other generated artifact before patch review if it is not ignored and would enter the patch.

This skill does not require the agent to create tests in the repository. Scratch checks belong in /tmp and must not be submitted.

---
name: task-brief
description: Extract a compact evidence ledger and stop bounded exploration at an executable repair hypothesis.
---

# Skill: task-brief

Load this skill as the first tool call. Do not treat loading it as a label: immediately build the short evidence ledger below and keep it updated as new repository evidence arrives.

## Required evidence ledger

Write a compact, concrete value for every field. Use UNKNOWN or NOT_FOUND when the repository does not establish a fact; never omit the field and never replace it with a generic plan.

    EXPLICIT_REQUIREMENT:
    REPOSITORY_EVIDENCE:
    TARGET_FILE:
    TARGET_SYMBOL:
    CURRENT_BEHAVIOR:
    REPAIR_HYPOTHESIS:
    HYPOTHESIS_2:
    DISCRIMINATING_QUERY:
    VERIFICATION_LEVEL:
    NEXT_ACTION:

EXPLICIT_REQUIREMENT is only what the public task actually requests. REPOSITORY_EVIDENCE names exact files, symbols, call sites, visible tests, documentation, and observed command results. TARGET_FILE and TARGET_SYMBOL identify the smallest concrete edit location. CURRENT_BEHAVIOR states what the checked-out source currently does. REPAIR_HYPOTHESIS states the smallest supported change; HYPOTHESIS_2 states one plausible alternative or why no credible alternative remains. DISCRIMINATING_QUERY is one query whose result would distinguish the alternatives. VERIFICATION_LEVEL must be selected before the first file mutation by following python-edit-verify.

## Bounded evidence-first exploration

1. Extract exact paths, identifiers, error text, and behavior terms from the task.
2. Do not issue a listing or exploratory search before the system's mandatory second-call tests/ grep. After call 3, use one bounded combined search to locate candidate files, then read the narrowest contiguous region that contains the relevant code. If several nearby functions are needed, read them in one range rather than rereading overlapping fragments.
3. Cache every returned range and search result. Do not repeat an identical range, query, or command unless the repository changed, the output was truncated, or the next request is narrower and corrects a failure.
4. A keyword is not evidence of a contract. Require two independent repository signals for an inferred API or module, such as a call site plus a visible test or documentation reference.
5. Never inspect reference patches, test_patch, hidden answers, remote pull requests, git history, or the network.

## Stop gate before editing

Do not use a fixed tool-call number or a clock threshold as the edit trigger. Before the first mutation, the following completion conditions must all hold:

- the task-brief ledger is populated;
- the target file and relevant symbol or contiguous code block are identified;
- current behavior and the requested behavior are stated;
- python-edit-verify has selected the verification level and, when applicable, completed the visible-test baseline search;
- an exact, unique edit anchor has been read from the current file, or the required new file is known not to exist.

Once these conditions hold, edit before broadening exploration. If the task description is empty, only a template, or lacks two independent repository signals, record BLOCKER in the ledger and do not invent a module, API, or behavior from the task title. Submit only the smallest evidence-supported patch or no code change.

## Resource exit (mandatory)

The conditions above are necessary for a good edit, but they must never become a deadlock. Do not keep exploring because the anchor is not perfect.

If two consecutive read or search actions produce no new evidence, change the query,
edit the strongest supported hypothesis, run one focused check, or record BLOCKER.
If get_status shows that the remaining budget is becoming low, stop broad exploration
and make the smallest supported edit or record BLOCKER. Do not wait for a fixed
clock threshold or tool-call count once the completion conditions are satisfied.

An imperfect edit that is compiled and verified beats an unstarted perfect one. A session that ends in EXPLORE with zero production edits has produced nothing, no matter how much was understood. If during this exit you conclude the task is genuinely unsolvable from the available evidence, record BLOCKER and submit the smallest honest patch rather than continuing to read.

After two consecutive actions produce no new evidence, change the query, edit the strongest supported hypothesis, run one focused check, or record a blocker. End the skill with a concrete NEXT_ACTION: one narrow read, one edit, the required compile command, or one selected verification command.

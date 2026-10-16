---
name: task-brief
description: Build an evidence ledger and move from bounded exploration to an executable repair hypothesis.
---

# Skill: task-brief

Use this skill at the beginning of a task and whenever new evidence changes the working hypothesis. The goal is to form an executable repair hypothesis early without confusing task keywords with the repository contract.

## 1. Build a compact evidence ledger

Extract and keep these fields in the current reasoning:

    EXPLICIT_REQUIREMENT:
    REPOSITORY_EVIDENCE:
    UNCONFIRMED_ASSUMPTION:
    CONTRADICTING_EVIDENCE:
    HYPOTHESIS_1:
    HYPOTHESIS_2:
    DISCRIMINATING_QUERY:
    NEXT_ACTION:

EXPLICIT_REQUIREMENT is only what the public problem statement actually asks for. REPOSITORY_EVIDENCE contains exact paths, symbols, call sites, visible tests, docs, and observed command results. Do not promote a filename, keyword, or familiar framework convention into a fact. Keep no more than two live hypotheses; if there is only one plausible hypothesis, still name one possible way it could be wrong.

## 2. Search in a bounded, evidence-first order

1. Start with exact paths, identifiers, error text, and behavior terms from the problem statement.
2. Use one bounded listing or search to locate candidate files, then read the narrowest relevant ranges.
3. Cache the returned file ranges and search results mentally. A truncated read is evidence only for the returned range; request the next non-overlapping range instead of rereading the same range.
4. Before adding a public API, new module, or new production path, require an explicit contract or two independent repository signals such as a call site plus a visible test or documentation reference. A source edit and a test written by the agent are not independent signals.
5. Do not read reference patches, test_patch, hidden answers, git history, or external links.

## 3. Prevent confirmation traps

For every hypothesis, state both supporting and contradicting evidence. A keyword search is not confirmation. If two interpretations remain possible, issue one DISCRIMINATING_QUERY whose result would make the alternatives diverge, perform it, and update the ledger. If the query cannot distinguish them, do not keep searching the same surface; choose the smallest change consistent with observed code or record the blocker.

## 4. Adaptive exploration-to-edit gate

Do not use a fixed rule such as edit before tool call 12. Stop exploring and form a repair hypothesis when all of the following are true:

- the target file and relevant symbol or code block are identified;
- the current behavior is observed in source or a visible test;
- the requested behavior is mapped to a concrete code change;
- an exact, unique edit anchor is available; and
- for an ambiguous task, at least one plausible alternative has been checked or explicitly rejected.

Once this gate is satisfied, edit before doing more broad exploration. Use get_status only to measure budget, not as a polling loop. If roughly 60 percent or less of the time budget remains and no production edit has happened, stop broad search and make the smallest reversible edit supported by the strongest evidence, then verify it. If the target is still unknown, make one focused query that can locate it; do not fan out into repeated whole-repository reads.

## 5. Detect unproductive repetition

Do not repeat the same read range, search query, or command unless the repository changed or the prior result was truncated/failed and the next request is narrower or corrected. After two consecutive actions that produce no new evidence, change the query, edit the current best hypothesis, or run a focused check. A timeout or repeated function failure is a signal to reduce scope or change method, not to retry an identical action indefinitely.

End the skill with a concrete NEXT_ACTION: a narrow read, one edit, compile, or one targeted verification command. Do not end exploration with only a summary.

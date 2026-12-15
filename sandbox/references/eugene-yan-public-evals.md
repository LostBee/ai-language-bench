# Summary: Eugene Yan, "Lessons from 12 Evals: Where They Break and What to Measure Instead"

Source: https://eugeneyan.com/writing/public-evals (published 2026-11-22, read 2026-12-14). This is a paraphrased summary for reviewers, not a copy.

Caveat: the fetch returned the first ~40k characters of the page verbatim and the rest only as a summary. The principles below come from the verbatim part. Comments about specific benchmarks late in the post are less certain. Check the original before relying on them.

## What the post is

A teardown of 12 public evals, mostly agentic and work-task benchmarks. Its headline finding: in 8 of the 12, there is evidence that graders failed work that should have passed.

## Patterns

- Each task has four parts: **instruction**, **environment**, **grader** (deterministic code, an LLM rubric, or both), and an optional **reference** (a human solution that proves the task is solvable and gives a baseline).
- Benchmarks are increasingly maintained like software: versioned releases, and fixes through issues and pull requests.

## Principles

- Prefer **deterministic checks** to LLM judges. When a judge is unavoidable, keep it to narrow yes/no items.
- **Grade the outcome**, not the steps.
- All-pass scoring is common but brittle. **Partial credit** is the alternative, and the post recommends publishing both.
- **Mine tasks for difficulty** to slow saturation: harden easy tasks, and retire saturated ones.

## Where graders fail

- **False negatives**, the most common: checks stricter than the prompt, unstated requirements, wrong or non-unique answer keys, and formatting mismatches such as "150,000" vs "150000.0".
- **False positives**: checks that an expected item is *present* rather than that the answer is *correct*. Substring checks can pass swapped values. These are rarely caught, because few teams audit passing runs.
- The most common model failure was missing stated requirements, i.e. weak instruction-following.

## What the author says to change

1. Measure **reliability** (pass^k: a task counts as solved only if all k trials pass) alongside the average pass rate.
2. **Cost per task misleads:** failing cheaply looks efficient, and human review time dominates.
3. **Verifiable tasks test implementation more than judgment.** Make sure the prompt states what the verifier tests (the "prompt–verifier bijection").
4. Evals are **single-shot**, but real work is **multi-turn**.
5. **Invest in graders**, not just harder tasks:
   - Audit tasks that several frontier models fail the same way.
   - Add negative tests: a do-nothing agent and an adversarial agent.
   - Audit passing transcripts for reward hacking.
6. **A score belongs to a model–harness pair**, not to the model alone.

## Reporting suggestions found in the post

- Report the full-pass rate alongside the mean score.
- Report reliability (pass^k).
- Publish error analyses.
- Keep a fixed-subset companion score, so progress can be compared across versions.

## Where the proposal addresses each point

See `benchmark-proposal.md` §6: 19 points mapped; 15 aligned, 4 partly aligned, none a gap.

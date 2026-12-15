# Summary: Epoch AI Benchmark Reviews rubric (v1)

Paraphrased summary for reviewers; it is not a copy. Read on 2026-12-14 from these pages:

- https://epoch.ai/data/benchmark-reviews-documentation (overview)
- https://epoch.ai/data/benchmark-reviews-documentation/methodology (rubric)
- https://epoch.ai/data/benchmark-reviews-documentation/faq
- https://epoch.ai/data/benchmark-reviews-documentation/included-benchmarks

Check the original pages before relying on any detail.

## Verdicts

- **Verified:** reviewability is Full or Partial, and no score-affecting defect reaches the threshold. Smaller issues are logged as caveats.
- **Flawed:** reviewability is Full or Partial, but at least one defect reaches the threshold.
- **Not enough information:** the information needed for a verdict wasn't available. Epoch asks developers for private access and allows about a week to respond.
- **By Epoch:** benchmarks Epoch built itself. It doesn't review these because of the conflict of interest.

## Section 1: Reviewability (a gate)

| Level | Meaning | Next step |
|---|---|---|
| Full | All tasks and scoring logic can be inspected, and the harness and API settings are fully disclosed: reasoning effort, token and time limits, tools, system prompts | Go to Section 2 |
| Partial | A representative sample of tasks and the scoring can be inspected, and the settings are fully disclosed | Go to Section 2 |
| Inadequate | Little or nothing can be inspected, or the settings aren't disclosed | Verdict: Not enough information |

"Inspectable" can mean private access for reviewers under an NDA.

## Section 2: Scoring (failing any item means Flawed)

| Item | Example defects |
|---|---|
| Task validity and correctness | Underspecified tasks, hidden requirements, missing files or tools; the task doesn't measure what it claims to (construct validity) |
| Scorer errors: false negatives | Scorer too strict; stale or wrong ground truth; **dependence on live external state that can drift**; sandbox failures that aren't the model's fault |
| Scorer errors: false positives | Scorer too lax; an environment that can be reward-hacked; shortcuts such as exploiting the scoring logic or fetching answers |
| Benchmark consistency | Scorer, instructions or ground truth changed without a version bump, so the leaderboard mixes results that can't be compared |
| Elicitation | Too few tokens, turns, time or resources; poor context management; no agentic environment where one would be natural |
| Bias in evaluation setup | Uneven compute or token budgets; a scaffold tuned for only some models |

**Threshold:** a benchmark is Flawed when defects could affect **at least 20% of the total score**. For equally weighted, all-or-nothing tasks, that means at least 20% of tasks are defective.

**Sampling:** for benchmarks with more than 50 tasks, reviewers check 50 random tasks, stratified by category where categories exist. When the error rate in that sample is between 15% and 25%, they expand it to 100. Benchmarks with 50 or fewer tasks are checked in full. The review stops once a Flawed verdict is reached.

## Section 3: Evaluation quality (reported, but it doesn't decide the verdict)

- Elicitation and resource adequacy: sufficient / constraining / unreasonably constraining / unknown
- Scaffold fairness: one shared scaffold, a mix, or model-specific scaffolds
- Contamination: the percentage of tasks public and the percentage of solutions public
- Human completability: all tasks / a representative set / poorly implemented / not established
- Score range: the estimated floor and ceiling
- Statistical adequacy: runs per model, **at least 5 recommended** for error bars
- Construct validity: measures what it claims / partly / doesn't

## Other notes

- Reviews cover a specific version, or snapshot. A fixed new version can be reviewed again but isn't guaranteed a Verified verdict.
- Epoch decides which benchmarks to review, giving priority to *impact* (including safety relevance), *reach* and *diversity* of the capabilities covered.
- The page doesn't address LLM-as-judge grading or confidence intervals directly.
- At the time of reading, the Verified list included synthetic, automatically scored benchmarks such as GraphWalks.

## Where the proposal addresses each item

See `benchmark-proposal.md` §5.

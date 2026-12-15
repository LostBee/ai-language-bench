# Review guide

Thanks for reviewing. Please read [README.md](README.md) first, then [benchmark-proposal.md](benchmark-proposal.md). Everything below points to sections of the proposal (§).

The **most valuable feedback** finds a flaw that would make the benchmark **measure the wrong thing, or be gameable or unfair**. Polish matters less.

## A. Core questions (please answer these)

1. **Construct (§5.3, §2-A).** Does "design a compact code that other, smaller LLMs can learn from the spec and decode" measure something worth measuring? Is it distinct from existing benchmarks (§7)?
2. **Metric (§3.5).** RCR = English bytes ÷ (message bytes + (1 − chance-corrected fidelity) × English bytes).
   - Is "resend what was lost, in plain English" a fair penalty?
   - Can you find a strategy that scores well *without* producing a good language?
3. **Exploits (§4).** Try to break it. How would you inflate a score: through the spec, the messages, the decoders, the reader, or the item generator? Which of these attacks does the table *not* cover?
4. **Grading (§3.2, §3.4).** Is a pinned LLM reader answering multiple-choice questions from the reconstruction acceptable? Or should we go fully deterministic, with decoders filling a fact frame (open decision O4 in DECISIONS.md)?
5. **Items (§3.2).** Will synthetic fact-bundle sentences be natural and varied enough? Is the ceiling/floor validation enough to keep broken items out?
6. **Budget (§3.3, §3.8).** Is "at most 3 calls per run, 5 runs per model" realistic? Does the single-shot design under-elicit models, in Epoch's sense of elicitation?

## B. Criteria check

7. **Epoch (§5, `references/epoch-benchmark-review-rubric.md`).** For each Section 2 item, would an Epoch reviewer accept our control? Where would *you* mark it Flawed?
8. **Eugene Yan (§6, `references/eugene-yan-public-evals.md`).** Do you agree with the 15 "Aligned" ratings? Which should be downgraded?

## C. Design choices (DECISIONS.md "Open")

9. Give your view on O1–O7, especially O1 (whether to add Track G) and O2 (whether to name the decoder models to the designer).
10. Of designs B–M (§2), which would you build, which would you drop, and is anything missing?

## D. Facts to verify

11. Spot-check the source summaries in `references/` against the original pages. They were produced with AI assistance.
12. Sanity-check the worked example in §3.5 (110 bytes → 53 bytes, 9/10 facts recovered, floor 0.05 → item RCR 1.70).

## How to give feedback

Pick whichever is easiest:

- comments inline in the files;
- a separate `review-<your-name>.md` in this folder;
- a list keyed to the question numbers above.

Please tag each point with a severity:

- **blocker:** the benchmark would be invalid or gameable;
- **major:** it should change before the pilot;
- **minor:** a nice-to-have.

# Codebook Relay (`ai-language-bench`): Final Design Spec (Phase 0)

Think of this benchmark like a **secret-code relay race** for AI models: **can an AI invent a super-short written language in one shot—and explain its rules so clearly that three different, smaller open-weight AIs can learn it from the rulebook alone and recover the exact facts of brand-new sentences?**

Status: **Phase 0 & Phase 1 complete — Option A (Track A) and 3-decoder panel locked (2026-12-14).** Ready to begin Phase 2 (production engine build).

## Files in this folder

| File | What it is |
|---|---|
| [README.md](README.md) | Plain-English overview, locked Option A design, and project roadmap |
| [benchmark-proposal.md](benchmark-proposal.md) | **Full locked specification (v1.0-final):** protocol, item schema, hardened RCR math, exploit controls, Epoch AI & Eugene Yan alignment, and deferred v1.x extensions |
| [DECISIONS.md](DECISIONS.md) | Complete decision log (D1–D14 locked; O7 pending Phase 1 pilot) |
| [REVIEW-GUIDE.md](REVIEW-GUIDE.md) | Original review checklist (archived reference from v0.2 review) |
| [references/epoch-benchmark-review-rubric.md](references/epoch-benchmark-review-rubric.md) | Summary of Epoch AI's Benchmark Reviews rubric ("Verified" bar) |
| [references/eugene-yan-public-evals.md](references/eugene-yan-public-evals.md) | Summary of Eugene Yan's "Lessons from 12 Evals" post |
| `pilot/PILOT-REPORT.md` | **Phase 1 smoke pilot report:** ceiling checks, locked 3-decoder panel (`O7`), baselines, tiered model results, `Spec Lift`, and batching test |

## How Option A works (plain-English summary)

1. **Secret test sentences from exact facts.** A seeded script builds sentences from structured bundles of 6–10 facts (*who, did what, negated or not, how many, what object, to whom, where, when, why/if*), using rare private names/places and balanced priors (e.g. 50/50 affirmative/negative). Ground truth comes directly from the generator.
   - **Size:** 15 items for the Phase 1 smoke pilot → **60 items for v0** (40 core + 20 hidden-domain, 100% human-audited) → **~100 items for v1.0** once validated.
2. **Call 1 — Design the language (blind).** The model under test gets the task rules, fact-type taxonomy, exact scoring formula, and 10 public dev examples—**never** the test sentences and **never** the decoder JSON layout. It writes a rulebook of at most **3,000 ASCII characters** (newlines allowed). The spec is immediately frozen and SHA-256 hashed.
3. **Call 2 — Encode new sentences.** Given its own frozen spec and the test sentences, the model encodes each sentence into single-line printable ASCII (`0x20–0x7E`).
   - **Call 3 (surgical repair only):** Used only if Call 1 or Call 2 fails parsing/rules, sending back only the failed item IDs.
4. **Three smaller AIs decode it (1 message per call).** Three pinned open-weight models from three different developers each read `spec + 1 message` (with prefix caching on the spec) and fill a **single generic multi-slot JSON fact checklist** (identical for every sentence, unused optional slots = `null`).
5. **100% deterministic code grading (no AI judge).** Pure Python normalizes values (numbers, dates, lemmas, small synonym map) and counts a fact as recovered if **at least 2 of 3 decoders** match the ground truth.
6. **Hardened metric — Repair-adjusted Compression Ratio (RCR).** Each lost fact costs **1.5× its normalized share of the English sentence's bytes**, corrected per fact for analytical prior chance (summed before clamping at 0):
   - **Plain English = 1.00** (anchor)
   - **Empty / prior-guesser = 0.67** (worse than plain English—prevents selective skipping)
   - **Invalid / unparseable = 0.40**
   - **Real, readable compression > 1.00** (higher is better; deleting long names or clauses never pays)
7. **5 independent runs per model.** Reported: mean RCR with 95% hierarchical bootstrap CI, worst-run RCR, `pass^5`, full-recovery rate, **`Spec Lift`** (RCR with spec minus RCR without spec), Leave-Own-Family-Out (LOFO) bias audit, and cost.

## Project phases

- **Phase 0 (Done):** Lock Option A final design spec in `sandbox/`.
- **Phase 1 (Done):** 15-item smoke pilot in `sandbox/pilot/` — locked 3-decoder panel (`qwen/qwen3.5-9b`, `google/gemma-4-26b-a4b-it`, `mistralai/ministral-8b-2512`), verified 100.0% plain-English ceiling, surfaced & fixed 4 schema/normalizer bugs, and confirmed frontier headroom above the 3-line shorthand baseline (`pilot/PILOT-REPORT.md`).
- **Phase 2 (Next):** Build production item generator, deterministic scorer, unit tests, and cached CLI harness.
- **Phase 3:** Pre-run SHA-256 commitment, plain-English & paraphrase ceiling checks, 100% human audit, baselines, and red-team exploit suite.
- **Phase 4:** Run initial model lineup (5 runs each), audit 30 passing items + shared failures, write error analysis & Epoch self-audit.
- **Phase 5:** Export sanitized `tf-bundle/2` snapshot and publish a `tf-*` GitHub Release to `tensorfactory.net`.
- **Phase 6:** Ongoing model additions, version rotation, and optional v1.x/v2.0 extensions (Track G, tight spec cap K, noise H, Interlingua J).

# Decision log

The status of each design decision for **Codebook Relay** (`ai-language-bench`). **Decided** means confirmed by the project owner. **Pending pilot** means finalized right after the Phase 1 15-item smoke pilot.

## Decided

| ID | Decision | Date | Rationale |
|---|---|---|---|
| D1 | At most **3 API calls per run** to the model under test. Decoder-panel calls are counted separately (small, cheap open-weight models, identical for every model). | 2026-12-14 | Budget constraint. Frontier calls are the expensive part. |
| D2 | **5 independent runs per model**, each with a fresh conversation, shuffled item order, and fresh item IDs. | 2026-12-14 | Meets Epoch's "5 or more runs" recommendation for error bars and enables `pass^5` reliability. Spec-to-spec variance across runs is the largest variance source. |
| D3 | Keep design docs and Phase 1 smoke pilot inside `sandbox/` until Phase 1 finishes and Phase 2 implementation begins. | 2026-12-14 | Keeps the repository root clean while locking empirical pilot choices. |
| D4 | **Option A (Track A: design → encode, +1 surgical repair call) is final for v0/v1.0.** Defer Track G (feedback round) and other extensions (K, H, J) until after v1.0 is proven. | 2026-12-14 | Halves harness complexity and API cost; proves core signal first. Repair call sends back only failed item IDs. |
| D5 | **Item count:** 15 items for the Phase 1 smoke pilot → **60 items for v0** (40 core + 20 hidden-domain with unseen clause structures, plus 20 public dev items) → scale to **~100 items** (including 20–30 private cross-version anchors) for v1.0 once the pilot confirms headroom and zero Call 2 fatigue. | 2026-12-14 | 60 items barely widens 95% CIs (spec variance dominates), avoids 150-item single-call output fatigue, cuts panel cost by 60%, and allows 100% human auditing. |
| D6 | **Decoding & grading:** 3 pinned open-weight decoders from 3 different developers fill a **single generic multi-slot JSON fact checklist**, graded **100% deterministically in pure Python** (no separate LLM judge/reader, no MCQ distractor generator). | 2026-12-14 | Eliminates LLM-as-judge drift and MCQ authoring bugs, halves panel LLM calls, and blocks hedging structurally. Two guardrails: (1) identical generic checklist for every sentence (zero item-structure leakage); (2) hide the JSON schema layout from Call 1 while explicitly stating value-exactness and normalization rules. Clauses (`cause`/`condition`) use structured atomic sub-slots to avoid paraphrase false negatives. |
| D7 | **1 message per decoder call** with prefix/KV caching on the frozen spec (no 10-message batching in production; Phase 1 pilot compares 1-per-call vs batched empirically). | 2026-12-14 | Prevents cross-item interference and line-alignment errors in small decoders on cryptic codes while keeping spec-token overhead low via prefix caching. |
| D8 | **Headline metric: Normalized per-fact-length RCR with repair multiplier `λ = 1.5` and non-clamped per-fact chance correction.** | 2026-12-14 | Weighting each fact by its normalized byte share (`w_j = b_j / Σ b_k`) stops selective deletion of long names/clauses; `λ = 1.5` makes Plain English = 1.00, Empty = 0.67, Invalid = 0.40 (closing selective abstention and incompressible-word deletion); summing `(m_j - p_j) / (1 - p_j)` before clamping at 0 fixes 50/50 boolean chance-correction bias. |
| D9 | **Balanced generator priors** on low-arity structural facts (50/50 polarity, balanced tenses, balanced modalities, balanced relative time, randomized role order). | 2026-12-14 | Prevents empty/stub messages from harvesting free credit on skewed defaults. |
| D10 | **Spec cap = 3,000 characters** (printable ASCII `0x20–0x7E` plus `\n` `0x0A` for formatting). **Messages** are single-line printable ASCII only (`0x20–0x7E`), measured in bytes on the decoded string after JSON parsing. | 2026-12-14 | Smaller than 6,000 chars so models compress via grammar/rules rather than dumping a 1,000-entry vocabulary table, and easier for small decoders to attend to accurately. Fixes the `0x0A` newline bug on specs. |
| D11 | **Describe decoders generically** in Call 1 ("three small open-weight instruction-tuned LLMs from different developers, with no tools"). Never name exact panel checkpoints to the designer. | 2026-12-14 | Prevents overfitting to one model's quirks and allows panel upgrades across versions. |
| D12 | **Hidden-domain strata (Design I)** included from v0, using genuinely unseen clause/relation patterns (not just swapped nouns). | 2026-12-14 | Free test of generality; catches models that overfit to dev templates. |
| D13 | **Required headroom diagnostics:** Add a **3-line English shorthand** baseline and report **`Spec Lift` = RCR(with spec) − RCR(no spec)** (run on a lightweight subset/1 run to keep cost negligible), plus **Leave-Own-Family-Out (LOFO)** 2-of-2 non-family audit when a tested model shares a developer family with a panel decoder. | 2026-12-14 | Proves models beat trivial SMS shorthand and genuinely invent learnable rules, and audits family bias cleanly. |
| D14 | **Privacy & lifecycle:** Test items, private pools, seeds, and live-version messages stay private while a version is live; publish a pre-run SHA-256 commitment; provide NDA access to reviewers; reveal items when a version retires. | 2026-12-14 | Zero contamination while meeting Epoch's Full/Partial reviewability gate. |
| D15 | **Locked 3-decoder panel (closes `O7`):** `qwen/qwen3.5-9b` (Alibaba, `reasoning.effort="none"`), `google/gemma-4-26b-a4b-it` (Google, `reasoning.effort="none"`), and `mistralai/ministral-8b-2512` (Mistral). | 2026-12-14 | Selected empirically via the Phase 1 15-item pilot (`pilot/PILOT-REPORT.md`): achieves **100.0% Plain-English panel majority recovery (RCR = 1.000)** and **≥ 0.989 paraphrase fidelity** across all 3 distinct developers. Dropped `meta-llama/llama-4-scout` (omitted `negated=false` / `modality=factual`) and `google/gemma-3-12b-it` (broken JSON grammar on OpenRouter). |
| D16 | **Phase 1 empirical schema & harness refinements:** (1) Merge `attribute` + `object` into one `object` noun phrase (**16 universal slots**); (2) remove `refused` from `modality` (`factual \| must \| might \| planned`); (3) align `tense` strictly to event time; (4) do not force `response_format=json_object` on decoders (strip markdown fences in parser); (5) set `max_tokens >= 16384` for models under test and retry `finish_reason == "error"` without caching. | 2026-12-14 | Reduced ceiling misses across all 4 decoders by **90% (296 → 30)**, pushed Plain-English panel recovery from 46.7% → **100.0%**, and prevented thinking-token truncation on reasoning models (`claude-haiku-5.5`). |

## Pending Pilot (Phase 1)

*None — all open v0/v1.0 design decisions (`D1–D16`, including `O7`) are now locked after Phase 1.*

## Deferred to v1.x / v2.0 (Out of Scope for v0/v1.0)

| ID | Candidate Extension | Why Deferred |
|---|---|---|
| F1 | **Track G** (design → dev feedback → revise → encode) | Build only after Track A is validated; add surgical syntax-repair support so a single bad quote does not invalidate a 3-call run. |
| F2 | **Tight spec cap (Design K, 1,000 chars)** | First difficulty knob when v1.0 scores bunch up; zero extra engineering cost. |
| F3 | **Noisy channel (Design H, seeded char corruption)** | Second difficulty knob to reward designed redundancy. |
| F4 | **Interlingua (Design J, multilingual source)** | Best lever if frontier models converge purely on English shorthand. |
| F5 | **Real-world holdout stratum** (10–15 hand-curated non-template items) | Optional generalization check once synthetic pipeline is stable. |

## Change history

| Version | Date | Changes |
|---|---|---|
| v0.1 | 2026-12-14 | First proposal: designs A–F, recommended design A, Epoch alignment. |
| v0.2 | 2026-12-14 | 5 runs confirmed; Eugene Yan alignment; designs G–M; `pass^5`, worst-run RCR, RCR-det, anchor set, audits. |
| **v1.0-final (Phase 0)** | **2026-12-14** | **Option A locked as final.** Dropped Track G from v0, dropped Reader LLM + 1,200 MCQs in favor of a universal generic multi-slot JSON checklist graded purely in Python, hardened RCR (normalized per-fact-length weights + `λ = 1.5` + non-clamped per-fact chance correction + balanced priors), cut v0 size to 60 items (→ ~100 in v1.0), tightened spec cap to 3,000 chars (allowing `\n`), switched to 1-message/call with prefix caching, added 3-line English shorthand baseline, `Spec Lift`, Paraphrase Ceiling Check, and LOFO audit. |
| **v1.0-pilot (Phase 1)** | **2026-12-14** | **Phase 1 smoke pilot completed (`sandbox/pilot/PILOT-REPORT.md`).** Locked 3-decoder panel (`D15`: `qwen/qwen3.5-9b`, `google/gemma-4-26b-a4b-it`, `mistralai/ministral-8b-2512`) and empirical schema/harness refinements (`D16`: 16-slot schema, 4-value modality, event-time tense, reasoning token caps, `finish_reason=error` retries). Verified 100.0% plain-English ceiling, strong `Spec Lift` (+0.236 to +0.247), clear nano→mini→frontier separation, and frontier headroom above the 3-line English shorthand baseline. |

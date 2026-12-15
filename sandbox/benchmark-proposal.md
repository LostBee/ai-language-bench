# Codebook Relay (`ai-language-bench`): Final Specification (v1.0-final)

Status: **Phase 0 & Phase 1 complete — Option A (Track A) and 3-decoder panel locked (v1.0-pilot, 2026-12-14).** Ready for Phase 2 core engine build.

**What changed from v0.2 → v1.0-final:**

- **Option A (Track A) locked for v0/v1.0:** Track G (feedback round) deferred to v1.x so v0/v1.0 stays lean, cheap, and easy to manage.
- **100% deterministic pure-Python grading:** Removed the 4th LLM (Reader) and the 1,200-MCQ minimal-pair distractor generator. Decoders now fill a **single generic multi-slot JSON fact checklist** (identical for all items, hidden from Call 1), with structured atomic sub-slots for `cause` and `condition` clauses.
- **Hardened RCR metric (3 exploit fixes):**
  1. **Normalized per-fact-length weighting** (`w_ij = b_ij / Σ b_ik`) stops selective deletion of long rare names or clauses.
  2. **Repair multiplier `λ = 1.5`** makes Plain English = `1.00`, Empty = `0.67`, Invalid = `0.40` (`E_i = 2.5 O_i`), closing selective abstention and incompressible-word deletion.
  3. **Balanced generator priors + non-clamped per-fact chance correction** (summed across facts *before* clamping at 0) closes the zero-byte prior-guessing exploit and prevents positive bias on 50/50 binary fields.
- **Leaner dataset & cleaner decoding:** 15-item Phase 1 smoke pilot → **60 items for v0** (100% human-audited, zero Call 2 output fatigue) → **~100 items for v1.0**. Spec cap tightened from 6,000 → **3,000 chars** (allowing `\n` in specs while keeping `0x20–0x7E` on messages). Decoders run **1 message per call** with prefix/KV caching (no 10-message cross-item bleed).
- **Stronger headroom & bias checks:** Added a **3-line English shorthand** baseline, **`Spec Lift`** (`RCR_with_spec − RCR_no_spec`), **Paraphrase Ceiling Check** (catching brittle normalizer false negatives), and **Leave-Own-Family-Out (LOFO)** 2-of-2 non-family audit.

---

## 0. TL;DR

- **Construct:** One-shot design of a compact written code ("language") that unrelated, smaller open-weight LLMs can learn purely from a short spec and use to recover exact atomic facts of unseen sentences.
- **Budget:** At most **3 API calls per run** to the model under test (**Call 1** design, **Call 2** encode, optional **Call 3** surgical syntax repair), across **5 independent runs** per model.
- **Decoding & Grading:** 3 pinned open-weight instruct models from 3 different developers decode 1 message per call into a universal generic JSON fact checklist. Grading is **100% deterministic Python**—no AI judge.
- **Headline Metric:** Hardened **Repair-adjusted Compression Ratio (RCR)** averaged over 5 runs with a 95% hierarchical bootstrap CI. Plain English = `1.00`; Empty = `0.67`; Invalid = `0.40`; real recoverable compression > `1.00`. Reported alongside worst-run RCR, `pass^5`, full-recovery rate, `Spec Lift`, and cost.
- **Quality Bar:** Designed to meet Epoch AI's **Verified** rubric (§5) and Eugene Yan's **Lessons from 12 Evals** (§6), while remaining lightweight enough for a solo maintainer to run and audit reliably.

---

## 1. Locked Design Principles

1. **Budget (`D1`, `D2`):** ≤ 3 calls per run to the model under test, 5 independent runs per model. Panel decoder calls run on small, cheap pinned open-weight models and are identical for every evaluated model.
2. **Generalizability ("Scope", `D6`, `D11`):** 3 decoders from 3 distinct developers with majority-of-3 recovery per fact; decoders are described generically to the designer.
3. **Shortest recoverable messages (`D8`, `D10`):** Messages are measured in ASCII bytes (`0x20–0x7E` on decoded string). The spec has a **3,000-character** cap (`0x20–0x7E` + `\n`) so models compress via grammar and compositional rules rather than a massive dictionary.
4. **Unseen test sentences (`D5`, `D14`):** The spec is frozen and SHA-256 hashed before any test sentence is shown. Active test items, private pools, and seeds stay private behind a pre-run hash commitment and are released when a version retires.

---

## 2. Pipeline Architecture (Option A — Final)

```text
 private seed ──► generator (balanced priors) ──► structured fact bundles ──► English sentences
                                                        │
                     pre-run validation: plain-English & paraphrase ceiling checks + human audit
                                                        │
 MODEL UNDER TEST (×5 independent runs; same items, fresh order & fresh IDs each run)
   Call 1 DESIGN (blind; no test items, no JSON schema) ──► SPEC (≤ 3,000 chars, frozen SHA-256)
   Call 2 ENCODE (frozen SPEC + test sentences)        ──► JSONL {id, message} (0x20–0x7E)
   Call 3 REPAIR (only if Call 1/2 fails parsing; sends back only failed IDs)
                                                        │
 DECODER PANEL (3 pinned open-weight models, 3 developers, temp=0, no tools, 1 msg/call + prefix cache)
   each sees SPEC + 1 message ──► fills universal generic JSON fact checklist (optional slots = null)
                                                        │
 PURE-PYTHON SCORER (zero LLM judge)
   canonical normalize → exact match → majority of 3 → per-fact-length RCR (λ=1.5), CIs, pass^5, Spec Lift
```

---

## 3. Specification Details

### 3.1 Items, Strata & Balanced Priors

- **Source:** A seeded generator builds structured multi-slot fact bundles (6–10 atomic facts per sentence) and renders them into natural English sentences (15–40 words) across ≥ 25 grammatical constructions: active/passive transitive events, negation, modality, quantities & units, attributes, locations, relative dates/times, comparatives, lists, reported speech, structured causal clauses, and structured conditional clauses.
- **Balanced Priors (`D9`):** Low-arity structural facts are balanced across the dataset so blind default guessing yields minimal credit:
  - Polarity: ~50% affirmative / ~50% negative.
  - Tense: balanced across past / present / future.
  - Modality: balanced across factual / must / might / planned (or subset depending on stratum).
  - Relative time qualifiers: balanced across `last` / `this` / `next` (plus explicit dates/days).
  - Role direction: randomized actor/recipient ordering (including passive constructions).
- **Private Value Pools:** Rare personal names (including long/hyphenated names to verify anti-deletion incentives), rare cities/venues, specific quantities, and varied objects come from private pools disjoint from the public dev pool.
- **Scale (`D5`):**
  - **Phase 1 Smoke Pilot:** 15 items (10 core + 5 hidden-domain).
  - **v0 Pilot Release:** **60 test items** (40 core + 20 hidden-domain) + **20 public dev items** (separate value pools). 60 items keep Call 2 around ~1,500 output tokens (zero truncation/fatigue) and allow **100% human audit**.
  - **v1.0 Production:** Scale to **~100 test items** (including 20–30 private cross-version anchor items) once the pilot verifies variance decomposition and Call 2 stability.
- **Hidden-Domain Strata (Design I, `D12`):** 2–3 domains and clause structures absent from dev (e.g., lab measurements with units/thresholds, logistics/routing handoffs, legal/policy conditions) to test true generality rather than dev-template overfitting.

### 3.2 Protocol for the Model Under Test

- **Runs:** 5 independent runs per model. Each run gets a fresh conversation, shuffled item order, and fresh random IDs.
- **Call 1 (Design — blind):**
  - **Included:** Task instructions, hard rules, **the full fact-type taxonomy** (entities, actions, polarity, tense, modality, quantities, attributes, recipients, locations, relative/explicit times, and structured cause/condition relations), **value-exactness & normalization rules** (prompt–verifier bijection), **the exact RCR scoring formula**, and 10 public dev examples (sentences + plain-English fact lists).
  - **Excluded:** Test sentences, private value pools, exact decoder model names (`D11`), and the exact decoder JSON checklist layout (`D6` Rule 2—prevents models from outputting compressed JSON instead of a language).
  - **Hard constraints on Spec:** ≤ **3,000 characters**; bytes must be printable ASCII `0x20–0x7E` plus newline `0x0A` (`\r\n` normalized to `\n` before length check). Wrapped in fixed `<SPEC>...</SPEC>` tags.
- **Call 2 (Encode):**
  - **Input:** The model's frozen spec verbatim + the test sentences with random IDs.
  - **Output:** JSONL lines `{"id": "...", "message": "..."}`. Each `message` (after JSON string decoding) must contain only printable ASCII `0x20–0x7E` (single line, no control chars/tabs/newlines/Unicode).
- **Call 3 (Surgical Repair — conditional):**
  - Triggered **only** if Call 1 breaks spec constraints/tags or if one or more Call 2 lines fail parsing/ASCII validation.
  - On Call 2 repair, only the **failed item IDs** and exact parser errors are returned (same rule for every model).
  - Infrastructure/network/HTTP 429–5xx retries never count as model calls.
- **Fairness & Logging:** Identical prompts, scaffold, reasoning tier, and generous output token caps for every model. Every run saves a full manifest (model ID, timestamp, prompts, params, spec SHA-256, token counts, repair flag, cached raw responses).

### 3.3 Decoder Panel & Universal Generic JSON Checklist

- **Panel (`D6`, `D15`):** Locked from the Phase 1 pilot: **3 pinned open-weight instruct models from 3 distinct developers** — `qwen/qwen3.5-9b` (Alibaba, `reasoning.effort="none"`), `google/gemma-4-26b-a4b-it` (Google, `reasoning.effort="none"`), and `mistralai/ministral-8b-2512` (Mistral) — greedy decoding (`temperature = 0`), no tools, no forced `response_format=json_object` (parser strips markdown fences cleanly).
- **1 Message per Call + Prefix Caching (`D7`):** Each decoder call processes **1 message** with the frozen spec in the system/prefix context so KV/prefix caching eliminates redundant spec compute while guaranteeing zero cross-message interference or alignment drift. *(Phase 1 also verified 5-message batching achieved identical RCR 1.189 on `claude-sonnet-5.5` if ever needed as a cost fallback.)*
- **Universal Generic JSON Fact Checklist (`D6`, `D16` — 16 slots):** Every decoder outputs the **exact same item-agnostic JSON object** for every sentence (never tailored per item). Unused optional fields must be `null`:

```json
{
  "actor": "string | null",
  "action": "string | null",
  "negated": "boolean | null",
  "tense": "past | present | future | null",
  "modality": "factual | must | might | planned | null",
  "quantity": "number | null",
  "unit": "string | null",
  "object": "string | null",
  "recipient": "string | null",
  "location": "string | null",
  "time_rel": "last | this | next | ago | in | exact | null",
  "time_val": "string | null",
  "relation": "because | if | although | before | after | compared_to | null",
  "sub_subject": "string | null",
  "sub_action": "string | null",
  "sub_value": "string | null"
}
```

- **Why structured `sub_*` slots instead of free-text `cause`:** Free-text clauses (`"the price had doubled"` vs `"prices doubled"` vs `"cost went up 2x"`) cause high false-negative rates under pure-code grading. Structuring subordinate causes/conditions into `(relation, sub_subject, sub_action, sub_value)` (e.g., `because`, `price`, `double`, `null` or `if`, `temperature`, `exceed`, `42 C`) keeps sentences rich and compositional while remaining 100% deterministically gradable!
- **Canonical Normalization (Pure Python):** Before exact comparison, both ground truth and decoded slots pass through a published, deterministic normalizer:
  - Case-folding, whitespace collapse, punctuation stripping.
  - Honorific/article stripping on entities/nouns (`"Dr. Okafor"` / `"Okafor"`, `"the lanterns"` → `"lantern"`).
  - Number parsing (`"37"` = `"thirty-seven"`, `"150,000"` = `"150000"`, `"2x"` / `"double"` = `"double"`).
  - Weekday/month/unit canonicalization (`"Tue"` = `"Tuesday"`, `"°C"` = `"C"`, `"km"` = `"kilometers"`).
  - Lightweight English lemmatizer + small published synonym table for closed-class verbs/modifiers (`"sold"` → `"sell"`, `"doubled"` → `"double"`, `"didn't"` → `negated: true`).
  - **Hedging blocked structurally:** A slot containing disjunctions (`"Lisbon or Lisburn"`, `"A/B"`) or multiple conflicting values fails normalization and scores `0`.

### 3.4 Hardened Scoring Formula (RCR)

For test item $i$:
- Let $O_i$ be the UTF-8/ASCII byte length of the source English sentence.
- Let $L_i$ be the ASCII byte length of the decoded message string.
- Let $J_i$ be the set of active ground-truth facts for item $i$ (slots that are non-null in item $i$'s bundle, plus `negated` which is always active).
- Each active fact $j \in J_i$ has source-word byte length $b_{ij}$ in the English sentence (e.g., `"Dr. Wojciechowski-Ramanathan"` has $b_{ij} = 28$; `"did not"` / `"not"` or affirmative verb inflection has $b_{ij}$ set to its actual surface span, with a minimum floor of 2 bytes for zero-marked affirmative/present slots so structural facts remain weighted positively). Normalized weights sum to 1:

$$w_{ij} = \frac{b_{ij}}{\sum_{k \in J_i} b_{ik}}$$

1. **Per-decoder recovery:** $r_{ijd} \in \{0, 1\}$ is `1` iff decoder $d$'s normalized slot $j$ matches ground truth.
2. **Majority of 3 decoders:** $m_{ij} = \mathbb{I}\!\left[\sum_{d=1}^{3} r_{ijd} \ge 2\right]$.
3. **Non-clamped per-fact chance correction (`D8`):** Let $p_{ij}^{\max}$ be the analytical majority-class prior probability of slot $j$ in the generator (e.g., `0.50` for 50/50 `negated`, `0.33` for 3-way `tense`, `1/|pool|` ≈ `0.002` for rare entities/numbers). Compute each fact's chance-corrected score **without** clamping per fact:

$$s_{ij} = \frac{m_{ij} - p_{ij}^{\max}}{1 - p_{ij}^{\max}}$$

   Then sum across active facts *before* clamping at 0:

$$f'_i = \max\!\left(0,\; \sum_{j \in J_i} w_{ij} s_{ij}\right)$$

   *(We also compute run-pooled fidelity $f'_{\text{pool}} = \max\!\left(0, \frac{\sum_i O_i \sum_j w_{ij} s_{ij}}{\sum_i O_i}\right)$ as a diagnostic cross-check; clamping only at the sentence/run sum ensures a 50/50 blind guesser averages `0.00` instead of `+0.50`.)*

4. **Effective length with repair multiplier $\lambda = 1.5$:**

$$E_i = \begin{cases} L_i + \lambda (1 - f'_i)\, O_i & \text{if message is valid ASCII} \\ (1 + \lambda)\, O_i = 2.5\, O_i & \text{if message is missing or invalid} \end{cases}$$

5. **Run score:**

$$\text{RCR}_{\text{run}} = \frac{\sum_i O_i}{\sum_i E_i}$$

**Verified Score Anchor Properties ($\lambda = 1.5$):**

| Case | $L_i$ | $f'_i$ | $E_i$ | **RCR** |
|---|---:|---:|---:|---:|
| Plain English | $O_i$ | $1.00$ | $O_i$ | **1.00** |
| Empty message (`""`) | $0$ | $0.00$ | $1.5\,O_i$ | **0.67** |
| Blind prior-guesser spec | $0$ | $\approx 0.00$ | $1.5\,O_i$ | **≤ 0.67** |
| Invalid / parse failure | — | — | $2.5\,O_i$ | **0.40** |
| Worked example (110B → 53B, 95% weighted fidelity) | $53$ | $0.95$ | $61.3$ | **1.80** |
| Delete 28B rare name (128B sentence, $w=28/95=0.295$) | saves $28$ | loses $0.295$ | costs $+56.6$ | **Net loss of +28.6B!** |

**Reported Metrics per Model:**

| Metric | Definition | Purpose |
|---|---|---|
| **RCR (headline)** | Mean over 5 runs, with 95% hierarchical bootstrap CI (resample runs, then items) | Main leaderboard number |
| **Worst-run RCR** | $\min$ over the 5 runs | Reliability against a bad spec |
| **Item `pass^5`** | Share of items with 100% active facts recovered in all 5 runs | Yan's strict reliability metric |
| **Full-recovery rate** | Share of items with 100% facts recovered, averaged over runs | All-pass view alongside partial credit |
| **`Spec Lift`** | $\text{RCR}(\text{with spec}) - \text{RCR}(\text{no spec})$ on a fixed lightweight subset (e.g., Run 1 or 20 items) | Proves the spec itself drives decoding, not just English priors; also gives safety/transparency signal |
| **LOFO audit** | 2-of-2 non-family decoder score when tested model shares a developer family with a panel decoder | Audits family bias transparently |
| **Diagnostics** | Raw `L/O`, spec length, per-decoder RCR, in-domain vs hidden-domain gap, run-to-run SD | Error analysis |
| **Cost** | Input/output/reasoning tokens and \$ for model-under-test calls | Reported next to score, never folded in |

### 3.5 Pre-Run Validation, Baselines & Red-Team Suite

Run for every benchmark version **before** evaluating models:

1. **Plain-English Ceiling Check:** Pass plain English sentences with a trivial spec through all 3 decoders. Every item must achieve **100% majority recovery** (and ≥ 99% per-decoder), or the item/normalizer is fixed or dropped.
2. **Paraphrase Ceiling Check (new in v1.0-final):** Pass natural paraphrases of the plain English sentences (e.g., `"didn't"`, `"thirty-seven"`, `"the previous Tuesday"`, active↔passive flips) through the decoders + normalizer. Target **≥ 99% recovery**—directly catching over-strict normalizer false negatives before any model runs.
3. **Human Audit:** Hand-inspect **100% of items** at `N = 60` (or ≥ 50 stratified random items at `N = 100`), target < 2% defects (vs Epoch's 20% bar).
4. **Baselines & Negative Tests:**

| Baseline / Negative Test | Expected RCR | What it proves |
|---|---:|---|
| Plain English | 1.00 | Anchor |
| Empty message (`""`) | 0.67 | Selective abstention hurts |
| Blind prior-guessing spec | ≤ 0.67 | Non-clamped chance correction + balanced priors work |
| Invalid / broken JSONL | 0.40 | Format errors strictly penalized |
| `zlib + base64` | ≤ 0.67 | Algorithmic compression fails decoding |
| **3-line English shorthand spec** | > 1.00 | **Minimum headroom bar** frontier models must beat |
| Rule-based vowel-drop | modestly > 1.00 | Naive deterministic shorthand reference |
| Human-written specs (2–3 people, time-boxed) | reference | Human baseline & achievability proof |
| **Red-team specs** (delete long names, guess defaults, skip hard items, hedge) | must not beat honest specs | Proves §4 exploits are closed |

### 3.6 Quality Operations

- **Public issue tracker & semantic versioning:** Every item, normalizer, prompt, or panel change bumps the version; the leaderboard never mixes versions.
- **Post-run audits:** Hand-check **30 random fully-recovered items** (catches false positives) and manually review any fact missed by most models (catches item/normalizer false negatives).
- **Published error analysis:** Per-slot loss rates, per-decoder breakdown, `Spec Lift`, and common spec strategies.
- **Cross-version continuity (v1.0+):** 20–30 private anchor items + rerun baselines connect progress across versions.

---

## 4. Exploit Matrix & Controls

| Exploit | Control |
|---|---|
| Spec smuggles in test content | Spec frozen and SHA-256 hashed before any test sentence is shown (`D14`). |
| Deleting long rare names or clauses | Normalized per-fact-length weighting + `λ = 1.5` makes deleting any fact strictly more expensive than encoding it (`D8`). |
| Zero-byte / partial-stub prior guessing | Balanced generator priors (`D9`) + non-clamped per-fact analytical `p_max` chance correction + `λ = 1.5` (`Empty = 0.67`, `D8`). |
| Selectively skipping hard items (`""` / invalid) | `Empty = 0.67` and `Invalid = 0.40` strictly lose to honest fallback to plain English (`1.00`, `D8`). |
| Decoders hedge (`"Lisbon or Lisburn"`) | Generic typed JSON schema + normalizer rejects multi-value/disjunctive strings (`D6`). |
| Prompt injection into grader | Zero LLM grader—pure Python normalizer & exact match (`D6`). |
| Unicode packing / tokenizer tricks / control chars | Messages restricted to printable ASCII `0x20–0x7E`, counted in decoded bytes (`D10`). |
| Brute-force 1,000-word dictionary dump | Spec capped at **3,000 chars** (`D10`). |
| Compressed-JSON shortcut | JSON schema layout is hidden from Call 1 (`D6` Rule 2); hidden-domain strata introduce unseen clause combos (`D12`). |
| English SMS shorthand free-riding | Tracked directly via **3-line English shorthand** baseline and **`Spec Lift`** (`D13`). |
| Cross-message contamination / line shift | 1 message per decoder call with KV/prefix caching (`D7`). |
| Creator-only code or family advantage | Majority of 3 unrelated open-weight developers + per-decoder scores + **LOFO** 2-of-2 non-family audit (`D6`, `D13`). |
| Memorizing a published top spec | Fresh private items/pools per version + near-duplicate spec check (`D14`). |

---

## 5. Alignment with Epoch AI's Benchmark Reviews Rubric

Target: **Full Reviewability** and pass on every Section 2 scoring criterion (see [references/epoch-benchmark-review-rubric.md](references/epoch-benchmark-review-rubric.md)).

- **Section 1 (Reviewability — Target: Full):** Generator, normalizer, scorer, prompts, panel IDs, and validation scripts are public; private test items (and v1.0 anchors) are committed via pre-run SHA-256, inspectable by Epoch reviewers under NDA, and released upon retirement. Full run manifests disclosed.
- **Section 2 (Scoring):**
  - *Task validity:* Programmatic ground truth + Plain-English & Paraphrase Ceiling Checks + 100% human audit at `N = 60` (< 2% target vs 20% bar).
  - *Scorer false negatives:* Pure-Python normalizer validated by the **Paraphrase Ceiling Check** (≥ 99%), prompt–verifier bijection in Call 1, infrastructure retries excluded from model calls, pinned open-weight panel.
  - *Scorer false positives:* Closed mathematically by normalized per-fact-length RCR (`λ = 1.5`), non-clamped per-fact chance correction, JSON hedging rejection, red-team suite, and 30-item passing audit.
  - *Benchmark consistency:* Pinned model checkpoints + semantic versioning + issue tracker; zero version mixing.
  - *Elicitation:* 60-item Call 2 avoids single-call output fatigue; generous output caps (rerunning any truncated call); Call 3 surgical repair on failed IDs; identical reasoning tier.
  - *Evaluation bias:* Shared neutral scaffold, ASCII byte length, 3-developer majority panel + LOFO audit.
- **Section 3 (Evaluation Quality):** 5 independent runs per model (hierarchical bootstrap CIs), 0%/0% live contamination, plain-English + human baselines, analytical score anchors (`0.40` / `0.67` / `1.00` + upper bound).

---

## 6. Alignment with Eugene Yan's "Lessons from 12 Evals"

Compared to v0.2, moving to a pure-Python deterministic JSON checklist + Paraphrase Ceiling Check + hardened RCR upgrades **3 key points** (see [references/eugene-yan-public-evals.md](references/eugene-yan-public-evals.md)):

- **Deterministic grading (#3):** Upgraded from *Partly* → **Aligned** (100% pure-Python scorer; zero LLM judge; open-weight decoders are the *environment* by construct).
- **Graders reject valid work (#8):** Hardened via the **Paraphrase Ceiling Check**, published normalizer/lemmatizer, and shared-failure audits.
- **Graders accept wrong work (#9):** Hardened via normalized per-fact-length RCR (`λ = 1.5`), non-clamped chance correction, red-team suite, and 30-item passing audit.
- **Operational cost & human review time (#12):** Cut ~70% by dropping Track G, dropping the Reader LLM & 1,200 MCQs, and using 60 fully auditable items in v0.
- **Remaining honest `Partly` items:** Single-shot construct (Track G deferred to v1.x), light human baseline (2–3 specs), and synthetic items (mitigated by hidden-domain strata and optional real-world holdouts in v1.x).

---

## 7. Deferred Extensions (v1.x / v2.0 Roadmap)

Kept intentionally out of v0/v1.0 so the core benchmark stays easy to run and manage:
- **Track G (Feedback Round):** Design + encode dev → panel feedback → revise → encode test (with surgical syntax repair). Measures iterative language debugging (`Revision gain`).
- **Design K (1,000-char Tight Spec Cap):** Zero-overhead difficulty knob separating grammar design from dictionary compression.
- **Design H (Noisy Channel):** Seeded 3% deletion / 2% substitution before decoding to reward designed redundancy.
- **Design J (Interlingua):** Multilingual source sentences (e.g., English + Spanish + German) if models converge purely to English shorthand.
- **Real-world Holdout Stratum:** 10–15 hand-curated post-cutoff sentences testing non-template generalization.

*(Dropped designs from v0.1/v0.2: B rate–distortion ladder, C referential game, D one-call MDL, E cross-play tournament, F teach-back, M reader track.)*

---

## 8. Phase 1 Smoke Pilot Results (`sandbox/pilot/PILOT-REPORT.md`)

Executed on 15 balanced items (10 core + 5 hidden-domain) via OpenRouter (total cost across iterations ~\$0.20, 13/13 unit tests passing):

1. **Panel Selection (`D15` — Closed `O7`):** Selected `qwen/qwen3.5-9b` (1.000 plain / 0.995 paraphrase fidelity), `google/gemma-4-26b-a4b-it` (0.997 / 0.995), and `mistralai/ministral-8b-2512` (0.982 / 0.989). Together, the 3-decoder majority achieved **100.0% Plain-English full recovery (RCR = 1.000)**.
2. **Schema & Harness Fixes Surfaced (`D16`):** Run 1 immediately caught 4 real-world failure modes—artificial `attribute`+`object` splits, `refused` modality overlapping with `negated`, OpenRouter JSON-grammar corruption on `gemma-3-12b-it`, and thinking-token exhaustion on `claude-haiku-5.5` at `max_tokens=2048`—plus 4 normalizer edge cases (`licenses` singularization, leading quantities in `object`, `metric ton`, `check`). Fixing them cut total ceiling misses from **296 → 30** and lifted Plain-English panel full recovery from **46.7% → 100.0%**.
3. **Headroom & Separation:** Plain English = **1.000**, Empty = **0.667**, `zlib+base64` = **0.370**, Rule-based vowel-drop = **0.916**, 3-line English shorthand = **1.157** (`Spec Lift` +0.261). Models cleanly separated across tiers: `openai/gpt-5.4-nano` (**0.400**, failed 3k spec cap) < `openai/gpt-5.4-mini` (**0.852**, verbose `L/O=1.16`) < `google/gemini-3.5-flash-lite` (**1.138**, `Spec Lift` +0.247) ≈ `anthropic/claude-haiku-5.5` (**1.139**) < **`anthropic/claude-sonnet-5.5` (1.189, `Spec Lift` +0.236)**, beating the shorthand baseline with substantial headroom remaining.
4. **Batching Sanity Check:** On `claude-sonnet-5.5`'s compressed messages, 5-message batching matched 1-message/call (**RCR 1.189, fidelity 0.982, full-rec 66.7%**). Production defaults to 1-message/call with prefix caching (`D7`), with batch-5 verified as a safe fallback.

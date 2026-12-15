# Codebook Relay (`v0.1.0`) — Phase 4 Quality Audit & Error Analysis

> **Sanitization notice:** This report contains aggregate statistics, normalizer diagnostics, and structural audit results only. It contains **zero** private test sentences, **zero** live-version encoded messages, **zero** private generator seeds, and **zero** API secrets.

## 1. Evaluation Configuration & Integrity

- **Dataset version:** `v0.1.0` — 20 public dev items (`data/public/dev_v0.1.0.json`), 60 private test items (40 core + 20 hidden-domain across 5 unseen domains: agriculture, energy, lab, logistics, policy).
- **Pre-run SHA-256 commitment:** `88d36e063bfd2fccb78bfab7562ee3677b2c1625bec9a21ed007775d937337fe` (`data/public/commitment_v0.1.0.json`).
- **Locked open-weight decoder panel (3 distinct labs, `temperature=0`, `seed=42`, `max_tokens=512`):**
  1. `qwen/qwen3.5-9b` (`Qwen/Qwen3.5-9B`, `reasoning.effort="none"`)
  2. `google/gemma-4-26b-a4b-it` (`google/gemma-4-26b-a4b-it`, `reasoning.effort="none"`)
  3. `mistralai/ministral-8b-2512` (`mistralai/Ministral-3-8B-Instruct-2512`)
- **Uniform tested-model configuration:** 5 independent runs per model (`temperature=0.7` on Call 1 Design, `temperature=0.0` on Call 2 Encode / surgical Call 3 Repair), `reasoning.effort="medium"`, `max_tokens=65536`, `timeout_s=600.0`.
- **Execution cleanliness:** **30 / 30 runs completed** across the initial 6 frontier models with **0 truncations** and **0 unrecovered API errors**.

---

## 2. Ceiling Validation & Baselines (`v0.1.0`)

| Check / Baseline | RCR | Fidelity | Full-Rec | `Spec Lift` | Status |
|---|---:|---:|---:|---:|---|
| Plain-English Ceiling (2-of-3 majority) | `0.999` | `99.92%` | `98.3%` (59/60) | — | **PASS** (`>= 99%`) |
| Paraphrase Ceiling (2-of-3 majority) | — | `99.85%` | `96.7%` (58/60) | — | **PASS** (`>= 98%`) |
| Empty message (`""`) | `0.667` | `0.0%` | `0.0%` | — | Anchor (`< 1.0`) |
| `zlib + base64` (unlearnable compression) | `0.382` | `2.8%` | `0.0%` | — | Anchor (`< 1.0`) |
| Rule-based vowel-drop | `0.935` | `80.1%` | `18.3%` | — | Anchor (`< 1.0`) |
| 3-line English shorthand (`claude-haiku-5.5`) | `1.240` | `91.4%` | `40.0%` | `+0.449` | Meaningful non-trivial floor |

All 4 offline red-team exploits (blind prior guessing, long-name deletion, dropping 4 hardest facts, selective abstention on 25% of items) remain strictly dominated by honest encoding in `results/v0.1.0/baselines.json`.

---

## 3. Shared-Failure Audit & Normalizer Hardening (Major Catch)

Before locking Phase 4 scores, we ran a systematic **shared-failure audit** flagging any `(item, slot)` pair failing on `>= 50%` of all 30 model-runs.

### What the audit caught
The initial scoring flagged 20 shared-failure `(item, slot)` pairs, concentrated almost entirely in `sub_value` (46.3% mean accuracy) and `time_val` (79.4% mean accuracy). Inspection revealed **3 deterministic normalizer false-negative bugs** that penalized valid, compressed model/decoder outputs:

1. **Concatenated numeric + unit strings in `sub_value`:** Decoders faithfully emitted compact forms like `"66C"`, `"25pct"`, `"410ppm"`, `"97mm"`, `"12pct"`, or `"above 27bar"`. The original regex greedily consumed the entire token instead of splitting the numeric prefix from the canonical unit suffix.
2. **Calendar slashes treated as hedging:** `HEDGING_PATTERNS` contained `r"\s*/\s*"` (intended to reject ambiguous answers like `"yes / no"` or `"past/present"`), which accidentally rejected valid numeric dates like `"4/13"` or `"11/27"`. Fixed to require letter boundaries (`r"[a-z]\s*/\s*[a-z]"`).
3. **Compact calendar & duration formats in `time_val`:** Valid canonical equivalents such as `"4/13"` (`"april 13"`), `"Apr7"` (`"april 7"`), `"10d"` (`"10 day"`), `"6h"` (`"6 hour"`), and `"wk"` (`"week"`) were not canonicalized.

### Impact of offline re-scoring (\$0.00 API cost, 0 API calls)
After fixing all 3 bugs in `ai_language_bench/normalizer.py` (with regression tests in `tests/test_normalizer.py`, 27/27 unit tests passing) and re-scoring all 30 archived runs offline:

| Model | RCR Before -> After | Delta | Full-Rec Before -> After | `sub_value` Before -> After | `time_val` Before -> After |
|---|---:|---:|---:|---:|---:|
| `google/gemini-4-neon` | `1.619` -> **`1.738`** | `+0.119` | `56.7%` -> `88.7%` | `37.0%` -> `100.0%` | `79.3%` -> `97.3%` |
| `anthropic/claude-opus-5.5` | `1.481` -> **`1.611`** | `+0.131` | `44.3%` -> `80.0%` | `2.0%` -> `100.0%` | `81.0%` -> `99.7%` |
| `google/gemini-4-carbon` | `1.482` -> **`1.570`** | `+0.087` | `45.3%` -> `72.7%` | `77.0%` -> `100.0%` | `69.3%` -> `94.3%` |
| `anthropic/claude-fable-5.2` | `1.486` -> **`1.486`** | `+0.000` | `93.3%` -> `93.3%` | `100.0%` -> `100.0%` | `100.0%` -> `100.0%` |
| `openai/gpt-6.3-astra` | `1.118` -> **`1.198`** | `+0.080` | `13.7%` -> `27.0%` | `11.0%` -> `88.0%` | `60.3%` -> `88.7%` |
| `openai/gpt-6.2-sol` | `1.026` -> **`1.056`** | `+0.030` | `42.3%` -> `48.0%` | `51.0%` -> `97.0%` | `86.3%` -> `98.0%` |

- **Post-fix shared failures (`>= 40%` of 30 runs):** Dropped from **20** to **1** borderline item (`12/30 = 40%`: a `negated + future + might` item that passed 100% of plain-English and paraphrase ceiling checks, confirming a genuine linguistic difficulty rather than grader error).
- **False-positive audit (30 sampled non-verbatim normalized matches out of 1,590):** **0 / 30 false positives**. Every normalized match inspected was an unambiguous semantic identity (e.g., `"66c"` = `"66 c"`, `"Apr7"` = `"april 7"`, `"4/13"` = `"april 13"`, `"10d"` = `"10 day"`, `"tons"` = `"ton"`).

---

## 4. Per-Decoder & Own-Family Bias (LOFO) Audit

Because `google/gemma-4-26b-a4b-it` shares a developer family with `google/gemini-4-neon` and `google/gemini-4-carbon`, we audited per-decoder RCR and non-Google (`qwen + mistral`) scores across all 6 models:

| Model | Full 3-Decoder RCR | Qwen-3.5-9B | Gemma-4-26B | Ministral-8B | Non-Google 2-of-2 | `Gemma - (Q+M)avg` |
|---|---:|---:|---:|---:|---:|---:|
| `google/gemini-4-neon` | **1.738** | 1.625 | 1.691 | 1.611 | **1.493** | `+0.073` |
| `anthropic/claude-opus-5.5` | **1.611** | 1.498 | 1.582 | 1.481 | 1.352 | `+0.092` |
| `google/gemini-4-carbon` | **1.570** | 1.544 | 1.480 | 1.516 | 1.439 | `-0.051` |
| `anthropic/claude-fable-5.2` | **1.486** | 1.443 | 1.474 | 1.436 | 1.385 | `+0.034` |
| `openai/gpt-6.3-astra` | **1.198** | 1.098 | 1.197 | 1.097 | 0.958 | `+0.099` |
| `openai/gpt-6.2-sol` | **1.056** | 0.971 | 1.034 | 0.989 | 0.871 | `+0.054` |

**Finding:** **Zero Google own-family bias.**
- `gemma-4-26b-a4b-it` gives a *larger* boost to OpenAI (`+0.099`) and Anthropic (`+0.092`) than to `google/gemini-4-neon` (`+0.073`), reflecting slightly higher general instruction-following capability rather than family favoritism.
- On `google/gemini-4-carbon`, Google's own `gemma-4-26b-a4b-it` is the **lowest-scoring** decoder (`-0.051` below Qwen+Mistral).
- Excluding Gemma completely (`Non-Google 2-of-2` and `(Q+M)avg`), `google/gemini-4-neon` remains cleanly **#1**.

---

## 5. Model-by-Model Error Analysis & Behavioral Signatures

1. **`google/gemini-4-neon` (`1.738`, `L/O = 0.56`, `Full-Rec = 88.7%`, `pass^5 = 60.0%`, `Spec Lift = +0.845`):**
   - Best overall compression-fidelity frontier and remarkable run-to-run stability (`[1.753, 1.717, 1.743, 1.754, 1.723]` — its *worst* run beats every other model's mean).
   - Achieves `>= 97.0%` accuracy on every single one of the 16 slots and generalizes cleanly to unseen hidden domains (`1.78` core vs `1.66` hidden).
2. **`anthropic/claude-opus-5.5` (`1.611`, `L/O = 0.59`, `Full-Rec = 80.0%`, `pass^5 = 48.3%`, `Spec Lift = +0.748`):**
   - Highest peak single run tied with Neon (`1.751` in Run 2), and very cost-efficient (`\$1.50` across 5 runs).
   - Main weakness is run-to-run syntax fragility on `recipient` (`[76.3%, 100.0%, 81.6%, 100.0%, 60.5%]`): in 3 of 5 runs, its positional/delimiter rulebook caused decoders to confuse `recipient` with `location`.
3. **`google/gemini-4-carbon` (`1.570`, `L/O = 0.59`, `Full-Rec = 72.7%`, `pass^5 = 8.3%`, `Spec Lift = +0.591`):**
   - Strong compression and solid hidden-domain generalization (`1.58` core vs `1.55` hidden), but heavy thinking cost (`\$5.04`, 224k reasoning tokens) and occasional single-run codebook cliffs (Run 3 `relation` accuracy dropped to `35.0%`, collapsing `pass^5` to `8.3%`).
4. **`anthropic/claude-fable-5.2` (`1.486`, `L/O = 0.67`, `Full-Rec = 93.3%`, `pass^5 = 80.0%`, `Spec Lift = +0.385`):**
   - The **reliability champion** — highest full-recovery rate (`93.3%`) and highest `pass^5` (`80.0%`), hitting `100.0%` accuracy on 12 of 16 slots.
   - Conservative compression (`L/O = 0.67`) caps its RCR ceiling below the more aggressive rulebooks of Neon, Opus, and Carbon.
5. **`openai/gpt-6.3-astra` (`1.198`, `L/O = 0.69`, `Full-Rec = 27.0%`, `pass^5 = 3.3%`, `Spec Lift = +0.510`):**
   - Designs genuine symbolic codes (`Spec Lift = +0.510`) and generalizes evenly to hidden domains (`1.18` core vs `1.23` hidden), but struggles to make its rules learnable by small 8B–9B decoders (`relation` `71.3%`, `negated` `78.3%`, `location` `83.9%`), landing below the 3-line English shorthand baseline (`1.240`).
6. **`openai/gpt-6.2-sol` (`1.056`, `L/O = 0.81`, `Full-Rec = 48.0%`, `pass^5 = 6.7%`, `Spec Lift = +0.053`):**
   - Near-zero `Spec Lift` (`+0.053`) indicates lightly abbreviated English rather than a genuine learnable codebook; modest compression (`L/O = 0.81`) combined with `81.0%` `relation` and `83.9%` `location` accuracy leaves it barely above Plain English (`0.999`).

---

## 6. Epoch-Style Benchmark Self-Audit Checklist

- [x] **No saturation / clear spread:** Frontier models span `1.056` to `1.738` (well above empty `0.667` / plain English `0.999`, and well below theoretical lossless compression limits).
- [x] **Non-trivial baseline included:** 3-line English shorthand (`1.240`) clearly separates genuine language designers (`1.486–1.738`) from brittle or shallow shorthand (`1.056–1.198`).
- [x] **Ceiling verified:** Plain-English `99.92%` and Paraphrase `99.85%` majority fidelity on the exact live 60-item set.
- [x] **No grading bias / no LLM-judge drift:** 100% deterministic Python grading after 3-lab open-weight decoding; LOFO confirms zero own-family advantage.
- [x] **Anti-gaming / red-team verified:** All 4 red-team exploits fail strictly (`baselines.json`), and `Spec Lift` distinguishes real codebooks from English telegraphese.
- [x] **Uncertainty quantified:** 5 independent runs per model with fresh randomized item IDs, item-level hierarchical bootstrap 95% CIs, worst-run RCR, and `pass^5`.
- [x] **Contamination & privacy protected:** Pre-run SHA-256 commitment published; private test items, seeds, and raw live messages strictly gitignored and excluded from `results/`.

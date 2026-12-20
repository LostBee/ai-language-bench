# Codebook Relay (`v0.1.0`) — Quantitative & Qualitative Deep-Dive Analysis

> **Contamination & Hygiene Notice:** This report analyzes the 30 archived `v0.1.0` runs (`6 models x 5 runs`) and `results/v0.1.0/`. It contains **zero** raw private `v0.1.0` test sentences, **zero** private encoded test messages, **zero** private generator seeds, and **zero** API keys. All spec excerpts below come strictly from Call 1 language rulebooks (generated before seeing test items, using public dev-style examples) and are explicitly tagged `[RETIRED-v0.1.0-CASE-STUDY]` for coordinator review prior to publication.
>
> **Reproducibility:** All metrics in this document are generated deterministically by `paper/analysis/analyze_v01.py` and stored in `paper/analysis/v01_metrics.json`. Every published `v0.1.0` headline metric (`rcr_mean`, `full_recovery_rate`, `pass_at_k`, `rcr_worst_run`) reproduces `results/v0.1.0/*.json` with `max_abs_diff = 0.0000` using locked `v0.1.0` analytical priors (`get_slot_p_max("0.1.0")`).

---

## 1. Executive Summary: Paper-Headline Findings

1. **The BPE Symbol Tax Rewrites the Leaderboard (`Token-RCR` vs. `Byte-RCR`).**
   Measuring compression in ASCII bytes rewards dense punctuation/sigil packing (`symbol_density` correlates `r = +0.590, p = 0.001` with Byte-RCR). Under real BPE tokenizers (`GPT-4o o200k_base`, `Qwen3.5-9B`, `Ministral-3-8B`, `GPT-2`), invented codebooks suffer a **1.21x–1.70x BPE fragmentation tax** (`2.38–3.63` bytes/token vs. `4.03–4.42` for plain English):
   - **`google/gemini-4-carbon` collapses below plain English (`< 1.00`) on all 4 BPE tokenizers** (`0.971` on GPT-4o, `0.994` on Qwen3.5-9B, `0.959` on Ministral-3-8B), falling from **#3 to #5** (`1.675x–1.699x` BPE tax driven by 6 fixed `|` column delimiters per line).
   - **`anthropic/claude-fable-5.2` jumps from #4 to #2 on both decoder-native BPE tokenizers (`Qwen3.5-9B`: `1.213`; `Ministral-3-8B`: `1.185`) and #1 on `GPT-2` (`1.198`)**, effectively tying `gemini-4-neon` (`1.232`) and `claude-opus-5.5` (`1.225`) within `0.009` on GPT-4o (`1.223`), because its explicit-keyword sigil DSL incurs the lowest BPE tax (`1.22x`) among high-fidelity models.
2. **Boilerplate Stripping vs. True Sub-Fact Compression.**
   Active fact spans occupy **65.63%** of `v0.1.0` English bytes (`94.67 / 144.23 B`), meaning **34.37%** is syntactic/framing boilerplate (implied boilerplate-only ceiling: `RCR = 1.524` at 100% fidelity). An idealized minimal-fact representation (`open literals + 1B per closed enum`) takes **57.15%** (`82.43 B`, implied ceiling `1.750` overall; `1.782` core vs. `1.691` hidden). **`google/gemini-4-neon` (`corpus L/O = 0.5591`) is the only model that compresses strictly below the minimal-fact floor (`0.978x`)**, while the ~`0.09–0.12` core-vs-hidden RCR gap seen across top models is largely structural (`hidden` sentences contain longer open-class domain nouns: `83.0 B` vs. `74.65 B`).
3. **100% Rank Invariance Across `lambda` (`1.0` to `3.0`) & Strong Statistical Power.**
   Model rankings are **identical** across `lambda in {1.0, 1.25, 1.5, 2.0, 3.0}` (`Spearman rho = 1.000`, `Kendall tau = 1.000`; `run30 rho >= 0.967`). In 10,000 paired-item hierarchical bootstraps, **14 of 15 pairwise model comparisons are statistically significant even after Holm-Bonferroni correction (`p_holm < 0.05`)**; only `#2 Opus 5.5 vs. #3 Carbon` is non-significant (`diff = +0.0419`, `p = 0.378`).
4. **High Signal-to-Noise & Near-Zero Decoder Variance.**
   Across all `5,400` single-decoder item observations (`6 models x 5 runs x 60 items x 3 decoders`), **Model identity explains 46.21%** of total variance, whereas **Decoder identity explains only 0.41%** (`Model x Decoder = 0.46%`), confirming the 3-lab open-weight decoder panel is tightly calibrated and unbiased.
5. **Major Qualitative Correction (Opus 5.5) & Concrete Failure Mechanisms.**
   - **Opus 5.5 (`recipient` drops in Runs 1/3/5):** Contrary to the preliminary hypothesis of `recipient`/`location` confusion, **`0 / 31` recipient misses leaked into `location`**. Instead, **100% of recipient errors (31/31)** and **6/7 actor errors** in Runs 1/3/5 were caused by **unexpanded underscore-joined multi-word names (`Harbor_Desk`)**; in Runs 2 & 4 Opus kept natural spaces inside names (`>Harbor Desk@Lyon`) and hit **100.0%** on both `recipient` and `actor`.
   - **GPT-6.2 Sol (`Spec Lift = +0.053`):** Sol explicitly engineered a `:` literal-English escape hatch in its Run 1 spec, then **pulled its own escape hatch on 49/60 items (81.7%)** during encoding (`L/O = 0.968`).
   - **Carbon Run 3 (`relation = 35.0%`):** Carbon's encoder was 100% spec-compliant (`12/12` per relation), but its spec combined **zero delimiter** between 1-char relation codes and subjects (`Bcoastal ferry:delay`) with **5-way overloading** of `<` and `>` across tense, recipient, time, relation, and threshold, causing decoders to default to `"because"` on `30/39` errors (`0/12` on `before` and `after`).
   - **Examples Drive Learnability (`n = 30`):** Spec `example_count` is the single strongest structural predictor of Byte-RCR (`r = +0.718, p = 0.00001`), GPT-4o Token-RCR (`r = +0.753, p < 0.00001`), Full-Rec (`r = +0.597, p = 0.00049`), and `pass^5` (`r = +0.721, p = 0.00001`).

---

## 2. Exact Verification Against Published `results/v0.1.0/`

All 30 archived runs were re-scored offline using `ai_language_bench.scorer.score_run(..., slot_p_max=get_slot_p_max("0.1.0"))`. Every model matches `results/v0.1.0/*.json` to 4 decimal places (`max_abs_diff = 0.0000`):

| Rank | Model | RCR Mean | Worst Run | Full-Rec | `pass^5` | Raw `L/O` | `Spec Lift` (R1) | Cost ($) | Repair Runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `google/gemini-4-neon` | **1.7381** | 1.7171 | 88.67% | 60.00% | 0.5626 | +0.8445 | $2.3774 | 1/5 |
| 2 | `anthropic/claude-opus-5.5` | **1.6115** | 1.5400 | 80.00% | 48.33% | 0.5880 | +0.7479 | $1.5033 | 5/5 |
| 3 | `google/gemini-4-carbon` | **1.5696** | 1.4736 | 72.67% | 8.33% | 0.5898 | +0.5911 | $5.0363 | 1/5 |
| 4 | `anthropic/claude-fable-5.2` | **1.4865** | 1.4628 | 93.33% | 80.00% | 0.6662 | +0.3849 | $2.6073 | 5/5 |
| 5 | `openai/gpt-6.3-astra` | **1.1975** | 1.1299 | 27.00% | 3.33% | 0.6882 | +0.5105 | $0.8810 | 0/5 |
| 6 | `openai/gpt-6.2-sol` | **1.0558** | 0.9352 | 48.00% | 6.67% | 0.8114 | +0.0535 | $0.3503 | 4/5 |

---

## 3. Repair Penalty (`lambda`) Sensitivity Sweep

Sweeping the repair penalty $\lambda \in \{1.0, 1.25, 1.5, 2.0, 3.0\}$ in $E_i = L_i + \lambda (1 - F'_i) O_i$ shows **complete rank invariance** across the entire 3x range of $\lambda$:

| Model | $\lambda=1.0$ | $\lambda=1.25$ | $\lambda=1.5$ (default) | $\lambda=2.0$ | $\lambda=3.0$ | Drop ($1.0 \to 3.0$) |
|---|---:|---:|---:|---:|---:|---:|
| `google/gemini-4-neon` | 1.7546 | 1.7463 | **1.7381** | 1.7221 | 1.6912 | `-0.0634` |
| `anthropic/claude-opus-5.5` | 1.6437 | 1.6274 | **1.6115** | 1.5811 | 1.5251 | `-0.1186` |
| `google/gemini-4-carbon` | 1.6116 | 1.5900 | **1.5696** | 1.5318 | 1.4659 | `-0.1457` |
| `anthropic/claude-fable-5.2` | 1.4948 | 1.4906 | **1.4865** | 1.4784 | 1.4624 | **`-0.0324`** |
| `openai/gpt-6.3-astra` | 1.2704 | 1.2328 | **1.1975** | 1.1327 | 1.0228 | `-0.2476` |
| `openai/gpt-6.2-sol` | 1.1105 | 1.0822 | **1.0558** | 1.0079 | 0.9279 | `-0.1826` |
| **Model Spearman $\rho$ vs. $1.5$** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | — |
| **Model Kendall $\tau$ vs. $1.5$** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | — |
| **30-Run Spearman $\rho$ vs. $1.5$** | **0.9755** | **0.9911** | **1.0000** | **0.9951** | **0.9666** | — |

**Takeaway:** High-fidelity designers (`Fable 5.2`: `-0.0324`, `Neon`: `-0.0634`) are nearly immune to harsher repair penalties, while low-fidelity models (`Astra`: `-0.2476`, `Sol`: `-0.1826`) degrade sharply—dropping below `1.0` (`Sol` at $\lambda=3.0$) or barely above it (`Astra`). Notice that at $\lambda=3.0$, `Fable 5.2` (`1.4624`) nearly catches `Carbon` (`1.4659`), illustrating the precision-vs-compression trade-off without altering the default ranking.

---

## 4. BPE Token-RCR vs. ASCII Byte-RCR (Headline Discovery)

Because LLM APIs bill and process BPE tokens rather than raw ASCII bytes, we evaluated every model's 300 encoded messages (`5 runs x 60 items`) using **four BPE tokenizers** via HuggingFace `tokenizers`:
1. **`Xenova/gpt-4o`** (`o200k_base`, 200,000 vocab; plain English = `4.404 B/tok`, `32.75 tok/item`) — primary frontier BPE reference.
2. **`Qwen/Qwen3.5-9B`** (248,070 vocab; plain English = `4.031 B/tok`, `35.78 tok/item`) — **actual decoder #1 in our panel**.
3. **`mistralai/Ministral-3-8B-Instruct-2512`** (131,072 vocab; plain English = `4.038 B/tok`, `35.72 tok/item`) — **actual decoder #3 in our panel**.
4. **`gpt2`** (50,257 vocab; plain English = `4.418 B/tok`, `32.65 tok/item`) — classic small-vocab BPE reference.

Token-RCR replaces byte counts $(O_i, L_i)$ with token counts $(T_{\text{eng},i}, T_{\text{msg},i})$ using identical chance-corrected fidelity $F'_i$ and $\lambda=1.5$. We define the **BPE Fragmentation Tax** as $(T_{\text{msg}} / T_{\text{eng}}) / (L_{\text{bytes}} / O_{\text{bytes}})$: values $> 1.0\times$ measure how much worse BPE tokenizes the invented language relative to plain English.

### 4.1 Cross-Tokenizer Leaderboard Comparison

| Model | Byte-RCR (Rank) | GPT-4o `o200k` Tok-RCR (Rank) | Qwen3.5-9B Tok-RCR (Rank) | Ministral-8B Tok-RCR (Rank) | GPT-2 Tok-RCR (Rank) | GPT-4o $T_{\text{msg}}/T_{\text{eng}}$ | GPT-4o B/tok | BPE Tax (GPT-4o) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `google/gemini-4-neon` | **1.7381** (#1) | **1.2319** (#1) | **1.2194** (#1) | **1.1885** (#1) | 1.1481 (#3) | 0.7957 | 3.10 | `1.423x` |
| `anthropic/claude-opus-5.5` | 1.6115 (#2) | 1.2248 (#2) | 1.2066 (#3) | 1.1776 (#3) | 1.1806 (#2) | 0.7795 | 3.30 | `1.334x` |
| `google/gemini-4-carbon` | 1.5696 (#3) | **0.9708 (#5)** | **0.9943 (#5)** | **0.9586 (#5)** | **0.9270 (#5)** | **0.9815** | **2.63** | **`1.675x`** |
| `anthropic/claude-fable-5.2` | 1.4865 (#4) | **1.2227** (#3) | **1.2128 (#2)** | **1.1850 (#2)** | **1.1981 (#1)** | 0.8067 | 3.61 | **`1.219x`** |
| `openai/gpt-6.3-astra` | 1.1975 (#5) | 1.0207 (#4) | 1.0074 (#4) | 0.9717 (#4) | 0.9609 (#4) | 0.8385 | 3.63 | `1.214x` |
| `openai/gpt-6.2-sol` | 1.0558 (#6) | 0.8480 (#6) | 0.8560 (#6) | 0.8388 (#6) | 0.8180 (#6) | 1.0450 | 3.41 | `1.289x` |
| **Spearman $\rho$ vs. Byte-RCR** | — | `0.8286` | `0.7143` | `0.7143` | `0.4857` | — | — | — |
| **Kendall $\tau$ vs. Byte-RCR** | — | `0.7333` | `0.6000` | `0.6000` | `0.3333` | — | — | — |

### 4.2 Why Byte Compression Fails to Transfer 1:1 to BPE Tokens

1. **The Pipe-Column Penalty (`Carbon`):** Carbon's 7-column pipe-delimited format (`S1|S2|S3|S4|S5|S6|S7`) emits 5.6–6.0 `|` characters plus dense single-char flags (`>M!~in`, `^T wk`, `||`) per message. While cutting ASCII bytes by `41.4%` (`L/O = 0.586`), BPE shatters every delimiter and glued flag into separate 1–2 byte tokens (`2.63 B/tok` on GPT-4o, `2.38 B/tok` on Ministral-8B), yielding `T_msg / T_eng = 0.958–0.996`—**virtually zero token compression**, so any fidelity loss pushes Token-RCR **below Plain English (`< 1.00`)** on all 4 tokenizers!
2. **The Top-3 Convergence & Fable's Rise:** On ASCII bytes, Neon leads Fable by `+0.2516`. On GPT-4o tokens, the gap collapses by **96%** to `+0.0092` (`1.2319` vs. `1.2227`), and on both decoder-native tokenizers (`Qwen3.5-9B`, `Ministral-3-8B`), **Fable overtakes Opus 5.5 for #2**! Fable's space-separated English keywords (`#this week`, `/because`) preserve whole-word BPE merges (`3.61 B/tok`, `1.219x` tax vs. Neon's `1.423x`), proving that **byte-optimal codebooks are not automatically token-optimal** for current BPE-tokenized LLMs.
3. **Paper Implication:** Reporting **both** ASCII Byte-RCR (tokenizer-agnostic information-theoretic communication channel) and BPE Token-RCR (practical LLM context/billing efficiency) is a major methodological contribution for the paper and directly pre-empts reviewer critiques about ASCII vs. BPE compression.

---

## 5. Pairwise Paired-Bootstrap Significance Tests (All 15 Model Pairs)

Using `n_boot = 10,000` paired-item hierarchical bootstraps (`seed = 42`; resampling the 60 shared items identically for both models and independently resampling each model's 5 runs), **14 of 15 pairs are statistically significant both unadjusted and after Holm-Bonferroni correction (`p_holm < 0.05`)**:

| Model A | Model B | Diff (A − B) | 95% CI | Two-Sided $p$ | Holm $p_{\text{adj}}$ | Verdict |
|---|---|---:|---:|---:|---:|---|
| `gemini-4-neon` | `claude-opus-5.5` | `+0.1266` | `[+0.0466, +0.2029]` | `0.00440` | `0.01320` | **Sig (Holm)** |
| `gemini-4-neon` | `gemini-4-carbon` | `+0.1685` | `[+0.1090, +0.2443]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gemini-4-neon` | `claude-fable-5.2` | `+0.2516` | `[+0.2157, +0.2882]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gemini-4-neon` | `gpt-6.3-astra` | `+0.5407` | `[+0.4618, +0.6204]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gemini-4-neon` | `gpt-6.2-sol` | `+0.6824` | `[+0.5874, +0.7814]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `claude-opus-5.5` | `gemini-4-carbon` | `+0.0419` | `[-0.0470, +0.1399]` | `0.37836` | `0.37836` | **n.s.** |
| `claude-opus-5.5` | `claude-fable-5.2` | `+0.1250` | `[+0.0486, +0.2056]` | `0.00180` | `0.00720` | **Sig (Holm)** |
| `claude-opus-5.5` | `gpt-6.3-astra` | `+0.4140` | `[+0.3121, +0.5225]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `claude-opus-5.5` | `gpt-6.2-sol` | `+0.5557` | `[+0.4370, +0.6759]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gemini-4-carbon` | `claude-fable-5.2` | `+0.0831` | `[+0.0169, +0.1381]` | `0.01960` | `0.03920` | **Sig (Holm)** |
| `gemini-4-carbon` | `gpt-6.3-astra` | `+0.3722` | `[+0.2851, +0.4578]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gemini-4-carbon` | `gpt-6.2-sol` | `+0.5139` | `[+0.4136, +0.6157]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `claude-fable-5.2` | `gpt-6.3-astra` | `+0.2891` | `[+0.2170, +0.3579]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `claude-fable-5.2` | `gpt-6.2-sol` | `+0.4308` | `[+0.3425, +0.5244]` | `0.00020` | `0.00300` | **Sig (Holm)** |
| `gpt-6.3-astra` | `gpt-6.2-sol` | `+0.1417` | `[+0.0541, +0.2330]` | `0.00120` | `0.00600` | **Sig (Holm)** |

**Statistical Tiers:** Even at `N = 60` items, `v0.1.0` cleanly resolves 5 distinct tiers: `{Neon} > {Opus 5.5, Carbon} > {Fable 5.2} > {Astra} > {Sol}`. Scaling to `N = 120` in `v1.0.0` will narrow CIs by ~`1/sqrt(2)` (~`29%`) for tighter separation among mid-pack models.

---

## 6. Variance Decomposition Across Models, Runs/Specs, Items, and Decoders

We decomposed sum-of-squares variance across the complete 4D tensor $Y_{m,r,i,d}$ of single-decoder item-level RCR (`6 models x 5 runs x 60 items x 3 decoders = 5,400` observations; grand mean `1.4148`, total variance `0.11235`):

### 6.1 Global Nested ANOVA (`n = 5,400`)

| Source of Variance | Share of Total SS (%) | Interpretation |
|---|---:|---|
| **Model (`M`)** | **46.21%** | Dominant benchmark signal: clear capability spread across labs |
| **Model $\times$ Item (`M*I`)** | 11.32% | Models struggle on different linguistic features (e.g., Opus on multi-word names, Astra on negations) |
| **Item (`I`)** | 9.94% | Intrinsic item compressibility & complexity variation |
| **Run/Spec within Model (`R(M)`)** | 1.78% | Run-to-run design stochasticity (mostly concentrated in Sol & Carbon) |
| **Model $\times$ Decoder (`M*D`)** | **0.46%** | Negligible family/decoder interaction |
| **Decoder (`D`)** | **0.41%** | Tightly calibrated 3-lab open-weight decoder panel |
| **Residual (higher-order `R*I`, `R*D`, `I*D`)** | 29.89% | Per-run spec bugs interacting with specific items/decoders |

### 6.2 Within-Model ANOVA (`n = 900` per model)

| Model | Mean Single-Dec Item RCR | Total SD | Run/Spec (%) | Item (%) | Decoder (%) | Run $\times$ Item (%) | Residual / Dec-Int (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `google/gemini-4-neon` | 1.6807 | 0.2757 | **0.57%** | 47.30% | 1.07% | 12.12% | 38.95% |
| `anthropic/claude-opus-5.5` | 1.5700 | 0.2901 | 2.50% | 45.93% | 1.53% | 16.44% | 33.59% |
| `google/gemini-4-carbon` | 1.5500 | 0.2601 | 2.98% | 33.14% | 0.78% | **28.00%** | 35.10% |
| `anthropic/claude-fable-5.2` | 1.4698 | **0.1944** | **0.48%** | **61.73%** | **0.43%** | 13.06% | 24.29% |
| `openai/gpt-6.3-astra` | 1.1749 | 0.2169 | 2.69% | 30.63% | 3.59% | 15.89% | **47.20%** |
| `openai/gpt-6.2-sol` | 1.0436 | 0.2233 | **12.06%** | 16.96% | 2.75% | **31.47%** | 36.76% |

**Diagnostic insight:** For reliable designers (`Fable 5.2`, `Neon`), `Run/Spec` variance is `< 0.6%`—variance comes almost entirely from intrinsic item length/complexity (`47–62%`). By contrast, `Carbon` exhibits a massive `Run x Item` spike (`28.0%`) caused by Run 3's relation-specific collapse, `Astra` exhibits the highest `Residual / Decoder-Interaction` (`47.2%`) because its opaque codes confuse individual 8B–9B decoders unpredictably, and `Sol` exhibits a `12.06%` `Run/Spec` main effect from abandoning its codebook in Run 1.

---

## 7. Boilerplate-Only Ceiling vs. True Sub-Fact Compression

How much of `v0.1.0` compression comes merely from stripping English framing/syntax vs. genuinely compressing fact content?

| Stratum | Mean Eng Bytes | Mean Active-Span Bytes | Active-Span Share | Framing Boilerplate Share | Span-Only RCR Ceiling | Minimal Fact + 1B Enum Bytes | Minimal-Fact `L/O` | Minimal-Fact RCR Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (`n=60`)** | 144.23 B | 94.67 B | **65.63%** | **34.37%** | **1.5236** | 82.43 B | **0.5715** | **1.7497** |
| Core (`n=40`) | 141.95 B | 92.67 B | 65.29% | 34.71% | 1.5317 | 79.65 B | 0.5611 | 1.7822 |
| Hidden (`n=20`) | 148.80 B | 98.65 B | 66.30% | 33.70% | 1.5084 | 88.00 B | 0.5914 | 1.6909 |

### Comparing Models Against the Two Floors

| Model | Corpus `L/O` | Ratio vs. Active Spans (`0.6563`) | Ratio vs. Minimal Facts (`0.5715`) | Below Active Spans? | Below Minimal Facts? |
|---|---:|---:|---:|---|---|
| `google/gemini-4-neon` | **0.5591** | `0.8519x` | **`0.9783x`** | Yes | **Yes (only model)** |
| `anthropic/claude-opus-5.5` | 0.5842 | `0.8901x` | `1.0222x` | Yes | No |
| `google/gemini-4-carbon` | 0.5860 | `0.8929x` | `1.0254x` | Yes | No |
| `anthropic/claude-fable-5.2` | 0.6617 | `1.0083x` | `1.1579x` | No | No |
| `openai/gpt-6.3-astra` | 0.6907 | `1.0524x` | `1.2085x` | No | No |
| `openai/gpt-6.2-sol` | 0.8105 | `1.2350x` | `1.4182x` | No | No |

**Two key insights:**
1. **Only `gemini-4-neon` breaches the minimal-fact floor (`0.5591 < 0.5715`)**, doing so via compact date/duration/unit notation (`~1/13`, `~+10d`, `25L`), zero-space sigil boundaries, and concise 1–2 char enum codes while retaining `99.2%` weighted fidelity. `Fable 5.2` (`0.6617`) sits almost exactly at the active-span floor (`1.008x`)—pure syntactic boilerplate removal plus readable English tags.
2. **Explaining the Core-vs-Hidden Gap:** Hidden-domain sentences have a `+0.0303` higher minimal-fact `L/O` (`0.5914` vs. `0.5611`, implied ceiling `1.691` vs. `1.782` = `-0.091` gap) purely because technical domain nouns (`blood serum`, `saline solution`, `chamber temperature`) are longer literal strings than core nouns. Thus, Neon's `1.78` core vs. `1.66` hidden gap (`-0.120`) reflects ~75% intrinsic payload density rather than generalization failure!

---

## 8. Taxonomy of Invented Languages Across All 30 Specs

Inspecting all 30 archived Call 1 specifications reveals **4 distinct language paradigms**, tightly clustered by model family:

| Paradigm | Specs (`n=30`) | Model Breakdown | Mean Byte-RCR (SD) | Mean GPT-4o Tok-RCR | Mean Full-Rec | Mean `L/O` | Mean Examples | Mean Sym Density | Mean R1 `Spec Lift` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Space-Separated Sigil DSL (`sigil_dsl`)** | 10 | Opus 5.5 (5), Fable 5.2 (5) | **1.5490** (0.087) | **1.2238** | **86.67%** | 0.6271 | **5.60** | 0.1009 | +0.5664 |
| **2. Positional Pipe Record (`positional_pipe_record`)** | 6 | Carbon (5), Sol R2 (1) | 1.4927 (0.196) | **0.9412** | 64.44% | **0.6005** | 3.17 | **0.1964** | **+0.5911** |
| **3. Hybrid Core-Pipe + Sigil (`hybrid_pipe_sigil`)** | 9 | Neon (5), Sol R1/3/4/5 (4) | 1.4290 (0.371) | 1.0674 | 73.33% | 0.6906 | 3.44 | 0.1274 | +0.4490 |
| **4. Telegraphic + Micro-Lexicon (`telegraphic_micro_lexicon`)** | 5 | Astra (5) | 1.1975 (0.047) | 1.0207 | **27.00%** | 0.6882 | **2.20** | 0.0754 | +0.5105 |

**Architectural Takeaways:**
- **`Hybrid Core-Pipe + Sigil` is bimodal by execution quality:** Neon's 5 runs average **1.7381 Byte-RCR / 1.2319 GPT-4o Tok-RCR / 88.7% Full-Rec** (`1–2` pipes for the mandatory core + unambiguous single-char sigils `> @ ~ ;` for optional fields that vanish when absent), whereas Sol's 4 hybrid runs average **1.0426 Byte-RCR / 0.8618 GPT-4o Tok-RCR** due to verbose escape hatches, numeric verb lookup tables, and inconsistent encoding compliance.
- **`Space-Separated Sigil DSL` dominates BPE Token-RCR (`1.2238`) and Full-Rec (`86.67%`)** because keeping natural English word order and spaces around open-class nouns preserves BPE tokenization and 8B–9B decoder comprehension.
- **`Positional Pipe Record` (`S1|S2|...|S7`) is a BPE trap:** It achieves the lowest raw byte ratio (`0.6005`) but the **worst BPE Token-RCR (`0.9412`)** of any paradigm, plus high variance (`SD = 0.196`) when a column rule breaks.
- **`Telegraphic + Micro-Lexicon` has the worst learnability (`27.0%` Full-Rec):** Single-letter verb lookup tables + punctuation-only TAM markers create high `Spec Lift` (`+0.5105`) without being decodable by 8B–9B readers.

---

## 9. Spec Structural Metrics & Correlations (`n = 30`)

| Spec Metric | Byte-RCR ($r$ / $\rho$) | GPT-4o Tok-RCR ($r$ / $\rho$) | Full-Rec ($r$ / $\rho$) | Raw `L/O` ($r$ / $\rho$) | Model `pass^5` ($r$ / $\rho$) | R1 `Spec Lift` ($n=6$, $r$) |
|---|---:|---:|---:|---:|---:|---:|
| **`example_count`** | **`+0.718`** ($p=10^{-5}$) / `+0.707` | **`+0.753`** ($p<10^{-5}$) / `+0.738` | **`+0.597`** ($p=.0005$) / `+0.591` | **`-0.583`** ($p=.0007$) / `-0.602` | **`+0.721`** ($p=10^{-5}$) / `+0.754` | `+0.678` |
| **`symbol_density`** | **`+0.590`** ($p=.0006$) / `+0.675` | **`-0.018`** ($p=.923$) / `+0.193` | `+0.319` / `+0.411` | **`-0.555`** ($p=.001$) / `-0.722` | `-0.051` / `+0.432` | `+0.390` |
| **`mean_pipes_per_msg`** | `+0.021` / `+0.047` | **`-0.585`** ($p=.0007$) / `-0.485` | `-0.098` / `+0.026` | `-0.155` / `-0.179` | **`-0.446`** ($p=.014$) / `-0.067` | `+0.263` |
| **`avg_line_len`** | **`-0.386`** ($p=.035$) / `-0.391` | **`-0.580`** ($p=.0008$) / `-0.476` | `-0.143` / `+0.061` | **`+0.372`** ($p=.043$) / `+0.288` | `-0.214` / `+0.058` | `-0.750` |
| `spec_chars` | `-0.114` / `-0.147` | `-0.395` ($p=.031$) / `-0.377` | `-0.064` / `-0.123` | `+0.096` / `+0.144` | `-0.320` / `-0.310` | `+0.201` |
| `spec_lines` | `+0.177` / `+0.197` | `+0.338` / `+0.305` | `+0.088` / `-0.041` | `-0.236` / `-0.150` | `+0.098` / `+0.023` | `+0.701` |

**Three striking structural laws:**
1. **Few-shot examples inside the spec are king:** Across all 30 specs, `example_count` (ranging from `1–2` for Sol/Astra to `5–8` for Neon/Fable/Opus) is the strongest positive correlate of *every* performance metric (`r = +0.718` Byte-RCR, `r = +0.753` Token-RCR, `r = +0.721` `pass^5`).
2. **The Byte-vs-Token sign flip on punctuation:** `symbol_density` strongly predicts Byte-RCR (`r = +0.590, p = 0.0006`) but has **zero correlation with BPE Token-RCR (`r = -0.018, p = 0.923`)**, while `mean_pipes_per_msg` is neutral on bytes (`r = +0.021`) but **strongly negative on BPE Token-RCR (`r = -0.585, p = 0.0007`)**.
3. **Dense wall-of-text specs hurt decoders:** Higher `avg_line_len` (fewer newlines, denser paragraphs, e.g., Carbon R3's 22-line spec at `133.2 chars/line`) significantly hurts both Byte-RCR (`r = -0.386, p = 0.035`) and Token-RCR (`r = -0.580, p = 0.0008`).

---

## 10. Concrete Root-Cause Case Studies

### Case Study 1: `anthropic/claude-opus-5.5` — The Underscore Delimiter Bug (Correcting Prior Hypothesis)
- **Observed pattern:** `recipient` accuracy swung wildly across runs: `R1 = 76.3%`, `R2 = 100.0%`, `R3 = 81.6%`, `R4 = 100.0%`, `R5 = 60.5%`, dragging Opus's mean from its Run 2 peak (`1.7509`, tied with Neon) down to `1.6115`.
- **Prior hypothesis (`AUDIT-AND-ERROR-ANALYSIS.md`):** Suspected `recipient`/`location` confusion.
- **Verified root cause:** **Zero (`0 / 31`) recipient misses leaked into `location`**, and **zero (`0 / 31`) were predicted `null`**. Instead, **100% of recipient errors (`9/9` in R1, `7/7` in R3, `15/15` in R5) and `6/7` actor errors (`1/1` in R1, `5/5` in R5) were unexpanded underscores in multi-word names!**
  - `[RETIRED-v0.1.0-CASE-STUDY]` In **Runs 1 & 3**, Opus used spaces as field delimiters and added an underscore-joining rule (`_ joins words (Harbor_Desk = Harbor Desk)` / `"_" = space`), which 8B–9B decoders routinely copied verbatim as `"Harbor_Desk"`.
  - `[RETIRED-v0.1.0-CASE-STUDY]` In **Run 5**, Opus used underscores in its examples (`>Harbor_Desk`, `@New_York`) while **forgetting to state the `_ = space` decoding rule anywhere in the spec**—causing `15/38` recipient errors and `5/60` actor errors (literally 100% of Run 5's errors; 0 errors on any other slot!).
  - `[RETIRED-v0.1.0-CASE-STUDY]` In **Runs 2 & 4**, Opus kept natural spaces inside names (`>Harbor Desk@Lyon` / `Multi-word names stay normal words; boundaries are > < @ # /`), achieving **100.0% `recipient` and 100.0% `actor`** in both runs.

### Case Study 2: `google/gemini-4-carbon` — The Run 3 `relation` Cliff (`35.0%`)
- **Observed pattern:** Carbon's Run 3 achieved its highest compression (`L/O = 0.525`) yet collapsed to `20.0%` Full-Rec and `35.0%` `relation` accuracy (vs. `96.7%` Full-Rec in Run 4), crushing `pass^5` to `8.3%`.
- **Verified root cause:** Carbon's encoder was **100% spec-compliant** (`12/12` each of `B`, `I`, `A`, `<`, `>`). The failure was **100% decoder-side**, caused by two compounding spec defects in Run 3's dense 22-line spec:
  1. `[RETIRED-v0.1.0-CASE-STUDY]` **Zero delimiter between 1-char relation code and subject:** `S7 Clause (opt): [Rel][Subj]:[!][verb][Rest]` produced glued tokens like `Bcoastal ferry:delay`, `Acore ~tp:rise>85C`, and `Iline ~ps:drop<102kpa`.
  2. `[RETIRED-v0.1.0-CASE-STUDY]` **5-way overloading of `<` and `>`** within the same 22-line spec: S2 tense (`<` past / `>` future), S4 recipient (`<Name` from / `>Name` to), S6 time (`<X` ago / `>X` in), S7 relation (`<` before / `>` after), and S7 threshold (`<[V]` below / `>[V]` above).
- **Exact failure distribution:** `because` (`B`) = `12/12`, `if` (`I`) = `8/12`, `although` (`A`) = `1/12`, `before` (`<`) = `0/12`, `after` (`>`) = `0/12`. On **30 of 39 wrong items**, the decoder majority simply defaulted to `"because"`. In Run 4 (`96.7%` Full-Rec), Carbon switched to 2-letter mnemonics with an explicit colon delimiter (`bc:`, `if:`, `al:`, `bf:`, `af:`), fixing the cliff completely.

### Case Study 3: `openai/gpt-6.3-astra` — High `Spec Lift` (`+0.510`) Yet `27.0%` Full-Rec
- **Observed pattern:** Astra's codes are genuinely opaque without the spec (`nospec_rcr = 0.723` -> `Spec Lift = +0.510`), yet it achieves the lowest Full-Rec (`27.0%`) and `pass^5` (`3.3%`) of all 6 models, landing below the 3-line English shorthand baseline (`1.240`).
- **Verified root cause:** `[RETIRED-v0.1.0-CASE-STUDY]` Astra's `"Telegraphic English"` specs glue **four distinct slots into a single space-free token** (`Felix=-b150 canvas tent`, where `=` is present tense, `-` is negated, `b` is a 1-letter verb code for `buy`, and `150` is quantity), glue 1-letter clause relations onto subjects (`;bcoastal ferry`, `;imain battery` in R1–R4), and provide only **2.2 examples/spec** (vs. `4.8–6.2` for Neon/Fable/Opus).
- **Slot impact (5-run mean):** Small 8B–9B decoders broke on `relation` (`71.3%`), `negated` (`78.3%`), `location` (`83.9%`), `action` (`88.0%`), `sub_value` (`88.0%`), and `time_val` (`88.7%`). Notably, in Run 5—the only run where Astra inserted a space after the relation code (`;a main battery leaked`) and gave 3 examples—Full-Rec jumped to `41.7%` (4.2x higher than Run 2's `10.0%`).

### Case Study 4: `openai/gpt-6.2-sol` — The `+0.053` `Spec Lift` & Escape-Hatch Abuse
- **Observed pattern:** Sol recorded near-zero `Spec Lift` (`+0.0535`) and the highest `L/O` (`0.8114`), with Run 1 alone at `L/O = 0.9675` and `Full-Rec = 83.3%`, while Runs 2–5 dropped to `23.3%–71.7%` Full-Rec.
- **Verified root cause:** `[RETIRED-v0.1.0-CASE-STUDY]` Sol did *not* fail to design a codebook in Run 1—it designed a full hybrid format (`subject|flagsVerb rest>to<from&for@place#time`), **and added an escape-hatch rule at the bottom**: `"A line starting with : is literal English; remove just that colon. Use this for anything the grammar cannot represent faithfully"`. During Call 2 Encode, **Sol pulled its own `:` escape hatch on 49 of 60 items (81.7%)**, encoding only 11 items (`4/40` core, `7/20` hidden) in its actual codebook! Because `Spec Lift` is evaluated on Run 1, those 49 near-English items decoded cleanly without the spec (`nospec_rcr = 0.9433`), yielding `Spec Lift = +0.0535`. Additionally, Sol required Call 3 surgical repair on `4/5` runs and still left 1 `None`/invalid message in Run 2.

### Case Study 5: `anthropic/claude-fable-5.2` — The Reliability & Token-Efficiency Champion
- **Observed pattern:** Fable 5.2 achieved the highest Full-Rec (`93.3%`), highest `pass^5` (`80.0%`), lowest run-to-run SD (`0.020`), **12 of 16 slots at 100.0% across all 300 item-runs**, and jumped from #4 on Byte-RCR to **#2 on both decoder-native BPE tokenizers** (`Qwen3.5-9B`, `Ministral-3-8B`) and **#1 on `GPT-2`**.
- **Verified root cause:** `[RETIRED-v0.1.0-CASE-STUDY]` Fable consistently chose **human- and BPE-legible explicit syntax** over aggressive byte packing: natural spaces inside multi-word names (`>Harbor Desk`), fixed 3-character positional TAM tags (`-Nf`, `+Fq`, `-Fm`) with zero sigil overloading, explicit English keywords for time/relations (`#this week`, `/because`, `/although`), and `5.0` clean examples/spec. Its sole minor weakness (`negated = 95.3%`) accounts for nearly all of its remaining misses (`6.7%` non-full-recovery).

---

## 11. Actionable Implications for `v1.0.0` & Paper Narrative

1. **Report Dual Compression Metrics (`Byte-RCR` + `BPE Token-RCR`):** Include `o200k_base` and decoder-native `Qwen3.5-9B` / `Ministral-3-8B` Token-RCR as a core paper table/figure. The Carbon collapse (`#3 -> #5`, `< 1.00`) and Fable rise (`#4 -> #2`) are immediately compelling findings for ML/NLP reviewers.
2. **Evaluate `Spec Lift` on Multiple Runs (or Report Run-1 Escape-Hatch Diagnostics):** Sol's Run 1 escape-hatch abuse shows why measuring `Spec Lift` on all 5 runs (only `+$1.90–$2.53` total in `v1.0.0`) prevents single-run escape-hatch anomalies from distorting a model's mean `Spec Lift`.
3. **Include the Boilerplate Floor (`1.524`) & Minimal-Fact Floor (`1.750`) as Reference Lines:** Plotting both reference lines on the leaderboard figure visually distinguishes pure syntactic stripping (`Fable`) from sub-fact compression (`Neon`) and explains the structural core-vs-hidden domain gap.
4. **Update the Opus 5.5 Qualitative Narrative:** Replace the earlier preliminary "`recipient`/`location` confusion" note with the verified **underscore-joining delimiter bug (`31/31` recipient misses)**—a crisp, generalizable lesson about designing machine-readable languages for small open-weight decoders.

# Codebook Relay v1.0.0 — Comprehensive Quantitative Deep-Dive

**Scope:** 15 frontier/open-weight models × 5 independent runs (75 runs total; 66 valid completed, 7 invalid specs, 3 truncated encodings), 100 private test items (50 Core / 30 Hidden-Domain / 20 Naturalistic), 3-family Primary Panel (8B–9B/26B-A4B) + 3-family Secondary Panel (24B–35B), Design K 1,000-char spec-cap ablation (4 labs), and Blind Expert Reference.
**Total 15-model sweep spend:** `$12.1416` (plus `$0.0901` for Blind Expert Reference).

## 1. Complete 15-Model Leaderboard & Baselines (v1.0.0)

| Rank | Model | RCR [95% CI] | RCR_valid | Worst | pass^5 | Full-Rec | L/O | Spec Lift | Core / Hid / Nat | LOFO | Inv/Tr | Cost ($) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| — | **Expert Ref (blind)** | **1.481** [1.449, 1.516] | 1.481 | 1.481 | 92.0% | 92.0% | 0.68 | +0.573 | 1.47 / 1.55 / 1.42 | — | 0/0 | 0.0901 |
| 1 | `google/gemini-4-neon` | **1.481** [1.411, 1.551] | 1.481 | 1.386 | 8.0% | 60.4% | 0.62 | +0.675 | 1.49 / 1.59 / 1.33 | 1.256 | 0/0 | 3.0361 |
| 2 | `qwen/qwen4-max` | **1.333** [1.271, 1.389] | 1.333 | 1.234 | 7.0% | 55.2% | 0.69 | +0.459 | 1.35 / 1.43 / 1.19 | 1.169 | 0/0 | 0.5494 |
| 3 | `anthropic/claude-haiku-5.5` | **1.309** [1.238, 1.372] | 1.309 | 1.186 | 16.0% | 68.6% | 0.72 | +0.417 | 1.32 / 1.35 / 1.22 | — | 0/0 | 0.0894 |
| 4 | `openai/gpt-6.3-astra` | **1.249** [1.185, 1.307] | 1.249 | 1.175 | 6.0% | 40.0% | 0.68 | +0.618 | 1.22 / 1.25 / 1.31 | — | 0/0 | 1.3218 |
| 5 | `google/gemma-4-31b-it` | **1.246** [1.128, 1.366] | 1.246 | 1.091 | 3.0% | 40.2% | 0.71 | +0.400 | 1.25 / 1.29 / 1.17 | 1.133 | 0/0 | 0.0782 |
| 6 | `anthropic/claude-sonnet-5.5` | **1.219** [1.033, 1.347] | 1.219 | 0.849 | 0.0% | 35.4% | 0.67 | +0.354 | 1.24 / 1.25 / 1.14 | — | 0/0 | 0.6209 |
| 7 | `anthropic/claude-opus-5.5` | **1.195** [1.145, 1.249] | 1.195 | 1.153 | 11.0% | 36.8% | 0.67 | +0.459 | 1.20 / 1.32 / 1.04 | — | 0/0 | 2.1929 |
| 8 | `openai/gpt-6.2-sol` | **1.102** [1.035, 1.182] | 1.102 | 1.015 | 1.0% | 41.6% | 0.82 | +0.296 | 1.08 / 1.12 / 1.12 | — | 0/0 | 0.4624 |
| 9 | `mistralai/mistral-large-4-0` | **0.971** [0.610, 1.343] | 1.114 (4/5) | 0.400 | 0.0% | 23.6% | 0.50 | +0.286 | 0.96 / 1.03 / 0.92 | 0.831 | 0/1 | 0.7495 |
| 10 | `openai/gpt-6-luna` | **0.937** [0.732, 1.120] | 0.937 | 0.576 | 0.0% | 28.8% | 0.84 | +0.011 | 0.94 / 0.98 / 0.87 | — | 0/0 | 0.0274 |
| 11 | `x-ai/grok-4.7` | **0.913** [0.555, 1.270] | 1.256 (3/5) | 0.400 | 0.0% | 46.2% | 0.46 | +0.214 | 0.91 / 0.96 / 0.86 | — | 2/0 | 1.6492 |
| 12 | `meta-llama/llama-4-maverick` | **0.884** [0.708, 1.069] | 0.884 | 0.626 | 0.0% | 21.8% | 0.54 | +0.069 | 0.86 / 0.93 / 0.87 | — | 0/0 | 0.0416 |
| 13 | `z-ai/glm-5.4` | **0.845** [0.696, 1.107] | 0.845 | 0.688 | 0.0% | 16.2% | 0.76 | +0.192 | 0.84 / 0.91 / 0.78 | — | 0/0 | 0.3924 |
| 14 | `google/gemini-3.8-flash` | **0.716** [0.400, 1.068] | 1.190 (2/5) | 0.400 | 0.0% | 33.4% | 0.33 | +0.080 | 0.72 / 0.73 / 0.70 | 0.704 | 3/0 | 0.3585 |
| 15 | `deepseek/deepseek-v4-pro` | **0.647** [0.400, 0.936] | 1.017 (2/5) | 0.400 | 0.0% | 12.0% | 0.25 | +0.086 | 0.65 / 0.63 / 0.67 | — | 2/2 | 0.5721 |

**Deterministic Baselines (Primary Panel):** Plain English `0.996` (Full-Rec `92%`), Boilerplate-Stripped `1.079` (`91%`), 3-Line Shorthand `1.241` (`43%`, Spec Lift `+0.418`), Vowel-Drop `0.788`, Empty `0.667`, Zlib+Base64 `0.378`.

## 2. Symmetric 3-Lab LOFO Bias Audit (Primary & Secondary Panels)

| Panel | Lab | Designer Model | Full RCR | LOFO RCR | Own-Fam Dec | Non-Fam Mean | Raw Δ (Own−Other) | Centered Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Panel 1 (8B–9B) | google | Gemini 4 Neon | 1.481 | 1.256 | 1.368 | 1.384 | -0.017 | -0.055 |
| Panel 1 (8B–9B) | google | Gemma 4 31B | 1.246 | 1.133 | 1.236 | 1.205 | +0.031 | -0.007 |
| Panel 1 (8B–9B) | google | Gemini 3.8 Flash | 0.716 | 0.704 | 0.716 | 0.714 | +0.002 | -0.036 |
| Panel 1 (8B–9B) | qwen | Qwen4-Max | 1.333 | 1.169 | 1.227 | 1.274 | -0.047 | -0.033 |
| Panel 1 (8B–9B) | mistral | Mistral Large 4 | 0.971 | 0.831 | 0.925 | 0.937 | -0.012 | +0.013 |
| Panel 2 (24B–35B) | google | Gemini 4 Neon | 1.553 | 1.294 | 1.557 | 1.419 | +0.138 | +0.040 |
| Panel 2 (24B–35B) | google | Gemma 4 31B | 1.272 | 1.169 | 1.288 | 1.236 | +0.052 | -0.046 |
| Panel 2 (24B–35B) | google | Gemini 3.8 Flash | 0.720 | 0.686 | 0.719 | 0.705 | +0.014 | -0.084 |
| Panel 2 (24B–35B) | qwen | Qwen4-Max | 1.378 | 1.253 | 1.345 | 1.334 | +0.010 | +0.017 |
| Panel 2 (24B–35B) | mistral | Mistral Large 4 | 1.151 | 1.006 | 1.086 | 1.121 | -0.035 | +0.056 |

## 3. BPE Symbol Tax Across All 15 Models (+ Expert Ref)

| Tokenizer | Vocab | Eng B/tok | Spearman ρ (vs Byte) | Kendall τ | Mean Δ RCR (Tok−Byte) | Mean BPE Tax Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-9B` | 248,070 | 3.94 | 0.9000 | 0.7714 | -0.273 | 1.486x |
| `mistralai/Ministral-3-8B-Instruct-2512` | 131,072 | 3.92 | 0.8964 | 0.7524 | -0.291 | 1.538x |
| `Xenova/gpt-4o` | 200,000 | 4.26 | 0.9000 | 0.7714 | -0.273 | 1.493x |
| `gpt2` | 50,257 | 4.20 | 0.8964 | 0.7524 | -0.312 | 1.614x |

## 4. Within-Family Scaling & Curse-of-Knowledge Reversal (Panel 1 → Panel 2)

**Panel 1 vs Panel 2 rank correlation (15 models):** Spearman `ρ = 0.9107`, Kendall `τ = 0.7905`; mean RCR gain `+0.091`, mean Full-Rec gain `+19.9 pp`.

| P2 Rank | Model | P1 Rank | P1 RCR | P2 RCR | Δ RCR | P1 Full-Rec | P2 Full-Rec | Δ Full-Rec |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Gemini 4 Neon | 1 | 1.481 | **1.553** | +0.072 | 60.4% | 82.6% | +22.2 pp |
| 2 | Claude Opus 5.5 | 7 | 1.195 | **1.390** | +0.195 | 36.8% | 73.6% | +36.8 pp |
| 3 | Qwen4-Max | 2 | 1.333 | **1.378** | +0.046 | 55.2% | 73.8% | +18.6 pp |
| 4 | Claude Haiku 5.5 | 3 | 1.309 | **1.353** | +0.044 | 68.6% | 81.4% | +12.8 pp |
| 5 | Claude Sonnet 5.5 | 6 | 1.219 | **1.349** | +0.130 | 35.4% | 59.4% | +24.0 pp |
| 6 | GPT-6.3 Astra | 4 | 1.249 | **1.345** | +0.096 | 40.0% | 68.6% | +28.6 pp |
| 7 | Gemma 4 31B | 5 | 1.246 | **1.272** | +0.026 | 40.2% | 45.4% | +5.2 pp |
| 8 | GPT-6.2 Sol | 8 | 1.102 | **1.172** | +0.070 | 41.6% | 82.4% | +40.8 pp |
| 9 | Mistral Large 4 | 9 | 0.971 | **1.151** | +0.180 | 23.6% | 50.6% | +27.0 pp |
| 10 | GLM-5.4 | 13 | 0.845 | **1.091** | +0.246 | 16.2% | 56.8% | +40.6 pp |
| 11 | GPT-6 Luna | 10 | 0.937 | **1.052** | +0.116 | 28.8% | 47.8% | +19.0 pp |
| 12 | Grok 4.7 | 11 | 0.913 | **0.943** | +0.030 | 46.2% | 56.6% | +10.4 pp |
| 13 | Llama 4 Maverick | 12 | 0.884 | **0.898** | +0.014 | 21.8% | 22.4% | +0.6 pp |
| 14 | DeepSeek V4 Pro | 15 | 0.647 | **0.740** | +0.093 | 12.0% | 22.0% | +10.0 pp |
| 15 | Gemini 3.8 Flash | 14 | 0.716 | **0.720** | +0.004 | 33.4% | 35.6% | +2.2 pp |

## 5. Statistical Rigor: Lambda Sensitivity, 4D Nested ANOVA, Pairwise Bootstrap & Shared-Failure Audit

- **λ Sensitivity (`1.0–3.0` vs `1.5`):** Spearman `ρ` ranges `[0.9821, 1.0000]`, Kendall `τ` ranges `[0.9238, 1.0000]`.
- **Global Nested 4D ANOVA (`N = 22,500`):** Model `35.09%`, Run(Model) `36.82%`, Item `4.40%`, Decoder `0.19%`, Model×Item `6.29%`, Model×Decoder `0.42%`, Residual `16.78%`.
- **105-Pair Paired-Item Hierarchical Bootstrap (`B = 10,000`):** `56/105` pairs significant at unadjusted `α = 0.05`; `28/105` significant after Holm-Bonferroni correction.
- **Frozen v1.0.0 Shared-Failure Audit (`66` valid runs, `1441` active item-slot pairs):** `0` pairs (`0.00%`) fail on `≥ 50%` of valid runs across `0` unique items (`0` fail on `≥ 75%`). Slot breakdown (`≥ 50%`): `{}`; Stratum breakdown: `{}`.

## 6. 75-Spec Structural Taxonomy & Feature Correlations

| Paradigm | Runs | Mean RCR | SD | Mean Full-Rec | Mean L/O | Mean Spec Lift | Mean Δ(P2−P1) | Mean Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_pipe_sigil` | 16 | **1.349** | 0.149 | 55.7% | 0.68 | +0.496 | +0.093 | 2733 |
| `positional_pipe_record` | 22 | **1.183** | 0.218 | 47.4% | 0.72 | +0.303 | +0.077 | 2318 |
| `sigil_dsl` | 18 | **1.108** | 0.208 | 33.4% | 0.69 | +0.394 | +0.116 | 2421 |
| `tagged_kv` | 5 | **0.973** | 0.239 | 30.8% | 0.81 | +0.223 | +0.110 | 2421 |
| `telegraphic_freeform` | 5 | **0.845** | 0.223 | 18.6% | 0.61 | +0.053 | +0.094 | 1381 |
| `truncated_encoding` | 2 | **0.400** | 0.000 | 0.0% | 0.00 | +0.000 | +0.137 | 2668 |
| `invalid_spec` | 7 | **0.400** | 0.000 | 0.0% | 0.00 | +0.000 | +0.037 | 2718 |

## 7. Design K: 3,000 vs 1,000-Char Spec-Cap Ablation (4 Labs)

| Model | 3k RCR | 1k RCR | Δ RCR | 3k Full-Rec | 1k Full-Rec | Δ Full-Rec | 1k Spec Chars |
|---|---:|---:|---:|---:|---:|---:|---:|
| Claude Haiku 5.5 | 1.309 | 1.242 | -0.066 | 68.6% | 57.7% | -10.9 pp | 948 |
| Qwen4-Max | 1.333 | 1.223 | -0.110 | 55.2% | 30.0% | -25.2 pp | 948 |
| GPT-6.3 Astra | 1.249 | 1.110 | -0.139 | 40.0% | 22.0% | -18.0 pp | 936 |
| Gemini 4 Neon | 1.481 | 1.421 | -0.059 | 60.4% | 57.3% | -3.1 pp | 953 |


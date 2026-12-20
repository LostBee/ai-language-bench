# AI Language Bench (`Codebook Relay`)

An AI benchmark measuring whether a model can **invent a compact written language in one shot**—and write a short rulebook (`<= 3,000` ASCII chars) so clear that **three smaller, unrelated open-weight LLMs** can learn it from the spec alone and recover the exact atomic facts of unseen sentences.

Grading is **100% deterministic pure Python** (no LLM judge), scored by hardened **Repair-adjusted Compression Ratio (RCR, `λ = 1.5`)** with per-fact byte penalties and unclamped analytical per-fact chance correction.

## Frozen `v1.0.0` Leaderboard (15 Models Across 9 Labs × 5 Independent Runs)

All 15 models were evaluated at uniform `reasoning.effort="medium"`, `max_tokens=65536`, `timeout_s=600s` on the frozen 100-item `v1.0.0` test set (`50` core + `30` hidden-domain across 5 unseen technical domains + `20` hand-authored naturalistic dispatches; pre-run SHA-256 commitment in [data/public/commitment_v1.0.0.json](data/public/commitment_v1.0.0.json)). Runs violating the `3,000`-char spec cap or truncating during encoding receive the hard invalid floor (`0.400`); `RCR_valid` reports valid-run means where applicable. See [results/v1.0.0/LEADERBOARD.md](results/v1.0.0/LEADERBOARD.md) and [paper/analysis/v1_deep_dive.md](paper/analysis/v1_deep_dive.md) for the full Panel 2, Design K, BPE Symbol Tax, and 3-lab LOFO audits.

| Rank | Model | RCR (95% CI) | `RCR_valid` | Worst Run | `pass^5` | Full-Rec | `Spec Lift` | Raw `L/O` | Core / Hid / Nat | Model Cost (5 runs) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| — | *Blind Expert Reference (`CRC-1`, 1 run)* | ***1.481*** `[1.449, 1.516]` | *1.481* | *1.481* | *92.0%* | *92.0%* | *+0.573* | *0.68* | *1.47 / 1.55 / 1.42* | *$0.09* |
| 1 | `google/gemini-4-neon` | **1.481** `[1.411, 1.551]` | 1.481 | 1.386 | 8.0% | 60.4% | +0.675 | 0.62 | 1.49 / 1.59 / 1.33 | $3.04 |
| 2 | `qwen/qwen4-max` | **1.333** `[1.271, 1.389]` | 1.333 | 1.234 | 7.0% | 55.2% | +0.459 | 0.69 | 1.35 / 1.43 / 1.19 | $0.55 |
| 3 | `anthropic/claude-haiku-5.5` | **1.309** `[1.238, 1.372]` | 1.309 | 1.186 | **16.0%** | **68.6%** | +0.417 | 0.72 | 1.32 / 1.35 / 1.22 | $0.09 |
| 4 | `openai/gpt-6.3-astra` | **1.249** `[1.185, 1.307]` | 1.249 | 1.175 | 6.0% | 40.0% | +0.618 | 0.68 | 1.22 / 1.25 / 1.31 | $1.32 |
| 5 | `google/gemma-4-31b-it` | **1.246** `[1.128, 1.366]` | 1.246 | 1.091 | 3.0% | 40.2% | +0.400 | 0.71 | 1.25 / 1.29 / 1.17 | $0.08 |
| — | *3-line English shorthand baseline* | *1.241* | — | — | — | *43.0%* | *+0.418* | *0.73* | — | — |
| 6 | `anthropic/claude-sonnet-5.5` | **1.219** `[1.033, 1.347]` | 1.219 | 0.849 | 0.0% | 35.4% | +0.354 | 0.67 | 1.24 / 1.25 / 1.14 | $0.62 |
| 7 | `anthropic/claude-opus-5.5` | **1.195** `[1.145, 1.249]` | 1.195 | 1.153 | 11.0% | 36.8% | +0.459 | 0.67 | 1.20 / 1.32 / 1.04 | $2.19 |
| 8 | `openai/gpt-6.2-sol` | **1.102** `[1.035, 1.182]` | 1.102 | 1.015 | 1.0% | 41.6% | +0.296 | 0.82 | 1.08 / 1.12 / 1.12 | $0.46 |
| — | *Boilerplate-stripped English baseline* | *1.079* | — | — | — | *91.0%* | — | *0.93* | — | — |
| — | *Plain English / Empty anchors* | *0.996 / 0.667* | — | — | — | *92.0% / 0%* | — | *1.00 / 0.00* | — | — |
| 9 | `mistralai/mistral-large-4-0` | **0.971** `[0.610, 1.343]` | 1.114 (4/5) | 0.400 | 0.0% | 23.6% | +0.286 | 0.50 | 0.96 / 1.03 / 0.92 | $0.75 |
| 10 | `openai/gpt-6-luna` | **0.937** `[0.732, 1.120]` | 0.937 | 0.576 | 0.0% | 28.8% | +0.011 | 0.84 | 0.94 / 0.98 / 0.87 | $0.03 |
| 11 | `x-ai/grok-4.7` | **0.913** `[0.555, 1.270]` | 1.256 (3/5) | 0.400 | 0.0% | 46.2% | +0.214 | 0.46 | 0.91 / 0.96 / 0.86 | $1.65 |
| 12 | `meta-llama/llama-4-maverick` | **0.884** `[0.708, 1.069]` | 0.884 | 0.626 | 0.0% | 21.8% | +0.069 | 0.54 | 0.86 / 0.93 / 0.87 | $0.04 |
| 13 | `z-ai/glm-5.4` | **0.845** `[0.696, 1.107]` | 0.845 | 0.688 | 0.0% | 16.2% | +0.192 | 0.76 | 0.84 / 0.91 / 0.78 | $0.39 |
| 14 | `google/gemini-3.8-flash` | **0.716** `[0.400, 1.068]` | 1.190 (2/5) | 0.400 | 0.0% | 33.4% | +0.080 | 0.33 | 0.72 / 0.73 / 0.70 | $0.36 |
| 15 | `deepseek/deepseek-v4-pro` | **0.647** `[0.400, 0.936]` | 1.017 (2/5) | 0.400 | 0.0% | 12.0% | +0.086 | 0.25 | 0.65 / 0.63 / 0.67 | $0.57 |

### Why `v1.0.0` Scores Differ From the Retired `v0.1.0` Pilot

The retired 6-model, 60-item `v0.1.0` pilot leaderboard remains archived in [results/v0.1.0/LEADERBOARD.md](results/v0.1.0/LEADERBOARD.md) and [results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md](results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md) (with its commitment hash in [data/public/commitment_v0.1.0.json](data/public/commitment_v0.1.0.json)). Scores are **not directly comparable across versions** because `v1.0.0` hardens the benchmark along four axes:

1. **Less compressible boilerplate:** `v1.0.0` replaces the 6 formulaic `v0.1.0` framing templates with **18 diverse active, journalistic, zero-boilerplate, and passive-voice templates** (`boilerplate_stripped` scores only `1.079`, `L/O = 0.93`).
2. **Decoupled, balanced priors:** `v1.0.0` decouples `modality` from `tense` (`25/25/25/25` vs. `67%` factual in `v0.1.0`), balances `relation` (`20×5`), and applies the updated `SLOT_P_MAX_V1` chance bounds—eliminating easy default-slot savings.
3. **20 naturalistic non-template holdouts:** `v1.0.0` expands from 60 items (`40` core + `20` hidden) to **100 items** (`50` core + `30` hidden + `20` hand-authored naturalistic dispatches), where every top model scores lower than on templated sentences.
4. **All-5-run `Spec Lift` & pre-frozen normalizer:** `v1.0.0` computes `Spec Lift` across all 5 runs (closing the Run-1-only escape-hatch artifact from `v0.1.0`) and freezes the hardened deterministic normalizer prior to evaluation (`0 / 1,441` shared failures `≥ 50%`).

## Contamination & Public / Private Split

To prevent benchmark contamination while keeping every rule, prompt, and scoring formula 100% auditable:

- **Public in this repository:**
  - Complete benchmark engine, prompts, deterministic normalizer, RCR scorer, offline analytics, and unit/integration tests (`ai_language_bench/`, `tests/`).
  - Public synthetic demo pools in `ai_language_bench/generator.py` so anyone can run tests and dry runs locally out of the box.
  - Public dev examples shown in Call 1 ([data/public/dev_v1.0.0.json](data/public/dev_v1.0.0.json), retired [data/public/dev_v0.1.0.json](data/public/dev_v0.1.0.json)).
  - Pre-run SHA-256 commitment hashes ([data/public/commitment_v1.0.0.json](data/public/commitment_v1.0.0.json), retired [data/public/commitment_v0.1.0.json](data/public/commitment_v0.1.0.json)) proving each private test set was frozen before any model ran.
  - Sanitized aggregate results, baselines, ceiling validation, ablations, and paper source (`results/v1.0.0/`, `results/v0.1.0/`, `paper/`).
- **Strictly held out (gitignored in `data/private/`):**
  - Active-version private test sentences (`test_v1.0.0.json`), private value pools, private generator seeds, raw live-version encoded messages (`runs/`), and API response caches (`.cache/`).

## Locked Open-Weight Decoder Panel (`v1.0.0` Primary)

1. `qwen/qwen3.5-9b` (`Qwen/Qwen3.5-9B`, `reasoning.effort="none"`)
2. `google/gemma-4-26b-a4b-it` (`google/gemma-4-26b-a4b-it`, `reasoning.effort="none"`)
3. `mistralai/ministral-8b-2512` (`mistralai/Ministral-3-8B-Instruct-2512`)

Every decoder is open-weight and runnable locally via Ollama / `vLLM` using `--panel-base-url`. Secondary 24B–35B panel transfer results (`Qwen4-35B-A3B`, `Gemma-4-31B-IT`, `Mistral-Small-3.2-24B`) are archived in [paper/ablations/secondary_panel_v1.json](paper/ablations/secondary_panel_v1.json).

## CLI Quickstart (`python -m ai_language_bench`)

```bash
# 1. Generate a local synthetic v1.0.0 split (pass --pools/--naturalistic for private splits)
python -m ai_language_bench --version 1.0.0 generate --test-count 100 --hidden-count 30 --naturalistic-count 20 --anchor-count 25 --dev-count 20

# 2. Run Plain-English & Paraphrase ceiling checks (add --mock for zero-cost dry run)
python -m ai_language_bench --version 1.0.0 validate --mock

# 3. Run offline red-team suite and live panel baselines
python -m ai_language_bench --version 1.0.0 baselines --offline-only

# 4. Evaluate a model across 5 independent runs (requires OPENROUTER_API_KEY or --model-base-url)
python -m ai_language_bench --version 1.0.0 run --model anthropic/claude-haiku-5.5 --runs 5

# 5. Evaluate a custom / human / expert reference rulebook on the locked panel
python -m ai_language_bench --version 1.0.0 eval-spec --spec-file paper/baselines/expert_reference_spec.txt --encoder-model anthropic/claude-haiku-5.5 --runs 1

# 6. Re-score archived model runs on a new/local decoder panel without re-calling frontier models
python -m ai_language_bench --version 1.0.0 rescore --model anthropic/claude-opus-5.5 --panel-base-url http://localhost:11434/v1/chat/completions

# 7. Run offline publication analytics (lambda sensitivity, 4D ANOVA, paired bootstrap, BPE Token-RCR)
python -m ai_language_bench --version 1.0.0 analyze

# 8. Build the Markdown leaderboard or export sanitized Tensor Factory tf-bundle/2 data
python -m ai_language_bench --version 1.0.0 report
python -m ai_language_bench --version 1.0.0 export --date 2026-12-20
```

## Running Tests

```bash
python -m unittest discover -s tests -v
python -m unittest sandbox.pilot.test_pilot -v
```

## Paper & Documentation Links

- [arXiv Preprint LaTeX Source](paper/latex/main.tex)
- [v1.0.0 Quantitative Deep Dive](paper/analysis/v1_deep_dive.md)
- [Human Baseline Protocol](paper/HUMAN_BASELINE_PROTOCOL.md)
- [arXiv Submission Checklist](paper/ARXIV_SUBMISSION_CHECKLIST.md)
- [v1.0.0 Release Runbook](docs/RELEASE_RUNBOOK_V1.0.0.md)
- [Tensor Factory Publishing Guide](docs/PUBLISHING_TENSORFACTORY.md)
- [Retired v0.1.0 Leaderboard](results/v0.1.0/LEADERBOARD.md) & [v0.1.0 Audit & Error Analysis](results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md)
- [Full Specification & Decision Log](sandbox/DECISIONS.md)

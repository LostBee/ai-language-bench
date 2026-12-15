# AI Language Bench (`Codebook Relay`)

An AI benchmark measuring whether a model can **invent a compact written language in one shot**—and write a short rulebook (`<= 3,000` ASCII chars) so clear that **three smaller, unrelated open-weight LLMs** can learn it from the spec alone and recover the exact atomic facts of unseen sentences.

Grading is **100% deterministic pure Python** (no LLM judge), scored by hardened **Repair-adjusted Compression Ratio (RCR, `λ = 1.5`)** with per-fact byte penalties and analytical per-fact chance correction.

## Preliminary `v0.1.0` Leaderboard (6 Frontier Models × 5 Independent Runs)

All 6 models were evaluated at uniform `reasoning.effort="medium"`, `max_tokens=65536`, `timeout_s=600s` on the held-out 60-item `v0.1.0` test set (`0` truncations, `0` errors). See [results/v0.1.0/LEADERBOARD.md](results/v0.1.0/LEADERBOARD.md) and [results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md](results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md) for the full quality, normalizer, and bias audits.

| Rank | Model | RCR (95% CI) | Worst Run | `pass^5` | Full-Rec | `Spec Lift` | Raw `L/O` | In / Hidden | Model Cost (5 runs) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `google/gemini-4-neon` | **1.738** `[1.681, 1.796]` | 1.717 | 60.0% | 88.7% | +0.845 | 0.56 | 1.78 / 1.66 | $2.38 |
| 2 | `anthropic/claude-opus-5.5` | **1.611** `[1.527, 1.703]` | 1.540 | 48.3% | 80.0% | +0.748 | 0.59 | 1.65 / 1.55 | $1.50 |
| 3 | `google/gemini-4-carbon` | **1.570** `[1.502, 1.632]` | 1.474 | 8.3% | 72.7% | +0.591 | 0.59 | 1.58 / 1.55 | $5.04 |
| 4 | `anthropic/claude-fable-5.2` | **1.486** `[1.442, 1.531]` | 1.463 | **80.0%** | **93.3%** | +0.385 | 0.67 | 1.51 / 1.44 | $2.61 |
| — | *3-line English shorthand baseline* | *1.240* | — | — | *40.0%* | *+0.449* | — | — | — |
| 5 | `openai/gpt-6.3-astra` | **1.198** `[1.143, 1.251]` | 1.130 | 3.3% | 27.0% | +0.510 | 0.69 | 1.18 / 1.23 | $0.88 |
| 6 | `openai/gpt-6.2-sol` | **1.056** `[0.977, 1.133]` | 0.935 | 6.7% | 48.0% | +0.053 | 0.81 | 1.05 / 1.06 | $0.35 |
| — | *Plain English / Empty anchors* | *0.999 / 0.667* | — | — | *98.3% / 0%* | — | *1.00 / 0.00* | — | — |

## Contamination & Public / Private Split

To prevent benchmark contamination while keeping every rule, prompt, and scoring formula 100% auditable:

- **Public in this repository:**
  - Complete benchmark engine, prompts, deterministic normalizer, RCR scorer, and unit/integration tests (`ai_language_bench/`, `tests/`).
  - Public synthetic demo pools in `ai_language_bench/generator.py` so anyone can run tests and dry runs locally out of the box.
  - The 20 public dev examples shown in Call 1 ([data/public/dev_v0.1.0.json](data/public/dev_v0.1.0.json)).
  - Pre-run SHA-256 commitment hash ([data/public/commitment_v0.1.0.json](data/public/commitment_v0.1.0.json)) proving the private 60-item test set was frozen before any model ran.
  - Sanitized aggregate results, baselines, ceiling validation, and error/bias audits (`results/v0.1.0/`).
- **Strictly held out (gitignored in `data/private/`):**
  - Active-version private test sentences (`test_v0.1.0.json`), private value pools (`private_pools_v0.1.0.json`), private generator seed (`v0.1.0.seed`), raw live-version encoded messages (`runs/`), and API response caches (`.cache/`).

## Locked Open-Weight Decoder Panel (`v0.1.0`)

1. `qwen/qwen3.5-9b` (`Qwen/Qwen3.5-9B`, `reasoning.effort="none"`)
2. `google/gemma-4-26b-a4b-it` (`google/gemma-4-26b-a4b-it`, `reasoning.effort="none"`)
3. `mistralai/ministral-8b-2512` (`mistralai/Ministral-3-8B-Instruct-2512`)

Every decoder is open-weight and runnable locally via Ollama / `vLLM` using `--panel-base-url`.

## CLI Quickstart (`python -m ai_language_bench`)

```bash
# 1. Generate a local synthetic benchmark split (pass --pools path/to/private_pools.json for private splits)
python -m ai_language_bench generate --test-count 60 --dev-count 20

# 2. Run Plain-English & Paraphrase ceiling checks (add --mock for zero-cost dry run)
python -m ai_language_bench validate --mock

# 3. Run offline red-team suite and live panel baselines
python -m ai_language_bench baselines --offline-only

# 4. Evaluate a model across 5 independent runs (requires OPENROUTER_API_KEY or --model-base-url)
python -m ai_language_bench run --model anthropic/claude-opus-5.5 --runs 5

# 5. Re-score archived model runs on a new/local decoder panel without re-calling frontier models
python -m ai_language_bench rescore --model anthropic/claude-opus-5.5 --panel-base-url http://localhost:11434/v1/chat/completions

# 6. Build the Markdown leaderboard from sanitized aggregate summaries
python -m ai_language_bench report
```

## Running Tests

```bash
python -m unittest discover -s tests -v
python -m unittest sandbox.pilot.test_pilot -v
```

## Documentation Links

- [Phase 4 Audit & Error Analysis](results/v0.1.0/AUDIT-AND-ERROR-ANALYSIS.md)
- [Plain-English Overview & Roadmap](sandbox/README.md)
- [Full Locked Specification (v1.0-pilot)](sandbox/benchmark-proposal.md)
- [Decision Log (D1–D16)](sandbox/DECISIONS.md)
- [Phase 1 Smoke Pilot Report](sandbox/pilot/PILOT-REPORT.md)
- [Tensor Factory Publishing Guide](docs/PUBLISHING_TENSORFACTORY.md)

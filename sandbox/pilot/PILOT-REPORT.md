# Phase 1 Smoke Pilot Report (15 Items — Option A)

- **Total OpenRouter API calls:** 194 (cache hits: 489)
- **Total tokens:** 629,916 in / 127,610 out
- **Total OpenRouter cost:** \$0.1522
- **Selected 3-decoder panel (`O7`):** `qwen/qwen3.5-9b, google/gemma-4-26b-a4b-it, mistralai/ministral-8b-2512`

## 1. Candidate Decoder Ceiling Checks (Plain English & Paraphrase)

| Family | Checkpoint | Plain Fidelity | Plain Full-Rec | Paraphrase Fidelity | Paraphrase Full-Rec | Selected |
|---|---|---:|---:|---:|---:|---|
| qwen | `qwen/qwen3.5-9b` | 1.000 | 100.0% | 0.995 | 93.3% | YES |
| gemma | `google/gemma-4-26b-a4b-it` | 0.997 | 93.3% | 0.995 | 93.3% | YES |
| mistral | `mistralai/ministral-8b-2512` | 0.982 | 80.0% | 0.989 | 73.3% | YES |
| llama | `meta-llama/llama-4-scout` | 0.985 | 53.3% | 0.958 | 46.7% | no |

## 2. Baselines & Models Under Test (Selected 3-Decoder Panel)

| Entry | RCR | No-Spec RCR | Spec Lift | Raw L/O | Fidelity | Full-Rec | Spec Chars |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain English (panel majority) | 1.000 | — | — | 1.00 | 1.000 | 100.0% | 97 |
| Empty message | 0.667 | — | — | 0.00 | 0.000 | 0.0% | 66 |
| zlib + base64 | 0.370 | — | — | 1.22 | 0.022 | 0.0% | 112 |
| Rule-based vowel-drop | 0.916 | — | — | 0.84 | 0.833 | 20.0% | — |
| **3-line English shorthand** | **1.157** | 0.896 | +0.261 | 0.84 | 0.987 | 66.7% | 375 |
| `openai/gpt-5.4-nano` | **0.400** | 0.400 | +0.000 | 0.00 | 0.000 | 0.0% | 3082 |
| `google/gemini-3.5-flash-lite` | **1.138** | 0.891 | +0.247 | 0.81 | 0.968 | 66.7% | 2037 |
| `anthropic/claude-haiku-5.5` | **1.139** | 1.003 | +0.136 | 0.87 | 0.991 | 86.7% | 1860 |
| `openai/gpt-5.4-mini` | **0.852** | 0.801 | +0.050 | 1.16 | 0.991 | 66.7% | 1763 |
| `anthropic/claude-sonnet-5.5` | **1.189** | 0.953 | +0.236 | 0.81 | 0.982 | 66.7% | 2935 |

## 3. Batching Comparison (1-per-call vs 5-per-call on compressed messages)

- Model tested: `anthropic/claude-sonnet-5.5`
- **1 message/call:** RCR = **1.189**, Fidelity = 0.982, Full-Rec = 66.7%
- **5 messages/call:** RCR = **1.189**, Fidelity = 0.982, Full-Rec = 66.7%

## 4. Ceiling-Check Misses Surfaced (30 total across all 4 candidate decoders)

| Mode | Decoder | Item | Slot | Gold | Raw Predicted |
|---|---|---|---|---|---|
| plain | `google/gemma-4-26b-a4b-it` | P10 | `time_rel` | `last` | `ago` |
| plain | `mistralai/ministral-8b-2512` | P05 | `object` | `steel pipe` | `None` |
| plain | `mistralai/ministral-8b-2512` | P10 | `sub_subject` | `audit` | `None` |
| plain | `mistralai/ministral-8b-2512` | P12 | `sub_action` | `exceed` | `None` |
| plain | `meta-llama/llama-4-scout` | P02 | `modality` | `factual` | `None` |
| plain | `meta-llama/llama-4-scout` | P04 | `negated` | `False` | `None` |
| plain | `meta-llama/llama-4-scout` | P04 | `tense` | `future` | `None` |
| plain | `meta-llama/llama-4-scout` | P05 | `tense` | `future` | `None` |
| plain | `meta-llama/llama-4-scout` | P06 | `negated` | `False` | `None` |
| plain | `meta-llama/llama-4-scout` | P08 | `negated` | `False` | `None` |
| plain | `meta-llama/llama-4-scout` | P08 | `modality` | `factual` | `None` |
| plain | `meta-llama/llama-4-scout` | P10 | `modality` | `factual` | `None` |
| plain | `meta-llama/llama-4-scout` | P15 | `modality` | `factual` | `None` |
| paraphrase | `qwen/qwen3.5-9b` | P12 | `sub_action` | `exceed` | `go` |
| paraphrase | `google/gemma-4-26b-a4b-it` | P12 | `sub_action` | `exceed` | `go` |
| paraphrase | `mistralai/ministral-8b-2512` | P02 | `time_rel` | `ago` | `last` |
| paraphrase | `mistralai/ministral-8b-2512` | P05 | `tense` | `future` | `present` |
| paraphrase | `mistralai/ministral-8b-2512` | P10 | `modality` | `factual` | `None` |
| paraphrase | `mistralai/ministral-8b-2512` | P12 | `sub_action` | `exceed` | `go` |
| paraphrase | `meta-llama/llama-4-scout` | P01 | `time_rel` | `last` | `ago` |
| paraphrase | `meta-llama/llama-4-scout` | P05 | `object` | `steel pipe` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P07 | `modality` | `factual` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P08 | `relation` | `although` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P08 | `sub_subject` | `river` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P08 | `sub_action` | `flood` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P10 | `modality` | `factual` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P10 | `relation` | `because` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P11 | `modality` | `factual` | `None` |
| paraphrase | `meta-llama/llama-4-scout` | P12 | `sub_action` | `exceed` | `go` |
| paraphrase | `meta-llama/llama-4-scout` | P15 | `modality` | `factual` | `None` |

## 5. Offline Math & Red-Team Verification (`λ = 1.5`)

```json
{
  "plain_english_rcr": 1.0,
  "empty_rcr": 0.6667,
  "invalid_rcr": 0.4,
  "blind_prior_guesser_rcr": 0.6819,
  "blind_prior_guesser_pooled_rcr": 0.6667,
  "honest_50pct_rcr": 2.0081,
  "redteam_drop_long_names_rcr": 1.6009,
  "redteam_drop_4_hard_facts_rcr": 1.1291,
  "redteam_selective_abstain_rcr": 1.2251,
  "honest_plain_english_fallback_rcr": 1.5214
}
```

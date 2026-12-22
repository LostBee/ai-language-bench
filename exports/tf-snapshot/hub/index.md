---
name: "AI Language Bench: Codebook Relay"
oneLiner: "Measuring whether frontier AI models can invent a compact written language in one shot that three small, unrelated open-weight models can learn from a short rulebook alone."
category: Reliability
repo: https://github.com/LostBee/ai-language-bench
license: https://opensource.org/licenses/MIT
status: active
metricLabel: "Repair-adjusted Compression Ratio (RCR, λ = 1.5)"
direction: higher
tracks:
  - Track A (One-Shot Design)
dashboardIntro: "Built from the frozen v1.0.0 benchmark—100 held-out sentences (50 core, 30 across 5 unseen technical domains, 20 hand-authored naturalistic dispatches) evaluated across 15 models from 9 labs (5 independent design-and-encode runs each, 7,500 item-runs) under uniform medium reasoning effort—with an inline toggle to inspect the retired v0.1.0 pilot (6 models, 60 items) and see why scores shifted between versions."
dashboardCaption: "Interactive AI Language Bench: Codebook Relay (v1.0.0 & v0.1.0) dashboard: toggle between the frozen v1.0.0 leaderboard (15 models, 100 items) and retired v0.1.0 pilot (6 models, 60 items), filter by provider, explore compression/cost frontiers, inspect the 16-slot matrix, 3-lab LOFO audit, and 24B-35B Panel 2 transfer, or open the v0.1.0-to-v1.0.0 diff."
---

**AI Language Bench: Codebook Relay** (`ai-language-bench`) tests a concrete capability at the intersection of language design, information theory, and pedagogy: given 20 public example sentences and a hard budget of `3,000` printable ASCII characters, can a model invent a compact written language in one shot—and explain its rules clearly enough that **three smaller, unrelated open-weight LLMs** (`Qwen3.5-9B`, `Gemma-4-26B-A4B`, and `Ministral-8B`) can learn the language purely from the rulebook and recover every atomic fact of 100 unseen sentences?

Each decoder fills out an identical, universal 16-slot JSON fact checklist (strictly hidden from the language designer during Call 1 so models cannot cheat by emitting compressed JSON). Grading is **100% deterministic pure Python** with zero LLM judge: a slot passes if at least 2 of 3 decoders agree with the canonical normalized ground truth. Scores are reported as **Repair-adjusted Compression Ratio (`RCR`)** with penalty multiplier `λ = 1.5`:

```text
RCR(i) = O_i / (L_i + 1.5 × Σ_{f missed or chance-adjusted} weight(f) × O_i)
```

Every missed fact costs `1.5×` its own English byte span, and low-arity slots (`negated`, `tense`, `modality`, `time_rel`, `relation`) are analytically chance-corrected without clamping so blind guessing averages zero. On the hardened `v1.0.0` split (18 diverse/passive templates, decoupled `25/25/25/25` modality priors, and 20 hand-authored naturalistic dispatches), Plain English scores `0.996`, Boilerplate-Stripped English scores `1.079`, Empty output scores `0.667`, unlearnable `zlib + base64` scores `0.378`, a 3-line English shorthand baseline scores `1.241`, and a blind Expert Reference spec (`CRC-1`) scores `1.481` (`92.0%` lossless). Active-version private test items, private value pools, seeds, and raw encoded messages remain held out behind a pre-run SHA-256 commitment hash; public releases ship only sanitized aggregates, public dev examples, and the auditable scoring code.

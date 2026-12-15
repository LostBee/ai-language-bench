---
name: "Codebook Relay"
oneLiner: "Measuring whether frontier AI models can invent a compact written language in one shot that three small, unrelated open-weight models can learn from a short rulebook alone."
category: Reliability
repo: https://github.com/LostBee/ai-language-bench
status: active
metricLabel: "Repair-adjusted Compression Ratio (RCR, λ = 1.5)"
direction: higher
tracks:
  - Track A (One-Shot Design)
dashboardIntro: "Built from the frozen v0.1.0 snapshot—60 held-out synthetic operational sentences across core and 5 unseen hidden domains, evaluated across 5 independent design-and-encode runs per model (300 item evaluations each) under uniform medium reasoning effort—testing whether frontier models can invent genuinely learnable compression codes rather than brittle shorthand."
dashboardCaption: "Interactive Codebook Relay v0.1.0 dashboard: filter by provider and switch between the RCR leaderboard with 95% CIs and per-run scatter, the compression-vs-reliability and cost frontiers, and the 16-slot accuracy matrix & 3-lab decoder bias audit."
---

Codebook Relay (`ai-language-bench`) tests a concrete capability at the intersection of language design, information theory, and pedagogy: given 20 public example sentences and a hard budget of `3,000` printable ASCII characters, can a model invent a compact written language in one shot—and explain its rules clearly enough that **three smaller, unrelated open-weight LLMs** (`Qwen3.5-9B`, `Gemma-4-26B-A4B`, and `Ministral-8B`) can learn the language purely from the rulebook and recover every atomic fact of 60 unseen sentences?

Each decoder fills out an identical, universal 16-slot JSON fact checklist (strictly hidden from the language designer during Call 1 so models cannot cheat by emitting compressed JSON). Grading is **100% deterministic pure Python** with zero LLM judge: a slot passes if at least 2 of 3 decoders agree with the canonical normalized ground truth. Scores are reported as **Repair-adjusted Compression Ratio (`RCR`)** with penalty multiplier `λ = 1.5`:

```text
RCR(i) = O_i / (L_i + 1.5 × Σ_{f missed or chance-adjusted} weight(f) × O_i)
```

Every missed fact costs `1.5×` its own English byte span, and low-arity slots (`negated`, `tense`, `modality`, `time_rel`, `relation`) are analytically chance-corrected without clamping so blind guessing averages zero. Plain English scores `1.000`, empty output scores `0.667`, unlearnable `zlib + base64` scores `0.382`, and a 3-line English shorthand baseline scores `1.240`. Active-version private test items, private value pools, seeds, and raw encoded messages remain held out behind a pre-run SHA-256 commitment hash; public releases ship only sanitized aggregates, public dev examples, and the auditable scoring code.

# Codebook Relay — Time-Boxed Human Baseline Protocol

This document specifies a reproducible, contamination-safe protocol for running a time-boxed human language-design baseline on **Codebook Relay** (`ai-language-bench`, `v1.0.0`), suitable for inclusion in arXiv v2 or a camera-ready conference submission.

---

## 1. Scientific Purpose & Two Evaluation Modes

Codebook Relay measures a joint capability: (1) **one-shot notation design and pedagogy** (Call 1: inventing a compact ASCII language and writing a $\le 3{,}000$-character rulebook) and (2) **faithful batch encoding** (Call 2: applying that frozen rulebook consistently to unseen sentences). Because manually encoding 100–120 rich sentences by hand is fatiguing and introduces clerical typos unrelated to spec design quality, this protocol separates two complementary human modes:

- **Mode A — Human Spec + Standardized LLM Encoder (Full Test Split, Primary Comparison):**
  - Each human participant designs and writes a standalone rulebook ($\le 3{,}000$ printable ASCII chars) under the **exact same blindfolds and Call 1 prompt** given to frontier models.
  - A pinned, deterministic LLM encoder (`temperature = 0.0`, e.g., `anthropic/claude-opus-5.5` or `anthropic/claude-sonnet-5.5`—disclosed in the report) executes Call 2 (and optional Call 3 ASCII repair) across the entire held-out test set using the human's frozen spec.
  - **What Mode A isolates:** Pure human *language architecture & pedagogical clarity* on the full $N$-item test set (`core`, `hidden_*`, and `naturalistic`), directly comparable to the Blind Expert Reference Spec and to all tested frontier LLMs at identical $N$.
- **Mode B — Human Spec + Human Encoder (Stratified 25-Item Anchor Subset, End-to-End Comparison):**
  - The same participant manually encodes a **25-item stratified subset** (the frozen `v1.0.0` benchmark's 25 cross-version `anchor_ids`, spanning core, all 5 hidden domains, and naturalistic items) into single-line printable ASCII strings using their own frozen rulebook.
  - **What Mode B isolates:** True end-to-end human performance without LLM encoding assistance, compared directly against paired frontier-model scores restricted to the exact same 25 `anchor_ids`.

---

## 2. Participant Recruitment & Eligibility

- **Sample size:** Recruit **$n = 3$ to $5$ independent participants** (minimum 2 for inter-participant spread; 5 matches the 5 independent Call 1 runs per LLM so `pass^5` / worst-spec / mean-spec statistics can be compared directly).
- **Recommended background mix:** Include at least 2 participants with linguistics, technical writing, data-serialization, or software-engineering experience (strong upper-reference cohort), and document participant backgrounds anonymously (e.g., `H1: computational linguist`, `H2: software engineer`, `H3: technical writer`).
- **Strict independence:** Participants work **individually** without seeing any other participant's spec, any LLM-generated spec, or any benchmark author's reference spec.
- **No AI assistance:** Participants may NOT use LLMs, chatbots, or AI coding assistants during spec design or encoding. Plain text editors with character counters (e.g., Notepad, VS Code with Copilot disabled, or a local ASCII validator script) are permitted.

---

## 3. Strict Blindfolding & Contamination Rules

To maintain parity with LLM Call 1 blindfolds and protect the private test split:

1. **Allowed materials during Phase 1 (Spec Design):**
   - The **exact Call 1 Design Prompt** produced by `build_design_prompt(dev_items)` in `ai_language_bench/prompts.py` (which shows the goal, hard ASCII/3,000-char rules, prose description of graded fact types, exact RCR formula, and 10 public dev examples).
   - The full **20 public dev items** in `data/public/dev_v1.0.0.json` (plain English sentences and `plain_facts` glosses only).
   - A lightweight local ASCII & character-count checker (invoking `validate_spec` from `ai_language_bench.scorer`).
2. **Strictly forbidden materials (NEVER shown before Phase 1 spec freeze):**
   - Any private test sentences (`data/private/test_v1.0.0.json`), private value pools (`private_pools_v1.0.0.json`), or naturalistic holdout items (`naturalistic_v1.0.0.json`).
   - The **16-key decoder JSON schema** (`DECODER_SCHEMA_DOC` in `ai_language_bench/schema.py`)—preserving the exact schema blindfold enforced on LLMs.
   - The **identities of the 3 decoder models** (`qwen3.5-9b`, `gemma-4-26b-a4b-it`, `ministral-8b-2512`)—participants know only that three small open-weight instruction-tuned LLMs from different developers will decode their spec cold.
   - Any prior LLM specs, error analyses, or `normalizer.py` internal synonym tables.
3. **Private test handling in Mode B:**
   - Participants completing Mode B must sign a simple **non-redistribution pledge** agreeing not to copy, screenshot, upload, or paste the 25 private anchor sentences into any web service or public forum.
   - Encoding is conducted offline on a local JSONL file that is returned directly to the benchmark administrator and stored strictly inside `data/private/`.

---

## 4. Time-Boxed Session Procedure

### Phase 0 — Onboarding & Consent (10 minutes)
1. Collect informed consent (see Section 7 checklist) and assign an anonymous participant ID (`human_h1`, `human_h2`, ...).
2. Provide the onboarding packet: printed/local copy of the Call 1 prompt text + the 20 public dev sentences (`sentence` + `plain_facts`).
3. Confirm understanding of the two hard formatting rules:
   - Rulebook: $\le 3{,}000$ characters, printable ASCII (`0x20–0x7E`) plus LF (`\n`), no tabs or Unicode.
   - Messages: single-line printable ASCII (`0x20–0x7E`) only.

### Phase 1 — Blind Spec Design (Time-Box: 45–60 minutes, Strict Freeze)
1. Start a timer (**45 minutes** standard; **60 minutes** hard ceiling). Record exact elapsed minutes (`design_minutes`) for transparency.
2. Participant drafts their language specification in `paper/baselines/human_specs/human_h<k>.txt` (or a private staging folder before publication).
3. Validate the spec locally before freezing:
   ```powershell
   python -c "from pathlib import Path; from ai_language_bench.scorer import validate_spec; s = Path('human_h1.txt').read_text(encoding='utf-8'); print(len(s.replace('\r\n','\n').strip()), validate_spec(s.strip()))"
   ```
4. Once `validate_spec` returns `(True, 'ok')`, **freeze the file** and record its SHA-256 hash (`Get-FileHash human_h1.txt -Algorithm SHA256`). No edits are permitted after Phase 1 closes.

### Phase 2A — Mode A Evaluation (Zero Additional Participant Time)
The administrator runs the frozen human spec through the exact benchmark harness using `eval-spec` with a standardized LLM encoder across the full `v1.0.0` test split.

### Phase 2B — Mode B Manual Encoding (Optional, Time-Box: 45–60 minutes)
1. Administrator exports the **25 shuffled `anchor_ids`** (`id` and `sentence` only—no gold `facts` or `spans`!) to a local offline worksheet `data/private/human_worksheets/anchor25_h<k>.jsonl`.
2. Participant encodes all 25 sentences using **only their frozen Phase 1 spec** (cannot modify the spec even if they notice an edge case on hidden domains or naturalistic items!), outputting one JSON object per line:
   ```json
   {"id": "T004", "message": "<single-line printable ASCII encoded string>"}
   ```
3. Before submission, run a single automated ASCII format check (mirroring LLM Call 3 surgical repair strictly for accidental non-ASCII characters like `°` or em-dashes; record `repaired_count`):
   ```powershell
   python -c "import json; from pathlib import Path; from ai_language_bench.scorer import validate_message; lines = [json.loads(l) for l in Path('data/private/human_msgs/human_h1_anchor25.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]; errs = [(r['id'], validate_message(r['message'])) for r in lines if not validate_message(r['message'])[0]]; print(f'Checked {len(lines)}, errors: {len(errs)}', errs[:5])"
   ```
4. Immediately delete any temporary copies on the participant's machine after ingestion into `data/private/`.

---

## 5. Exact Verified CLI Commands (`ai_language_bench`)

All commands below match `ai_language_bench/cli.py` and route through the **exact same 3-decoder open-weight panel, deterministic pure-Python normalizer, `SLOT_P_MAX_V1` prior table, and RCR scorer** used for frontier LLMs.

### Dry-Run Verification (Zero Cost)
```powershell
python -m ai_language_bench --version 1.0.0 eval-spec `
  --spec-file path/to/human_h1.txt `
  --label human/h1-mode-a `
  --mock
```

### Mode A: Human Spec + Standardized LLM Encoder (Full `v1.0.0` Test Set)
```powershell
python -m ai_language_bench --version 1.0.0 eval-spec `
  --spec-file path/to/human_h1.txt `
  --encoder-model anthropic/claude-opus-5.5 `
  --label human/h1-opus-enc `
  --runs 1 `
  --spec-lift-all-runs `
  --reasoning-effort medium
```
*(To test encoder-model sensitivity, optionally re-run the same human spec with a second encoder, e.g. `--encoder-model google/gemini-4-neon`, at `$0` additional human time.)*

### Mode B: Human Spec + Human Encoder (25-Item Stratified Anchor Subset)
Because `evaluate_custom_spec` (`ai_language_bench/runner.py`) scores every item present in `data/private/test_v<version>.json` and marks missing IDs as invalid (`0.400`), create a dedicated subset version `1.0.0-anchor25` containing **strictly the 25 `anchor_ids`** copied from `data/private/test_v1.0.0.json` (and matching `dev_v1.0.0-anchor25.json` symlink/copy), then run:
```powershell
python -m ai_language_bench --version 1.0.0-anchor25 eval-spec `
  --spec-file path/to/human_h1.txt `
  --messages-file data/private/human_msgs/human_h1_anchor25.jsonl `
  --label human/h1-mode-b-anchor25 `
  --spec-lift-all-runs
```
*(Zero encoder API calls are made when `--messages-file` is supplied. To obtain an exact paired LLM comparison on the same 25 items, slice each archived model's `run_*.json` to `anchor_ids` offline using `score_run` with `get_slot_p_max("1.0.0")`.)*

### Offline Token-RCR & Structural Analytics
Once human runs are archived under `data/private/runs/v1.0.0/` (or `v1.0.0-anchor25/`), run the exact same offline analytics pipeline (`BPE Token-RCR`, `lambda` sensitivity, spec structural features, paired bootstrap):
```powershell
python -m ai_language_bench --version 1.0.0 analyze `
  --out results/v1.0.0/analytics_with_humans.json
```

---

## 6. Standardized Reporting Template

When publishing human baseline results (in arXiv v2 or a camera-ready table), report the following table alongside the headline LLM leaderboard:

| Cohort / Participant | Mode | Design Time | Spec Chars | Byte-RCR (95% CI) | Token-RCR (`Qwen3.5`) | Full-Rec | `Spec Lift` | Core / Hidden / Nat. | Raw `L/O` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `human/h1` | Mode A (`opus-5.5` enc) | `XX min` | `XXXX` | `X.XXX [X.XXX, X.XXX]` | `X.XXX` | `XX.X%` | `+X.XXX` | `X.XX / X.XX / X.XX` | `0.XX` |
| `human/h2` | Mode A (`opus-5.5` enc) | `XX min` | `XXXX` | `X.XXX [X.XXX, X.XXX]` | `X.XXX` | `XX.X%` | `+X.XXX` | `X.XX / X.XX / X.XX` | `0.XX` |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| **Human Mean ($\pm$ SD)** | **Mode A ($n=5$)** | `XX min` | `XXXX` | **`X.XXX`** (`pass^5: XX%`) | **`X.XXX`** | **`XX.X%`** | **`+X.XXX`** | `X.XX / X.XX / X.XX` | `0.XX` |
| **Human Mean (Anchor-25)** | **Mode B (Human enc)** | `XX + XX min` | `XXXX` | **`X.XXX`** | **`X.XXX`** | **`XX.X%`** | **`+X.XXX`** | `X.XX / X.XX / X.XX` | `0.XX` |

Additionally report:
1. **Notation paradigm classification** of each human spec (using the same 4-paradigm taxonomy: positional records, sigil-tagged records, key-value DSLs, telegraphic shorthand).
2. **Mode A vs. Mode B delta** on the 25 anchor items (quantifying human clerical encoding error vs. LLM encoding error on identical specs).
3. **Failure modes on unseen hidden domains & naturalistic items** (whether human specs generalize smoothly to unexpected units like `kPa`/`ppm`/`MW` and passive/fronted syntax).

---

## 7. Lightweight Ethics, Consent & Anonymization Checklist

- [ ] **IRB / Ethics determination:** Confirm whether institutional review classifies this low-risk cognitive/annotation task as exempt (typically exempt as benign adult linguistic-task annotation collecting no sensitive personal data).
- [ ] **Voluntary informed consent:** Participants receive a brief written description of the task, time commitment (45–60 min for Mode A; +45–60 min for Mode B), right to withdraw at any time, and compensation (if applicable, fair hourly rate disclosed in the paper).
- [ ] **PII scrubbing & anonymization:** Store specs and results strictly under anonymous IDs (`human_h1`..`human_h5`). Inspect every spec file before public release to ensure zero personal names, emails, or identifying metadata appear in comments or examples.
- [ ] **Contamination hygiene:** Never release Mode B encoded messages for an *active* private test version (since human-encoded strings can be decoded back to private test sentences). Publish only sanitized specs (after verifying they contain zero private test content) and aggregate metrics; archive raw Mode B messages strictly in gitignored `data/private/`.

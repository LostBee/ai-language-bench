# Codebook Relay (`ai-language-bench`) `v1.0.0` — Agent Publishing Runbook

> **Audience:** Autonomous publishing agents (and human maintainers) with `git`, GitHub CLI (`gh`), and/or arXiv/LaTeX publishing access.
> **Purpose:** Execute the exact end-to-end release of **Codebook Relay `v1.0.0`** across (1) GitHub (`LostBee/ai-language-bench`), (2) `tensorfactory.net` (`tf-bundle/2` via `tf-v1.0.0` GitHub Release), and (3) arXiv (`cs.CL` / `cs.AI`), plus post-launch follow-ups.

---

## 0. Current Verified State (As of 2026-12-20)

- **Code & tests:** `ai_language_bench/` upgraded for `v1.0.0` (18 diverse/passive templates, decoupled `modality`/`tense`, `SLOT_P_MAX_V1`, naturalistic holdout + anchors, `boilerplate_stripped` baseline, `eval-spec`, `analytics.py`, atomic `.cache/` writes). `30 / 30` unit tests pass (`python -m unittest discover -s tests -v`).
- **Frozen `v1.0.0` split (`N = 100`):** `50` core + `30` hidden (`6/domain`) + `20` naturalistic, `25` cross-version anchors. Pre-run SHA-256 commitment in `data/public/commitment_v1.0.0.json` (`test_sha256 = 77ee57424a992891476104f5cc643edef0bb92fd595588d5a74bbfe2d39951af`, `anchor_sha256 = bbdab79c86d7...347cb7bb`).
- **Completed live results (`results/v1.0.0/`):**
  - Ceilings PASS: Plain-English `99.80%` (`RCR = 0.9961`), Paraphrase `99.87%` (`validation.json`).
  - Live baselines + blind Expert Reference (`CRC-1`): `baselines.json`, `baseline__expert_reference.json` (`RCR = 1.4812`).
  - All `15 / 15` models x `5` runs (`75` runs, `7,500` item-runs) + `LEADERBOARD.md`.
  - Complete offline analytics + 5 vector PDF figures: `paper/analysis/v1_metrics.json`, `paper/analysis/v1_deep_dive.md`, `paper/latex/figures/fig{1..5}_*.pdf`.
  - Completed ablations: `paper/ablations/secondary_panel_v1.json` (15 models + expert on 24B-35B Panel 2) and `paper/ablations/spec_cap_1000_v1.json` (Design K, 4 labs x 3 runs).
- **arXiv LaTeX package:** Complete and verified in `paper/latex/main.tex` (`45/45` web-verified BibTeX citations, `0` `\TBD` macros, `0` compile traps) and pre-packaged at `paper/arxiv_source.tar.gz`.
- **Uncommitted on `main`:** All `v1.0.0` engine changes, `results/v1.0.0/`, `data/public/*_v1.0.0.json`, and `paper/` are currently untracked/modified in the working tree. `README.md` and `exports/tf-snapshot/` are still at `v0.1.0`. No root `LICENSE` file exists yet.

---

## 1. Non-Negotiable Safety & Scope Rules

Read `AGENTS.md` and `docs/PUBLISHING_TENSORFACTORY.md` before executing any step:

1. **Zero contamination leakage:** NEVER commit, stage, or export anything from `data/private/` (active test sentences, paraphrases, private value pools, naturalistic private sentences, generator seeds, raw live-version runs, or `.cache/`). Verify `git ls-files data/private/` returns empty before every commit and release.
2. **Zero secrets or PII in public/exported files:** NEVER commit `.env` or API keys (`sk-or-`, `sk-ant-`, `sk-proj-`, `AIza`, etc.). Never include personal emails or personal names inside `exports/tf-snapshot/` (author metadata belongs only in `paper/latex/main.tex` for arXiv after owner confirmation).
3. **Never touch `LostBee/tensor-factory` directly:** Do NOT clone, edit, or open PRs in `LostBee/tensor-factory`. Publish exclusively via `tf-*` GitHub Releases in `LostBee/ai-language-bench`. Never set `number:` in `exports/tf-snapshot/**/index.mdx`.
4. **Formatting constraints for `exports/tf-snapshot/`:** UTF-8 with **LF (`\n`) line endings only**, `< 1 MB` soft / `< 2 MB` hard per file, zero external network requests in MDX/Astro/TSX, wrap internal site links with `url('/...')`, zero EXIF/GPS metadata, never include `provenance.json`.
5. **Known `exporter.py` gotchas (MUST fix in Phase 1 before running `export`):**
   - `ai_language_bench/exporter.py` currently globs every `results/v1.0.0/*.json` with `schema == "codebook-relay-result/1"`. This **will erroneously include `baseline__expert_reference.json`** (`runs: 1`, `model_id: "baseline/expert_reference"`) in `tf-results/1` `rows` and corrupt `runs_per_model` if it ranks #1! Filter out `baseline__*.json` / `model_id.startswith("baseline/")` from `model_summaries` and expose `expert_reference` cleanly under `baselines` / `extra`.
   - `MODEL_DISPLAY_META` in `ai_language_bench/exporter.py` only maps the 6 `v0.1.0` models. Add all 15 `v1.0.0` models so display names and provider labels are clean (not auto-titlecased `X-Ai`, `Mistralai`, `Meta-Llama`, `Z-Ai`).

---

## 2. Inputs to Confirm With the Owner Before Executing

If any of these are unset in the owner's prompt, ask once before pushing or uploading:

1. **OSS License:** `MIT` (recommended) or `Apache-2.0` for root `LICENSE`?
2. **arXiv Author Block:** Exact author name(s), affiliation(s), and contact email(s) to replace `Codebook Relay Contributors` in `paper/latex/main.tex`.
3. **GitHub Visibility of `paper/`:** Commit full `paper/` (LaTeX source, `references.bib`, figures, sanitized `analysis/`, `ablations/`, `HUMAN_BASELINE_PROTOCOL.md`) to `LostBee/ai-language-bench`? *(All files in `paper/` have already passed contamination verification with `0` private sentences.)*
4. **arXiv Endorsement:** Confirm whether the submitter account is already endorsed for `cs.CL` or needs an endorser before Phase 3 upload.

---

## 3. Phase 1 — Repository Prep, `exporter.py` Fix, Commit & `v1.0.0` Tag

Execute in `c:\repos-benchmarks\ai-language-bench` (or Linux/macOS equivalent):

### Step 1.1 — Patch `ai_language_bench/exporter.py` for `v1.0.0`
- Exclude baseline files (`jf.name.startswith("baseline__")` or `data.get("model_id", "").startswith("baseline/")`) from `model_summaries`; load `baseline__expert_reference.json` separately into `baselines["expert_reference"]` and `tf_results["extra"]["baselines"]["expert_reference"]`.
- Add `boilerplate_stripped` to `tf_results["extra"]["baselines"]`.
- Populate `MODEL_DISPLAY_META` for all `v1.0.0` models:
  - `google/gemini-4-neon` -> `("Gemini 4 Neon (Medium)", "Google")`
  - `qwen/qwen4-max` -> `("Qwen4-Max (Medium)", "Alibaba")`
  - `anthropic/claude-haiku-5.5` -> `("Claude Haiku 5.5 (Medium)", "Anthropic")`
  - `openai/gpt-6.3-astra` -> `("GPT-6.3 Astra (Medium)", "OpenAI")`
  - `google/gemma-4-31b-it` -> `("Gemma 4 31B IT (Medium)", "Google")`
  - `anthropic/claude-sonnet-5.5` -> `("Claude Sonnet 5.5 (Medium)", "Anthropic")`
  - `anthropic/claude-opus-5.5` -> `("Claude Opus 5.5 (Medium)", "Anthropic")`
  - `openai/gpt-6.2-sol` -> `("GPT-6.2 Sol (Medium)", "OpenAI")`
  - `mistralai/mistral-large-4-0` -> `("Mistral Large 4 (Medium)", "Mistral")`
  - `openai/gpt-6-luna` -> `("GPT-6 Luna (Medium)", "OpenAI")`
  - `x-ai/grok-4.7` -> `("Grok 4.7 (Medium)", "xAI")`
  - `meta-llama/llama-4-maverick` -> `("Llama 4 Maverick (Medium)", "Meta")`
  - `z-ai/glm-5.4` -> `("GLM-5.4 (Medium)", "Zhipu")`
  - `google/gemini-3.8-flash` -> `("Gemini 3.8 Flash (Medium)", "Google")`
  - `deepseek/deepseek-v4-pro` -> `("DeepSeek V4 Pro (Medium)", "DeepSeek")`
- *(Optional enrichment)* Include sanitized ablation summaries from `paper/ablations/secondary_panel_v1.json`, `paper/ablations/spec_cap_1000_v1.json`, and `paper/analysis/v1_metrics.json` (`token_rcr`, `lofo_summary`, `anova`, `lambda_sensitivity`) inside `results/data/summary.json` if supported by the updated dashboard.
- Add/update a unit test in `tests/` verifying `export_tf_bundle_data` skips `baseline__expert_reference.json` from `rows` and formats all 15 model display names cleanly.

### Step 1.2 — Add Root `LICENSE` and Update `README.md`
- Create `LICENSE` at repo root with owner's chosen license (`MIT` or `Apache-2.0`).
- Update `README.md`:
  - Replace the `v0.1.0` 6-model table with the frozen `v1.0.0` 15-model leaderboard (`results/v1.0.0/LEADERBOARD.md`, noting `RCR_valid` for cap/truncation violators and `v1.0.0` baselines including `boilerplate_stripped = 1.079` and blind Expert Reference `CRC-1 = 1.481`).
  - Add the `v1.0.0` pre-run SHA-256 commitment link (`data/public/commitment_v1.0.0.json`) and keep `v0.1.0` linked as the retired pilot split.
  - Add CLI quickstart lines for `eval-spec` and `analyze`.
  - Link `paper/latex/main.tex`, `paper/HUMAN_BASELINE_PROTOCOL.md`, `paper/ARXIV_SUBMISSION_CHECKLIST.md`, and `docs/RELEASE_RUNBOOK_V1.0.0.md`.

### Step 1.3 — Pre-Commit Hygiene & Verification Gate
Run and require **100% pass**:
```powershell
python -m unittest discover -s tests -v
git status --ignored
git ls-files data/private/
```
Verify:
- All unit tests pass (`>= 30/30`).
- `git ls-files data/private/` outputs **nothing** (empty).
- `.env` is strictly untracked/ignored.
- No API keys (`sk-or-`, `sk-ant-`, `sk-proj-`, `AIza`) appear in any tracked or newly staged file.
- All text/code/JSON files use UTF-8 LF (`\n`).

### Step 1.4 — Commit, Push, and Tag `v1.0.0`
```powershell
git add LICENSE README.md ai_language_bench/ tests/ data/public/ results/v1.0.0/ docs/ paper/
git commit -m "Codebook Relay v1.0.0: 15-model benchmark release, ablations, and arXiv paper"
git push origin main
git tag -a v1.0.0 -m "Codebook Relay v1.0.0 benchmark & arXiv preprint release"
git push origin v1.0.0
```
Record the 40-char commit SHA (`$SHA = (git rev-parse HEAD).Trim()`).

---

## 4. Phase 2 — Tensor Factory (`tensorfactory.net`) `tf-v1.0.0` Bundle & Release

### Step 2.1 — Fetch Canonical Contract & Authoring Kit (Read-Only)
Per `AGENTS.md`, fetch the latest canonical contract before editing bundle surfaces:
```powershell
gh api -H "Accept: application/vnd.github.raw+json" repos/LostBee/tensor-factory/contents/contracts/tf-snapshot-v1/CONTRACT.md
gh api -H "Accept: application/vnd.github.raw+json" repos/LostBee/tensor-factory/contents/contracts/tf-snapshot-v1/AUTHORING_KIT.md
```

### Step 2.2 — Regenerate Sanitized Data JSONs (`exports/tf-snapshot/`)
```powershell
$SHA = (git rev-parse HEAD).Trim()
python -m ai_language_bench --version 1.0.0 export --commit $SHA --date 2026-12-20
```
Confirm `exports/tf-snapshot/bundle-manifest.json` has:
- `"schema": "tf-bundle/2"`
- `"benchmark": "ai-language-bench"`
- `"setVersion": "v1.0.0"`
- `"commit": "<40-char HEAD SHA>"`
- `results/data/results.json` has strictly **15 model rows** (`n: 100`), with `baseline/expert_reference` under `extra.baselines`, NOT mixed into `rows`.

### Step 2.3 — Update Publication Surfaces in `exports/tf-snapshot/`
Update the four surfaces to reflect `v1.0.0` (strictly omitting `number:` in frontmatter, zero external URLs, wrapping internal links with `url('/...')`, LF-only UTF-8):
1. `exports/tf-snapshot/hub/index.md` — Update `dashboardIntro`, `dashboardCaption`, and prose from `v0.1.0` (60 items, 6 models) to `v1.0.0` (100 items: 50 core + 30 hidden + 20 naturalistic, 15 models across 9 labs, `boilerplate_stripped = 1.079`, `CRC-1 = 1.481`).
2. `exports/tf-snapshot/methodology/index.mdx` — Update to `v1.0.0` (18 diverse/passive templates, decoupled `modality`/`tense`, `SLOT_P_MAX_V1`, 20 naturalistic holdouts, 25 anchors, symmetric 3-lab LOFO, BPE Token-RCR, Design K, Panel 2 transfer).
3. `exports/tf-snapshot/results/index.mdx` — Update frontmatter (`setVersion: "v1.0.0"`, `commit`, `date`, `models` list of all 15 models; remove `stamp: Preliminary` or update per contract) and write the `v1.0.0` findings:
   - `Gemini 4 Neon` #1 (`1.481` P1 / `1.553` P2), open-weight `Qwen4-Max` #2 (`1.333`), `Claude Haiku 5.5` #3 (`1.309`, `68.6%` Full-Rec, `$0.09`), `Gemma 4 31B` #5 (`1.246`, `$0.078`).
   - Anthropic inverse scaling on Panel 1 (`Haiku > Sonnet > Opus`) reversing on Panel 2 (`Opus 1.390`, `+0.195` RCR, Full-Rec `36.8% -> 73.6%`, `#7 -> #2` among models) — *"Pedagogical Curse of Knowledge"*.
   - BPE Symbol Tax (`1.49x-1.61x` across 4 tokenizers, `-0.27` to `-0.31` RCR).
   - Design K `3,000 -> 1,000`-char spec cap (`Neon -0.059` vs `Qwen4-Max -0.110` / `Astra -0.139`).
   - Zero own-family bias (symmetric 3-lab LOFO) and `0 / 1,441` frozen `v1.0.0` shared failures `>= 50%`.
4. `exports/tf-snapshot/results/components/BenchmarkDashboard.astro` & `CodebookDashboard.tsx` — Update default caption (`v1.0.0`, 15 models x 5 runs x 100 items), ensure provider filter pills handle all 9 providers cleanly, display `naturalistic_rcr` alongside core/hidden, and keep zero external network calls or unapproved npm imports.

### Step 2.4 — Commit Bundle, Package Tarball & Publish `tf-v1.0.0` GitHub Release
```powershell
# Commit updated exports/tf-snapshot/ first so HEAD matches bundle-manifest.json!
git add exports/tf-snapshot/
git commit -m "Export Tensor Factory tf-bundle/2 snapshot for Codebook Relay v1.0.0"
$SHA = (git rev-parse HEAD).Trim()
# Re-stamp bundle-manifest.json commit to match the pushed HEAD SHA if required by validate.mjs:
python -m ai_language_bench --version 1.0.0 export --commit $SHA --date 2026-12-20
git add exports/tf-snapshot/bundle-manifest.json exports/tf-snapshot/results/data/ exports/tf-snapshot/methodology/data/
git commit --amend --no-edit
# Note: commit SHA changes on --amend; if validate.mjs checks commit == tagged repo commit,
# push the code commit first, stamp that exact SHA in bundle-manifest.json without amending code,
# or confirm CONTRACT.md's exact commit-matching rule before running gh release create.
git push origin main

tar -czf exports/tf-snapshot.tar.gz -C exports/tf-snapshot .
gh release create tf-v1.0.0 exports/tf-snapshot.tar.gz `
  --title "Tensor Factory bundle: AI Language Bench v1.0.0" `
  --notes "Sanitized tf-bundle/2 publication bundle for Codebook Relay v1.0.0 (15 models x 5 runs on 100 held-out items + Panel 2, Design K, and BPE Symbol Tax analyses)."
```

### Step 2.5 — Verify Automated Dispatch & Preview PR
```powershell
gh run list --workflow notify-tensor-factory.yml --limit 5
gh run watch
```
Confirm **Notify Tensor Factory** passes green (bundle validation, Astro/TS/ESLint/Privacy/Budget checks) and report the auto-opened `tensor-factory` PR and live preview URL (`https://preview.tensorfactory.net/pr-<n>/`) to the owner for merge approval.

---

## 5. Phase 3 — arXiv Preprint Compilation & Upload (`cs.CL` / `cs.AI`)

Detailed commands live in `paper/ARXIV_SUBMISSION_CHECKLIST.md`. Execution order:

1. **Insert owner-approved author metadata** in `paper/latex/main.tex` (replacing `Codebook Relay Contributors` and optionally citing the tagged `v1.0.0` commit SHA in Section 3.2).
2. **Compile PDF & generate `main.bbl`:**
   - **If local TeXLive (`pdflatex` + `bibtex`) or `tectonic` is available:**
     ```powershell
     cd paper\latex
     pdflatex -interaction=nonstopmode main.tex
     bibtex main
     pdflatex -interaction=nonstopmode main.tex
     pdflatex -interaction=nonstopmode main.tex
     ```
   - **If no local LaTeX compiler is installed:** Upload `paper/arxiv_source.tar.gz` to Overleaf (`pdfLaTeX`), verify 0 errors / 0 `[?]` / 0 overfull `\hbox` table overflows, inspect all pages and Figures 1-5 visually, and download `output.bbl` -> `paper/latex/main.bbl`.
3. **Rebuild final arXiv upload tarball (including `main.bbl`):**
   ```powershell
   tar -czf paper/arxiv_source.tar.gz -C paper/latex main.tex references.bib main.bbl sections figures
   ```
   Verify archive contains strictly top-level `main.tex`, `references.bib`, `main.bbl`, `sections/*.tex`, and `figures/*.pdf` (no `.aux`, `.log`, `.out`, `.pdf` manuscript, or private files).
4. **Submit to arXiv:**
   - Primary category: **`cs.CL`** (*Computation and Language*); cross-list: **`cs.AI`** (*Artificial Intelligence*).
   - License: **CC BY 4.0** (recommended for open benchmarks).
   - Suggested Comments: `Preprint; code, deterministic normalizer, unit tests, and pre-run SHA-256 dataset commitments at https://github.com/LostBee/ai-language-bench (dataset v1.0.0).`
   - Visually verify arXiv's generated PDF preview page-by-page before final submission.
5. **Post-announcement back-link:** Once arXiv assigns `arXiv:XXXX.XXXXX`, add the arXiv badge/link to `README.md` and include it in the next `tf-*` Tensor Factory bundle update.

---

## 6. Phase 4 — Post-Launch Backlog (Optional `v1.1` / `v2.0`)

Do NOT execute these during the `v1.0.0` release unless explicitly requested:

1. **Retire `v0.1.0` publicly as an open audit dataset:** Publish the retired `v0.1.0` sentences and 30 archived specs/messages on a separate GitHub Release or Hugging Face Dataset so external researchers can inspect concrete invented codebooks while `v1.0.0` remains private.
2. **Human baseline (`arXiv v2` / conference submission):** Execute `paper/HUMAN_BASELINE_PROTOCOL.md` with 3-5 blind human participants via `python -m ai_language_bench --version 1.0.0 eval-spec --spec-file ...` (Mode A) and `--version 1.0.0-anchor25` (Mode B).
3. **Epoch AI Benchmark Review:** Submit the tagged `v1.0.0` repo + arXiv preprint + NDA access instructions for `data/private/test_v1.0.0.json` to target Epoch's **Verified** tier.
4. **Ongoing model additions & `v2.0` extensions:** Evaluate newly released frontier models on the frozen `v1.0.0` split, or implement deferred `DECISIONS.md` extensions (`Track G` iterative revision, `Design H` noisy channel, `Design J` multilingual interlingua).

---

## 7. Exit Criteria (Definition of Done)

- [ ] `ai_language_bench/exporter.py` excludes `baseline__*.json` from `tf-results/1` `rows` and maps all 15 `v1.0.0` models cleanly; all unit tests pass.
- [ ] Root `LICENSE` exists; `README.md` updated to `v1.0.0`; `git ls-files data/private/` is empty; `v1.0.0` committed, pushed, and tagged.
- [ ] `exports/tf-snapshot/` updated to `v1.0.0` (`tf-bundle/2`, LF-only UTF-8, zero PII/secrets/private items), `tf-v1.0.0` GitHub Release published, and **Notify Tensor Factory** workflow passes with a live preview PR URL.
- [ ] `paper/latex/main.tex` updated with owner's author block, compiled cleanly to PDF with zero warnings/overflows, and `paper/arxiv_source.tar.gz` (with `main.bbl`) uploaded to arXiv `cs.CL` / `cs.AI`.

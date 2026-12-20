# Codebook Relay — arXiv Submission Checklist (`cs.CL` / `cs.AI`)

This turnkey checklist guides the author from the frozen `paper/latex/` source tree and `paper/arxiv_source.tar.gz` bundle to a clean, reproducible arXiv preprint submission.

---

## 1. Replace Anonymous Author & Metadata Placeholders

Edit [`paper/latex/main.tex`](latex/main.tex):
- [ ] Replace `Codebook Relay Contributors` in `\author{...}` with your real author name(s), affiliation(s), and contact email(s).
- [ ] Confirm the repository URL (`https://github.com/LostBee/ai-language-bench`) and update `\date{...}` if desired.
- [ ] *(Optional)* Once `v1.0.0` is tagged on GitHub, add the exact 40-char git commit SHA alongside the frozen dataset commitment hash (`77ee57424a992891476104f5cc643edef0bb92fd595588d5a74bbfe2d39951af`) in Section 3.2.

---

## 2. Compile & Visually Inspect the PDF

The ready-to-upload source archive **`paper/arxiv_source.tar.gz`** contains ONLY top-level `main.tex`, `references.bib`, `sections/*.tex`, and `figures/*.pdf` (using strictly standard TeXLive / arXiv-safe packages).

### Option A — Overleaf (Zero Local Install)
1. Upload `paper/arxiv_source.tar.gz` directly via **New Project → Upload Project** on Overleaf.
2. Confirm compiler is set to **pdfLaTeX** (TeX Live 2024/2025) and click **Recompile**.
3. Verify zero LaTeX errors, zero `[?]` undefined citations or references, zero overfull table boxes overflowing margins (especially Tables 1, 3, 4, 5, 7, and 9), and crisp vector rendering on Figures 1–5.
4. *(For arXiv AutoTeX with `natbib`:)* After compiling on Overleaf (or locally), arXiv accepts either `.tex` + `.bib` (if `.bbl` is included or AutoTeX runs BibTeX—note that **arXiv recommends including the generated `main.bbl` inside the upload tarball** when using `natbib`!). Download `main.bbl` from Overleaf's **Logs and output files → Other logs and files → `output.bbl`**, rename to `main.bbl`, and include it alongside `main.tex` in your final arXiv upload!

### Option B — Local TeXLive or Tectonic
```powershell
# Using TeXLive (pdflatex + bibtex)
cd paper\latex
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# Or single-binary Tectonic (auto-fetches packages & runs BibTeX)
cd paper\latex
tectonic --keep-intermediates main.tex
```
*(After editing `main.tex` with your real author block, rebuild the upload tarball cleanly from `paper/latex/`:)*
```powershell
tar -czf paper/arxiv_source.tar.gz -C paper/latex main.tex references.bib main.bbl sections figures
```
*(Omit `main.bbl` only if compiling fresh on Overleaf before generating `.bbl`.)*

---

## 3. arXiv Metadata, Categories & Endorsement

- [ ] **Primary category:** `cs.CL` (*Computation and Language*)
- [ ] **Cross-list category:** `cs.AI` (*Artificial Intelligence*)
- [ ] **License:** Select **CC BY 4.0** (recommended for open benchmarks) or arXiv perpetual non-exclusive license.
- [ ] **Comments field (suggested):** `Preprint; code, deterministic normalizer, unit tests, and pre-run SHA-256 dataset commitments at https://github.com/LostBee/ai-language-bench (dataset v1.0.0).`
- [ ] **First-time submitter endorsement:** If your arXiv account is not yet endorsed for `cs.CL`, request an endorsement code from an existing `cs.CL` author (or submit via an institutional email if eligible) prior to final upload.
- [ ] **Preview check:** Inspect arXiv's generated PDF preview page-by-page before clicking **Submit**.

---

## 4. Pre-Release GitHub Repository Hygiene

Before making the repository URL public in the arXiv abstract/paper:
- [ ] **Add an explicit `LICENSE` file** at the repository root (e.g., MIT or Apache-2.0 for code, CC-BY-4.0 for public dev data & sanitized reports).
- [ ] **Verify strict contamination & secret isolation:**
  ```powershell
  git status --ignored
  git ls-files data/private/
  ```
  Confirm `git ls-files data/private/` returns **empty** (zero private test sentences, value pools, seeds, raw runs, or `.cache/` files tracked) and confirm `.env` is strictly untracked/ignored.
- [ ] **Verify unit tests pass cleanly:**
  ```powershell
  python -m unittest discover -s tests -v
  ```
  Confirm `30/30` tests pass.
- [ ] **Tag the frozen release commit:**
  ```powershell
  git tag -a v1.0.0 -m "Codebook Relay v1.0.0 benchmark & arXiv preprint release"
  git push origin main --tags
  ```
- [ ] *(Optional Tensor Factory Hub update)* If publishing updated `v1.0.0` results to `tensorfactory.net`, run `python -m ai_language_bench --version 1.0.0 export` and follow [`docs/PUBLISHING_TENSORFACTORY.md`](../docs/PUBLISHING_TENSORFACTORY.md).

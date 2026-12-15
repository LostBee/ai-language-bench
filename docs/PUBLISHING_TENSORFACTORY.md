# Publishing AI Language Bench to `tensorfactory.net`

`ai-language-bench` publishes **both frozen data and full Tensor Factory pages/articles/charts** exclusively via immutable GitHub Releases (`tf-*` tags) using the **`tf-bundle/2`** contract. No local sibling `tensor-factory` checkout is required—this works identically from any machine.

Canonical references (owned by `LostBee/tensor-factory`):
- Contract: `contracts/tf-snapshot-v1/CONTRACT.md`
- Authoring kit (Lab Notebook tokens, house components, allowed packages, `BenchmarkDashboard.astro` template): `contracts/tf-snapshot-v1/AUTHORING_KIT.md`

---

## 1. Export Guarantees & Contamination Rules

- **Primary `tf-results/1` headline metric:** **Repair-adjusted Compression Ratio (RCR)** (`direction: "higher"`, averaged over 5 runs with hierarchical bootstrap 95% CI).
- **Companion diagnostics (`summary.json`):** Worst-run RCR, `pass^5`, full-recovery rate, code-only `RCR-det`, Track G revision gain (`RCR(G) - RCR(A)`), in-domain vs. hidden-domain RCR, and USD cost.
- **Zero contamination leakage:** Never include active-version private test sentences, hidden fact bundles, answer keys, private value pools, the 30-item cross-version anchor set, or private generator seeds in any release. Publish only pre-run hash commitments, public dev examples, and sanitized aggregates.
- **Frozen, sanitized format:** Every text/code/JSON/SVG file must be UTF-8, **LF-only (`\n`)**, `< 1 MB` soft / `< 2 MB` hard limit, zero PII/API keys/EXIF, zero external network URLs, and zero `provenance.json`. Large raw transcripts belong on separate archive GitHub Releases or Hugging Face Datasets.

---

## 2. Publication Bundle Layout (`exports/tf-snapshot/` — `tf-bundle/2`)

Include only the surfaces you are creating or updating in a given release:

```text
exports/tf-snapshot/
├─ bundle-manifest.json             # schema: "tf-bundle/2", benchmark: "ai-language-bench", setVersion, commit
├─ hub/
│  └─ index.md                      # /benchmarks/ai-language-bench/: metadata, dashboardIntro/Caption, brief methodology
├─ methodology/
│  ├─ index.mdx                     # Full methodology essay (omit `number:` — tensor-factory owns entry numbers)
│  ├─ data/methodology.json         # Pipeline spec, pinned decoder/reader hashes, public dev items, commitment hash
│  └─ components/                   # Optional interactive walkthrough components
├─ results/
│  ├─ index.mdx                     # Full results report (omit `number:`)
│  ├─ data/
│  │  ├─ results.json               # tf-results/1 headline RCR table
│  │  └─ summary.json               # Full per-track/stratum/companion breakdown
│  └─ components/
│     ├─ BenchmarkDashboard.astro   # Auto-mounted full-width on /benchmarks/ai-language-bench/!
│     └─ *.tsx                      # Interactive rankings, RCR/fidelity/cost charts
└─ articles/
   └─ <slug>/                       # Optional companion essays/deep dives about results
      ├─ index.mdx
      └─ components/
```

---

## 3. Publishing Checklist

1. Confirm `ai-language-bench` is registered in `LostBee/tensor-factory` (`benchmarks.registry.json` + `src/content/benchmarks/ai-language-bench/index.md`) and `TF_DISPATCH_TOKEN` is set in this repo's GitHub Actions secrets.
2. Ensure tests pass, commits are pushed to `LostBee/ai-language-bench`, and `<sha>` matches `git rev-parse HEAD`.
3. Export/update `exports/tf-snapshot/` and verify `bundle-manifest.json` (`schema: "tf-bundle/2"`).
4. Package and publish a `tf-*` GitHub Release:
   ```bash
   tar -czf exports/tf-snapshot.tar.gz -C exports/tf-snapshot .
   gh release create tf-v1.0 exports/tf-snapshot.tar.gz \
     --title "Tensor Factory bundle: AI Language Bench v1.0" \
     --notes "Sanitized tf-bundle/2 publication bundle."
   ```
5. Confirm the **Notify Tensor Factory** workflow passes. `tensor-factory` automatically assigns/preserves entry numbers, hashes `data/provenance.json`, runs `astro check`, `eslint`, `check:content`, `build`, `check:privacy`, and `check:budget`, and opens a PR with a live preview at `https://preview.tensorfactory.net/pr-<n>/`.

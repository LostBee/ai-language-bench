# AI Language Bench (`ai-language-bench`) — Agent Guide (`AGENTS.md`)

This file is the **single source of truth** for AI agents working in `ai-language-bench` (working title: *Codebook Relay*).

## Strict Scope Boundary

- **You own:**
  1. Benchmark design (`sandbox/` while in proposal phase per `DECISIONS.md` D3), item generator, evaluation harness, decoder/reader pipeline, and tests.
  2. Authoring and updating this benchmark's full publication bundle (`exports/tf-snapshot/` using `tf-bundle/2`):
     - `hub/index.md` — the `/benchmarks/ai-language-bench/` page (frontmatter including `dashboardIntro`/`dashboardCaption` + concise methodology summary; `tensor-factory` auto-appends the "Read full methodology →" link).
     - `methodology/` — full methodology essay (`index.mdx`, `data/`, optional `components/`, `figures/`).
     - `results/` — results report (`index.mdx`, `data/results.json` [`tf-results/1`], `components/BenchmarkDashboard.astro` for interactive rankings & detailed charts auto-mounted on `/benchmarks/ai-language-bench/`, plus supporting charts/figures).
     - `articles/<slug>/` — any additional companion essays or deep-dive articles about the results.
- **You never touch `tensor-factory`:** Do **not** clone, edit, create entries in, or open PRs in `LostBee/tensor-factory`. Never assume `../tensor-factory` exists on this machine. Never set `number:` in `index.mdx`—`tensor-factory` assigns and preserves entry numbers automatically.
- **Canonical contract & authoring kit (one source of truth in `LostBee/tensor-factory`):**
  - Contract: `contracts/tf-snapshot-v1/CONTRACT.md`
  - Authoring kit (Lab Notebook CSS tokens, house MDX components, allowed npm packages, `url()` helper, `BenchmarkDashboard.astro` skeleton): `contracts/tf-snapshot-v1/AUTHORING_KIT.md`
  - *(From any PC, read it via `gh api -H "Accept: application/vnd.github.raw+json" repos/LostBee/tensor-factory/contents/contracts/tf-snapshot-v1/AUTHORING_KIT.md`.)*

## Current Phase Rule (`DECISIONS.md` D3)

- Until the project owner confirms the benchmark design is final, keep design documents and prototypes inside `sandbox/`.
- Once implementation begins, build the export CLI so it writes `exports/tf-snapshot/` conforming directly to `tf-bundle/2` (and `results/data/results.json` as `tf-results/1`).

## Safety, Contamination & Integrity Rules (Non-Negotiable)

- **Never commit or export** active-version private test sentences, hidden fact bundles, answer keys, private value pools, the private 30-item cross-version anchor set, or private generator seeds.
- Only publish pre-run hash commitments (for active versions), public dev items, sanitized specs/examples, and aggregate scores (`RCR`, `RCR-det`, worst-run `RCR`, `pass^5`, full-recovery rate, revision gain, cost).
- Never commit or export `.env`, API keys (`sk-or-`, `sk-ant-`, `sk-proj-`, `AIza`, etc.), email addresses, or personal names.
- Zero external network requests in MDX/Astro/React components (no CDN scripts, remote fonts, or `fetch('https://...')`). Always wrap internal site links with `url('/...')`.
- All exported text/code/JSON/SVG files must use **UTF-8 with LF (`\n`) line endings** (`< 1 MB` soft / `< 2 MB` hard limit per file) and zero EXIF/GPS metadata on images. Never include `provenance.json`.

## Publishing an Update to `tensorfactory.net`

Your job ends when a validated `tf-*` GitHub Release is published—`.github/workflows/notify-tensor-factory.yml` automatically validates your bundle against `tensor-factory`'s canonical `validate.mjs`, dispatches `tensor-factory`, runs full Astro/TS/ESLint/Privacy/Budget checks, and opens a PR with a live preview at `https://preview.tensorfactory.net/pr-<n>/`.

1. Ensure tests pass, your working tree is clean, and commits are pushed to `LostBee/ai-language-bench`.
2. Populate `exports/tf-snapshot/` with `bundle-manifest.json` plus whichever surfaces you created or updated (`hub/`, `methodology/`, `results/`, `articles/<slug>/`):
   ```json
   {
     "schema": "tf-bundle/2",
     "benchmark": "ai-language-bench",
     "setVersion": "<version>",
     "commit": "<40-char git rev-parse HEAD>"
   }
   ```
3. Package and publish a GitHub Release with a `tf-` tag prefix:
   ```bash
   tar -czf exports/tf-snapshot.tar.gz -C exports/tf-snapshot .
   gh release create tf-v1.0 exports/tf-snapshot.tar.gz \
     --title "Tensor Factory bundle: AI Language Bench v1.0" \
     --notes "Sanitized tf-bundle/2 publication bundle."
   ```
4. Confirm the **Notify Tensor Factory** GitHub Action passes. Stop there—review the preview URL on the automatically opened `tensor-factory` PR and merge when ready.

See [`docs/PUBLISHING_TENSORFACTORY.md`](docs/PUBLISHING_TENSORFACTORY.md) for export & bundle details.

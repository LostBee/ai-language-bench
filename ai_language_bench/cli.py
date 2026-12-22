"""Single-command CLI for AI Language Bench: Codebook Relay (`python -m ai_language_bench <command>`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from . import BENCHMARK_VERSION
from .analytics import run_full_offline_analysis
from .client import CachedLLMClient
from .config import (
    DEFAULT_CALL_TIMEOUT_S,
    DEFAULT_DECODERS,
    DEFAULT_DEV_COUNT,
    DEFAULT_MODEL_MAX_TOKENS,
    DEFAULT_MODEL_REASONING_EFFORT,
    DEFAULT_RUNS,
    DEFAULT_TEST_COUNT,
    DecoderSpec,
    WorkspacePaths,
)
from .exporter import export_tf_bundle_data
from .runner import (
    MockLLMClient,
    build_leaderboard_markdown,
    evaluate_custom_spec,
    evaluate_model,
    generate_datasets,
    load_datasets,
    rescore_saved_runs,
    run_live_baselines,
    run_offline_redteam_suite,
    validate_datasets,
)
from .schema import get_slot_p_max


def _make_decoders(panel_base_url: str | None) -> tuple[DecoderSpec, ...]:
    if not panel_base_url:
        return DEFAULT_DECODERS
    return tuple(
        DecoderSpec(
            family=d.family,
            model_id=d.model_id,
            hf_repo=d.hf_repo,
            base_url=panel_base_url,
            extra_body=d.extra_body,
            max_tokens=d.max_tokens,
        )
        for d in DEFAULT_DECODERS
    )


def _make_clients(paths: WorkspacePaths, *, mock: bool) -> tuple[Any, Any]:
    if mock:
        _, test_items = load_datasets(paths)
        by_sent = {it["sentence"]: it for it in test_items}
        m = MockLLMClient(by_sent)
        return m, m
    c_model = CachedLLMClient(cache_dir=paths.cache_dir)
    c_panel = CachedLLMClient(cache_dir=paths.cache_dir)
    return c_model, c_panel


def _resolve_spec_lift_runs(
    *,
    version: str,
    spec_lift_runs: int | None,
    spec_lift_all_runs: bool,
) -> int | None:
    """Resolve effective spec_lift_runs (None means all runs). Defaults to all runs for v1.0+, 1 for v0.*."""
    if spec_lift_all_runs:
        return None
    if spec_lift_runs is not None:
        return spec_lift_runs
    if str(version).lstrip("v").startswith("0."):
        return 1
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="codebook-relay",
        description="AI Language Bench: Codebook Relay (ai-language-bench): generate, validate, run, eval-spec, rescore, analyze, and report.",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root directory.")
    parser.add_argument("--version", default=BENCHMARK_VERSION, help="Benchmark dataset version.")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate public dev split, private test split, and SHA-256 commitment.")
    p_gen.add_argument("--test-count", type=int, default=DEFAULT_TEST_COUNT)
    p_gen.add_argument("--dev-count", type=int, default=DEFAULT_DEV_COUNT)
    p_gen.add_argument("--test-seed", type=int, default=994217)
    p_gen.add_argument("--dev-seed", type=int, default=202601)
    p_gen.add_argument("--hidden-count", type=int, default=None, help="Optional exact hidden-domain item count.")
    p_gen.add_argument("--pools", type=Path, default=None, help="Optional private test-pools JSON path (defaults to public demo pools).")
    p_gen.add_argument("--naturalistic-count", type=int, default=0, help="Number of naturalistic non-template holdout items (e.g. 20 for v1.0.0).")
    p_gen.add_argument("--naturalistic", type=Path, default=None, help="Optional naturalistic holdout items JSON path (defaults to built-in demo naturalistic items).")
    p_gen.add_argument("--anchor-count", type=int, default=0, help="Number of cross-version stratified anchor items to mark (e.g. 30 for v1.0.0).")

    p_val = sub.add_parser("validate", help="Run Plain-English and Paraphrase Ceiling Checks.")
    p_val.add_argument("--mock", action="store_true", help="Zero-cost mock dry run.")
    p_val.add_argument("--panel-base-url", default=None, help="Override OpenAI-compatible URL for decoder panel.")
    p_val.add_argument("--workers", type=int, default=8)

    p_base = sub.add_parser("baselines", help="Run offline red-team suite and optional live panel baselines.")
    p_base.add_argument("--offline-only", action="store_true")
    p_base.add_argument("--mock", action="store_true")
    p_base.add_argument("--panel-base-url", default=None)
    p_base.add_argument("--workers", type=int, default=8)
    p_base.add_argument("--spec-file", type=Path, default=None, help="Optional custom/human spec file to evaluate alongside baselines.")
    p_base.add_argument("--messages-file", type=Path, default=None, help="Optional pre-encoded JSONL/JSON messages file for --spec-file.")
    p_base.add_argument("--encoder-model", default=None, help="Optional encoder model when --spec-file is given without --messages-file.")
    p_base.add_argument("--label", default=None, help="Optional label for --spec-file evaluation.")

    p_spec = sub.add_parser("eval-spec", help="Evaluate a custom/human/expert reference spec on the locked decoder panel.")
    p_spec.add_argument("--spec-file", type=Path, required=True, help="Path to printable ASCII specification file (<= 3000 chars).")
    p_spec.add_argument("--messages-file", type=Path, default=None, help="Optional pre-encoded messages JSONL ({id, message}) or JSON map.")
    p_spec.add_argument("--encoder-model", default=None, help="Model ID to encode with the spec when --messages-file is omitted.")
    p_spec.add_argument("--label", default=None, help="Result label / save name (defaults to custom/<spec-stem>).")
    p_spec.add_argument("--runs", type=int, default=1, help="Number of encoding runs when using --encoder-model.")
    p_spec.add_argument("--spec-lift-runs", type=int, default=None, help="Number of runs for Spec Lift no-spec decoding.")
    p_spec.add_argument("--spec-lift-all-runs", action="store_true", help="Compute Spec Lift across all runs.")
    p_spec.add_argument("--max-tokens", type=int, default=DEFAULT_MODEL_MAX_TOKENS)
    p_spec.add_argument("--reasoning-effort", default=DEFAULT_MODEL_REASONING_EFFORT)
    p_spec.add_argument("--reasoning-max-tokens", type=int, default=0)
    p_spec.add_argument("--timeout", type=float, default=DEFAULT_CALL_TIMEOUT_S)
    p_spec.add_argument("--mock", action="store_true", help="Zero-cost mock dry run.")
    p_spec.add_argument("--model-base-url", default=None)
    p_spec.add_argument("--panel-base-url", default=None)
    p_spec.add_argument("--workers", type=int, default=8)

    p_run = sub.add_parser("run", help="Evaluate a model across N independent Track A runs.")
    p_run.add_argument("--model", required=True, help="OpenRouter/OpenAI-compatible model ID.")
    p_run.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p_run.add_argument("--spec-lift-runs", type=int, default=None, help="Number of runs for no-spec decoding (defaults to 1 on v0.*, all runs on v1.0+).")
    p_run.add_argument("--spec-lift-all-runs", action="store_true", help="Compute Spec Lift across ALL runs.")
    p_run.add_argument("--max-tokens", type=int, default=DEFAULT_MODEL_MAX_TOKENS, help="Total max_tokens per model call.")
    p_run.add_argument("--reasoning-effort", default=DEFAULT_MODEL_REASONING_EFFORT, help="Uniform reasoning effort (low/medium/high/none/default).")
    p_run.add_argument("--reasoning-max-tokens", type=int, default=0, help="Optional reasoning token cap (0 to omit).")
    p_run.add_argument("--timeout", type=float, default=DEFAULT_CALL_TIMEOUT_S, help="Per-call wall-clock timeout in seconds.")
    p_run.add_argument("--mock", action="store_true", help="Zero-cost mock dry run.")
    p_run.add_argument("--model-base-url", default=None)
    p_run.add_argument("--panel-base-url", default=None)
    p_run.add_argument("--workers", type=int, default=8)

    p_res = sub.add_parser("rescore", help="Re-decode archived model runs on a panel without re-calling tested model.")
    p_res.add_argument("--model", required=True, help="Model ID or slug with archived runs.")
    p_res.add_argument("--spec-lift-runs", type=int, default=None)
    p_res.add_argument("--spec-lift-all-runs", action="store_true", help="Compute Spec Lift across ALL archived runs.")
    p_res.add_argument("--mock", action="store_true")
    p_res.add_argument("--panel-base-url", default=None)
    p_res.add_argument("--workers", type=int, default=8)

    p_ana = sub.add_parser("analyze", help="Run publication-grade offline analytics on archived model runs.")
    p_ana.add_argument("--out", type=Path, default=None, help="Output analytics JSON path (defaults to results/v<ver>/analytics.json).")
    p_ana.add_argument("--no-write", action="store_true", help="Print analytics JSON to stdout without writing to disk.")
    p_ana.add_argument("--lambdas", default="1.0,1.25,1.5,2.0,3.0", help="Comma-separated lambda penalty values to sweep.")
    p_ana.add_argument("--n-boot", type=int, default=5000, help="Paired bootstrap replicates for pairwise significance tests.")
    p_ana.add_argument("--seed", type=int, default=42)
    p_ana.add_argument("--allow-hf-download", action="store_true", help="Allow downloading open-weight tokenizer.json files from HuggingFace Hub.")
    p_ana.add_argument("--tokenizer-file", action="append", default=[], help="Local HF tokenizer.json in `name=path` format (repeatable).")
    p_ana.add_argument("--models", default=None, help="Optional comma-separated model run directory slugs to include.")

    sub.add_parser("report", help="Build LEADERBOARD.md from sanitized aggregate result summaries.")

    p_exp = sub.add_parser("export", help="Export sanitized tf-bundle/2 data files to exports/tf-snapshot/.")
    p_exp.add_argument("--out", type=Path, default=None, help="Output bundle directory (defaults to exports/tf-snapshot).")
    p_exp.add_argument("--commit", default=None, help="Override 40-char git commit SHA in bundle-manifest.json.")
    p_exp.add_argument("--date", default="2026-12-15", help="Release date (YYYY-MM-DD).")

    args = parser.parse_args(argv)
    paths = WorkspacePaths(root=args.root, version=args.version)

    if args.cmd == "generate":
        commitment = generate_datasets(
            paths,
            test_count=args.test_count,
            dev_count=args.dev_count,
            test_seed=args.test_seed,
            dev_seed=args.dev_seed,
            hidden_count=args.hidden_count,
            pools_path=args.pools,
            naturalistic_count=args.naturalistic_count,
            naturalistic_path=args.naturalistic,
            anchor_count=args.anchor_count,
        )
        print(json.dumps(commitment, indent=2))
        return 0

    if args.cmd == "validate":
        _, panel_client = _make_clients(paths, mock=args.mock)
        rep = validate_datasets(
            paths,
            panel_client,
            decoders=_make_decoders(args.panel_base_url),
            max_workers=1 if args.mock else args.workers,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "majority_misses"}, indent=2))
        return 0 if rep["passed"] else 1

    if args.cmd == "baselines":
        if args.offline_only:
            _, test_items = load_datasets(paths)
            print(json.dumps(run_offline_redteam_suite(test_items, slot_p_max=get_slot_p_max(paths.version)), indent=2))
            return 0
        m_client, p_client = _make_clients(paths, mock=args.mock)
        res = run_live_baselines(
            paths,
            m_client,
            p_client,
            decoders=_make_decoders(args.panel_base_url),
            max_workers=1 if args.mock else args.workers,
        )
        if args.spec_file is not None:
            custom_summary = evaluate_custom_spec(
                paths,
                p_client,
                spec_path=args.spec_file,
                messages_path=args.messages_file,
                model_client=m_client,
                encoder_model=args.encoder_model or ("mock/encoder" if args.mock else None),
                label=args.label,
                decoders=_make_decoders(args.panel_base_url),
                max_workers=1 if args.mock else args.workers,
            )
            res["custom_spec"] = custom_summary["metrics"]
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "eval-spec":
        m_client, p_client = _make_clients(paths, mock=args.mock)
        if not args.mock:
            m_client.timeout_s = args.timeout
        effort = None if (not args.reasoning_effort or args.reasoning_effort.lower() == "default") else args.reasoning_effort
        r_max = args.reasoning_max_tokens if (args.reasoning_max_tokens and args.reasoning_max_tokens > 0) else None
        sl_runs = _resolve_spec_lift_runs(
            version=paths.version,
            spec_lift_runs=args.spec_lift_runs,
            spec_lift_all_runs=args.spec_lift_all_runs,
        )
        summary = evaluate_custom_spec(
            paths,
            p_client,
            spec_path=args.spec_file,
            messages_path=args.messages_file,
            model_client=m_client,
            encoder_model=args.encoder_model or ("mock/encoder" if args.mock and args.messages_file is None else None),
            label=args.label,
            runs=args.runs,
            spec_lift_runs=sl_runs,
            decoders=_make_decoders(args.panel_base_url),
            max_workers=1 if args.mock else args.workers,
            model_base_url=args.model_base_url,
            max_tokens=args.max_tokens,
            reasoning_effort=None if r_max else effort,
            reasoning_max_tokens=r_max,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "run":
        m_client, p_client = _make_clients(paths, mock=args.mock)
        if not args.mock:
            m_client.timeout_s = args.timeout
        effort = None if (not args.reasoning_effort or args.reasoning_effort.lower() == "default") else args.reasoning_effort
        r_max = args.reasoning_max_tokens if (args.reasoning_max_tokens and args.reasoning_max_tokens > 0) else None
        sl_runs = _resolve_spec_lift_runs(
            version=paths.version,
            spec_lift_runs=args.spec_lift_runs,
            spec_lift_all_runs=args.spec_lift_all_runs,
        )
        summary = evaluate_model(
            paths,
            m_client,
            p_client,
            args.model,
            runs=args.runs,
            spec_lift_runs=sl_runs,
            decoders=_make_decoders(args.panel_base_url),
            max_workers=1 if args.mock else args.workers,
            model_base_url=args.model_base_url,
            max_tokens=args.max_tokens,
            reasoning_effort=None if r_max else effort,
            reasoning_max_tokens=r_max,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "rescore":
        _, p_client = _make_clients(paths, mock=args.mock)
        sl_runs = _resolve_spec_lift_runs(
            version=paths.version,
            spec_lift_runs=args.spec_lift_runs,
            spec_lift_all_runs=args.spec_lift_all_runs,
        )
        summary = rescore_saved_runs(
            paths,
            p_client,
            args.model,
            decoders=_make_decoders(args.panel_base_url),
            spec_lift_runs=sl_runs,
            max_workers=1 if args.mock else args.workers,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "analyze":
        lambdas = tuple(float(x.strip()) for x in args.lambdas.split(",") if x.strip())
        tok_files: dict[str, Path] = {}
        for spec_str in args.tokenizer_file:
            if "=" in spec_str:
                k, v = spec_str.split("=", 1)
                tok_files[k.strip()] = Path(v.strip())
            else:
                p = Path(spec_str.strip())
                tok_files[p.stem] = p
        slugs = [s.strip() for s in args.models.split(",") if s.strip()] if args.models else None
        out_path = None if args.no_write else (args.out or (paths.results_dir / "analytics.json"))
        report = run_full_offline_analysis(
            paths,
            lambdas=lambdas,
            n_boot=args.n_boot,
            seed=args.seed,
            allow_hf_download=args.allow_hf_download,
            tokenizer_files=tok_files or None,
            model_slugs=slugs,
            out_path=out_path,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "report":
        md = build_leaderboard_markdown(paths)
        print(md)
        return 0

    if args.cmd == "export":
        info = export_tf_bundle_data(
            paths,
            out_dir=args.out,
            commit=args.commit,
            release_date=args.date,
        )
        print(json.dumps(info, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

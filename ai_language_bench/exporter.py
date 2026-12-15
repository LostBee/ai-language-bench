"""Sanitized tf-bundle/2 data exporter for tensorfactory.net (zero private data, LF-only UTF-8)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import WorkspacePaths

MODEL_DISPLAY_META: dict[str, tuple[str, str]] = {
    "google/gemini-4-neon": ("Gemini 4 Neon (Medium)", "Google"),
    "anthropic/claude-opus-5.5": ("Claude Opus 5.5 (Medium)", "Anthropic"),
    "google/gemini-4-carbon": ("Gemini 4 Carbon (Medium)", "Google"),
    "anthropic/claude-fable-5.2": ("Claude Fable 5.2 (Medium)", "Anthropic"),
    "openai/gpt-6.3-astra": ("GPT-6.3 Astra (Medium)", "OpenAI"),
    "openai/gpt-6.2-sol": ("GPT-6.2 Sol (Medium)", "OpenAI"),
}


def _display_name_and_provider(model_id: str) -> tuple[str, str]:
    if model_id in MODEL_DISPLAY_META:
        return MODEL_DISPLAY_META[model_id]
    prefix, _, rest = model_id.partition("/")
    provider = prefix.capitalize() if prefix else "Unknown"
    pretty = rest.replace("-", " ").title() if rest else model_id
    return f"{pretty} (Medium)", provider


def _git_head_sha(root: Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True
        ).strip()
        if len(sha) == 40:
            return sha.lower()
    except Exception:
        pass
    return "0" * 40


def _write_lf_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    path.write_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


def export_tf_bundle_data(
    paths: WorkspacePaths,
    *,
    out_dir: Path | None = None,
    commit: str | None = None,
    release_date: str = "2026-12-15",
) -> dict[str, Any]:
    """Export sanitized tf-bundle/2 manifest + methodology/results JSON data files.

    Never reads or exports data/private/ (active test items, private pools, seeds, or raw runs).
    """
    bundle_dir = out_dir if out_dir is not None else (paths.root / "exports" / "tf-snapshot")
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Load strictly public/sanitized inputs only.
    commitment = json.loads(paths.commitment_path.read_text(encoding="utf-8"))
    dev_items = json.loads(paths.dev_path.read_text(encoding="utf-8"))
    validation = json.loads((paths.results_dir / "validation.json").read_text(encoding="utf-8"))
    baselines = json.loads((paths.results_dir / "baselines.json").read_text(encoding="utf-8"))

    model_summaries: list[dict[str, Any]] = []
    for jf in sorted(paths.results_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if data.get("schema") == "codebook-relay-result/1":
            model_summaries.append(data)
    if not model_summaries:
        raise FileNotFoundError(f"No model summaries found in {paths.results_dir}")
    model_summaries.sort(key=lambda d: d["metrics"]["rcr_mean"], reverse=True)

    sha = (commit or _git_head_sha(paths.root)).lower()
    set_version = f"v{paths.version}"
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. bundle-manifest.json (tf-bundle/2)
    manifest = {
        "schema": "tf-bundle/2",
        "benchmark": "ai-language-bench",
        "kind": "bundle",
        "setVersion": set_version,
        "commit": sha,
        "exportedAt": exported_at,
        "notes": (
            f"Codebook Relay (ai-language-bench) {set_version} publication bundle: "
            f"{len(model_summaries)} frontier models x {model_summaries[0]['runs']} independent runs "
            f"on {commitment['test_count']} held-out items."
        ),
    }
    _write_lf_json(bundle_dir / "bundle-manifest.json", manifest)

    # 2. results/data/results.json (strict tf-results/1)
    tf_rows: list[dict[str, Any]] = []
    summary_models: list[dict[str, Any]] = []
    for rank, s in enumerate(model_summaries, start=1):
        m = s["metrics"]
        u = s["model_usage"]
        disp, provider = _display_name_and_provider(s["model_id"])
        lift_str = f"{m['spec_lift']:+.3f}" if m.get("spec_lift") is not None else "n/a"
        note = (
            f"{s['runs']} runs x {commitment['test_count']} items; "
            f"worst {m['rcr_worst_run']:.3f}; full-rec {m['full_recovery_rate'] * 100:.1f}%; "
            f"pass^5 {m['pass_at_k'] * 100:.1f}%; lift {lift_str}; "
            f"L/O {m['mean_raw_ratio']:.2f}; cost ${u['cost_usd']:.2f}"
        )
        tf_rows.append(
            {
                "model": disp,
                "value": round(float(m["rcr_mean"]), 3),
                "ci": [round(float(m["rcr_ci95_low"]), 3), round(float(m["rcr_ci95_high"]), 3)],
                "n": int(commitment["test_count"]),
                "note": note,
            }
        )
        summary_models.append(
            {
                "rank": rank,
                "model_id": s["model_id"],
                "display_name": disp,
                "provider": provider,
                "reasoning_effort": s.get("reasoning_effort", "medium"),
                "max_tokens": s.get("max_tokens", 65536),
                "runs": s["runs"],
                "metrics": m,
                "per_run_rcr": s["per_run_rcr"],
                "per_run_spec_chars": s["per_run_spec_chars"],
                "per_decoder_rcr": s["per_decoder_rcr"],
                "slot_accuracy": s["slot_accuracy"],
                "model_usage": u,
            }
        )

    tf_results = {
        "schema": "tf-results/1",
        "metric": "Repair-adjusted Compression Ratio (RCR)",
        "unit": "x",
        "direction": "higher",
        "rows": tf_rows,
        "extra": {
            "version": set_version,
            "date": release_date,
            "test_count": commitment["test_count"],
            "runs_per_model": model_summaries[0]["runs"],
            "lambda_penalty": 1.5,
            "commitment_sha256": commitment["test_sha256"],
            "baselines": {
                "plain_english": baselines["live_baselines"]["plain_english"]["rcr"],
                "empty": baselines["live_baselines"]["empty"]["rcr"],
                "shorthand_3line": baselines["live_baselines"]["shorthand_3line"]["rcr"],
            },
        },
    }
    _write_lf_json(bundle_dir / "results" / "data" / "results.json", tf_results)

    # 3. results/data/summary.json (rich sanitized companion dataset for BenchmarkDashboard)
    summary_payload = {
        "schema": "codebook-relay-tf-summary/1",
        "version": set_version,
        "date": release_date,
        "commit": sha,
        "test_count": commitment["test_count"],
        "dev_count": commitment["dev_count"],
        "runs_per_model": model_summaries[0]["runs"],
        "reasoning_effort": "medium",
        "lambda_penalty": 1.5,
        "spec_max_chars": 3000,
        "commitment_sha256": commitment["test_sha256"],
        "strata_counts": commitment["strata_counts"],
        "prior_balance": commitment["prior_balance"],
        "decoder_panel": commitment["decoder_panel"],
        "validation": validation,
        "baselines": baselines["live_baselines"],
        "offline_redteam": baselines["offline_redteam"],
        "models": summary_models,
    }
    _write_lf_json(bundle_dir / "results" / "data" / "summary.json", summary_payload)

    # 4. methodology/data/methodology.json (public spec + commitment + validation + sample dev items)
    sample_dev = [
        {
            "id": it["id"],
            "sentence": it["sentence"],
            "plain_facts": it.get("plain_facts", []),
            "english_bytes": len(it["sentence"].encode("utf-8")),
        }
        for it in dev_items[:6]
    ]
    methodology_payload = {
        "schema": "codebook-relay-methodology/1",
        "version": set_version,
        "date": release_date,
        "commitment": commitment,
        "scoring": {
            "metric": "Repair-adjusted Compression Ratio (RCR)",
            "lambda_penalty": 1.5,
            "spec_max_chars": 3000,
            "message_encoding": "single-line printable ASCII (0x20-0x7E)",
            "decoder_temperature": 0.0,
            "design_temperature": 0.7,
            "universal_slots": 16,
            "majority_rule": "2-of-3 open-weight decoders from 3 distinct labs",
        },
        "validation": validation,
        "offline_redteam": baselines["offline_redteam"],
        "live_baselines": baselines["live_baselines"],
        "public_dev_samples": sample_dev,
    }
    _write_lf_json(bundle_dir / "methodology" / "data" / "methodology.json", methodology_payload)

    return {
        "bundle_dir": str(bundle_dir),
        "manifest": manifest,
        "model_count": len(summary_models),
        "files_written": [
            "bundle-manifest.json",
            "results/data/results.json",
            "results/data/summary.json",
            "methodology/data/methodology.json",
        ],
    }

"""Sanitized tf-bundle/2 data exporter for tensorfactory.net (zero private data, LF-only UTF-8)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import WorkspacePaths

MODEL_DISPLAY_META: dict[str, tuple[str, str]] = {
    # v1.0.0 15-model sweep (9 providers)
    "google/gemini-4-neon": ("Gemini 4 Neon (Medium)", "Google"),
    "qwen/qwen4-max": ("Qwen4-Max (Medium)", "Alibaba"),
    "anthropic/claude-haiku-5.5": ("Claude Haiku 5.5 (Medium)", "Anthropic"),
    "openai/gpt-6.3-astra": ("GPT-6.3 Astra (Medium)", "OpenAI"),
    "google/gemma-4-31b-it": ("Gemma 4 31B IT (Medium)", "Google"),
    "anthropic/claude-sonnet-5.5": ("Claude Sonnet 5.5 (Medium)", "Anthropic"),
    "anthropic/claude-opus-5.5": ("Claude Opus 5.5 (Medium)", "Anthropic"),
    "anthropic/claude-opus-5.6": ("Claude Opus 5.6 (Medium)", "Anthropic"),
    "openai/gpt-6.2-sol": ("GPT-6.2 Sol (Medium)", "OpenAI"),
    "mistralai/mistral-large-4-0": ("Mistral Large 4 (Medium)", "Mistral"),
    "openai/gpt-6-luna": ("GPT-6 Luna (Medium)", "OpenAI"),
    "x-ai/grok-4.7": ("Grok 4.7 (Medium)", "xAI"),
    "meta-llama/llama-4-maverick": ("Llama 4 Maverick (Medium)", "Meta"),
    "z-ai/glm-5.4": ("GLM-5.4 (Medium)", "Zhipu"),
    "google/gemini-3.8-flash": ("Gemini 3.8 Flash (Medium)", "Google"),
    "deepseek/deepseek-v4-pro": ("DeepSeek V4 Pro (Medium)", "DeepSeek"),
    # Retired v0.1.0 pilot-only models
    "google/gemini-4-carbon": ("Gemini 4 Carbon (Medium)", "Google"),
    "anthropic/claude-fable-5.2": ("Claude Fable 5.2 (Medium)", "Anthropic"),
}


def _is_baseline_result(path: Path, data: dict[str, Any]) -> bool:
    model_id = str(data.get("model_id", ""))
    return path.name.startswith("baseline__") or model_id.startswith("baseline/")


def _load_optional_v1_ablations(root: Path, version: str) -> dict[str, Any] | None:
    """Load compact, strictly sanitized ablation summaries for v1.0.0 if present."""
    if not str(version).lstrip("v").startswith("1."):
        return None
    abl_dir = root / "paper" / "ablations"
    out: dict[str, Any] = {}

    sec_path = abl_dir / "secondary_panel_v1.json"
    if sec_path.exists():
        raw = json.loads(sec_path.read_text(encoding="utf-8"))
        sec_models: dict[str, Any] = {}
        for _, entry in raw.get("models", {}).items():
            mid = entry.get("model_id")
            if not mid or str(mid).startswith("baseline/"):
                continue
            p = entry.get("primary", {})
            s = entry.get("secondary", {})
            sec_models[mid] = {
                "primary_rcr": round(float(p["rcr_mean"]), 4),
                "secondary_rcr": round(float(s["rcr_mean"]), 4),
                "delta_rcr": round(float(s["rcr_mean"]) - float(p["rcr_mean"]), 4),
                "secondary_ci95_low": round(float(s["rcr_ci95_low"]), 4),
                "secondary_ci95_high": round(float(s["rcr_ci95_high"]), 4),
                "primary_full_rec": round(float(p["full_recovery_rate"]), 4),
                "secondary_full_rec": round(float(s["full_recovery_rate"]), 4),
                "delta_full_rec": round(
                    float(s["full_recovery_rate"]) - float(p["full_recovery_rate"]), 4
                ),
            }
        out["secondary_panel"] = {
            "panel": [
                {
                    "family": d.get("family"),
                    "model_id": d.get("model_id"),
                    "hf_repo": d.get("hf_repo"),
                }
                for d in raw.get("secondary_panel", [])
            ],
            "ceiling": raw.get("ceiling", {}),
            "models": sec_models,
        }

    cap_path = abl_dir / "spec_cap_1000_v1.json"
    if cap_path.exists():
        raw = json.loads(cap_path.read_text(encoding="utf-8"))
        cap_models: dict[str, Any] = {}
        for mid, entry in raw.get("models", {}).items():
            c1 = entry.get("cap_1000", {})
            c3 = entry.get("cap_3000", {})
            chars = c1.get("spec_chars") or []
            cap_models[mid] = {
                "rcr_3000": round(float(c3["rcr_mean"]), 4),
                "rcr_1000": round(float(c1["rcr_mean"]), 4),
                "delta_rcr": round(float(c1["rcr_mean"]) - float(c3["rcr_mean"]), 4),
                "full_rec_3000": round(float(c3["full_recovery_rate"]), 4),
                "full_rec_1000": round(float(c1["full_recovery_rate"]), 4),
                "delta_full_rec": round(
                    float(c1["full_recovery_rate"]) - float(c3["full_recovery_rate"]), 4
                ),
                "mean_spec_chars_1000": round(sum(chars) / len(chars)) if chars else 0,
                "runs_1000": int(c1.get("n_runs", 3)),
            }
        out["spec_cap_1000"] = {
            "spec_max_chars": int(raw.get("spec_max_chars_ablation", 1000)),
            "models": cap_models,
        }

    return out or None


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
    expert_reference: dict[str, Any] | None = None
    for jf in sorted(paths.results_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if data.get("schema") != "codebook-relay-result/1":
            continue
        if _is_baseline_result(jf, data):
            if jf.name == "baseline__expert_reference.json" or data.get("model_id") == "baseline/expert_reference":
                expert_reference = data
            continue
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
            f"AI Language Bench: Codebook Relay ({set_version}) publication bundle: "
            f"{len(model_summaries)} models x {model_summaries[0]['runs']} independent runs "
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

    live_baselines_copy = dict(baselines["live_baselines"])
    tf_extra_baselines: dict[str, Any] = {
        "plain_english": live_baselines_copy["plain_english"]["rcr"],
        "empty": live_baselines_copy["empty"]["rcr"],
        "shorthand_3line": live_baselines_copy["shorthand_3line"]["rcr"],
    }
    if "boilerplate_stripped" in live_baselines_copy:
        tf_extra_baselines["boilerplate_stripped"] = live_baselines_copy["boilerplate_stripped"]["rcr"]

    expert_summary_obj: dict[str, Any] | None = None
    if expert_reference is not None:
        em = expert_reference["metrics"]
        tf_extra_baselines["expert_reference"] = round(float(em["rcr_mean"]), 4)
        live_baselines_copy["expert_reference"] = {
            "rcr": round(float(em["rcr_mean"]), 4),
            "nospec_rcr": em.get("nospec_rcr"),
            "spec_lift": em.get("spec_lift"),
            "mean_raw_ratio": em.get("mean_raw_ratio"),
            "fidelity": em.get("mean_weighted_fidelity"),
            "full_rec": em.get("full_recovery_rate"),
        }
        expert_summary_obj = {
            "model_id": expert_reference["model_id"],
            "display_name": "Blind Expert Reference (CRC-1)",
            "provider": "Baseline",
            "runs": expert_reference["runs"],
            "metrics": em,
            "per_run_rcr": expert_reference["per_run_rcr"],
            "per_run_spec_chars": expert_reference["per_run_spec_chars"],
            "per_decoder_rcr": expert_reference["per_decoder_rcr"],
            "slot_accuracy": expert_reference["slot_accuracy"],
            "model_usage": expert_reference["model_usage"],
        }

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
            "baselines": tf_extra_baselines,
        },
    }
    _write_lf_json(bundle_dir / "results" / "data" / "results.json", tf_results)

    # 3. results/data/summary.json (rich sanitized companion dataset for BenchmarkDashboard)
    summary_payload: dict[str, Any] = {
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
        "baselines": live_baselines_copy,
        "offline_redteam": baselines["offline_redteam"],
        "models": summary_models,
    }
    if expert_summary_obj is not None:
        summary_payload["expert_reference"] = expert_summary_obj
    ablations = _load_optional_v1_ablations(paths.root, paths.version)
    if ablations is not None:
        summary_payload["ablations"] = ablations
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
        "live_baselines": live_baselines_copy,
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

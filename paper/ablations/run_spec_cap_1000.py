"""Tight 1,000-char spec-cap ablation (Design K) for Codebook Relay v1.0.0.

Re-runs 4 models x 3 independent Track A runs on the frozen N=100 test set with the spec cap
lowered from 3,000 to 1,000 characters. The cap is enforced IN-PROCESS by patching
`SPEC_MAX_CHARS` in `ai_language_bench.prompts` (Call 1 prompt text) and
`ai_language_bench.scorer` (validate_spec used for the Call 1 repair check and final validity).
No files in `ai_language_bench/` are edited. Everything else (panel, p_max table, effort, tokens,
timeout, Run-1 Spec Lift) is identical to the main sweep.

Private runs -> data/private/runs/v1.0.0_cap1000/<slug>/ ; scratch summaries ->
data/private/results_cap1000/ ; sanitized aggregates -> paper/ablations/spec_cap_1000_v1.json.

Usage:
  python paper/ablations/run_spec_cap_1000.py --model <id> [--budget 1.0]   # one model
  python paper/ablations/run_spec_cap_1000.py --merge                       # build final JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ai_language_bench.prompts as prompts_mod  # noqa: E402
import ai_language_bench.scorer as scorer_mod  # noqa: E402
from ai_language_bench.client import CachedLLMClient  # noqa: E402
from ai_language_bench.config import DEFAULT_DECODERS, WorkspacePaths  # noqa: E402
from ai_language_bench.runner import evaluate_model, slugify_model  # noqa: E402

VERSION = "1.0.0"
CAP = 1000
MODELS = (
    "anthropic/claude-haiku-5.5",
    "qwen/qwen4-max",
    "openai/gpt-6.3-astra",
    "google/gemini-4-neon",
)
OUT_PATH = ROOT / "paper" / "ablations" / "spec_cap_1000_v1.json"
SCRATCH = ROOT / "data" / "private" / "results_cap1000"
METRIC_KEYS = (
    "rcr_mean", "rcr_ci95_low", "rcr_ci95_high", "rcr_worst_run", "pass_at_k",
    "full_recovery_rate", "mean_raw_ratio", "spec_lift", "nospec_rcr",
    "in_domain_rcr", "hidden_domain_rcr", "naturalistic_rcr", "lofo_rcr",
)

# --- in-process cap enforcement (no on-disk edits to the package) -----------------------
prompts_mod.SPEC_MAX_CHARS = CAP
scorer_mod.SPEC_MAX_CHARS = CAP


@dataclass
class CapPaths(WorkspacePaths):
    @property
    def runs_dir(self) -> Path:  # type: ignore[override]
        return self.private_data_dir / "runs" / f"v{self.version}_cap1000"

    @property
    def results_dir(self) -> Path:  # type: ignore[override]
        return SCRATCH


class BudgetClient(CachedLLMClient):
    """Cached client that aborts the model run once its cumulative gross spend exceeds a cap."""

    cap_usd: float = 1e9
    peers: tuple = ()

    def chat(self, *a, **k):
        out = super().chat(*a, **k)
        spent = self.total_cost_usd + sum(p.total_cost_usd for p in self.peers)
        if spent > self.cap_usd:
            raise RuntimeError(f"BUDGET_EXCEEDED {spent:.4f} > {self.cap_usd}")
        return out


def run_model(model_id: str, budget: float) -> None:
    assert scorer_mod.SPEC_MAX_CHARS == CAP and prompts_mod.SPEC_MAX_CHARS == CAP
    paths = CapPaths(root=ROOT, version=VERSION)
    paths.ensure_dirs()
    m = BudgetClient(cache_dir=paths.cache_dir)
    p = BudgetClient(cache_dir=paths.cache_dir)
    m.timeout_s = p.timeout_s = 600.0
    m.cap_usd = p.cap_usd = budget
    m.peers, p.peers = (p,), (m,)
    summary = evaluate_model(
        paths, m, p, model_id,
        runs=3, spec_lift_runs=1, decoders=DEFAULT_DECODERS, max_workers=8,
        max_tokens=65536, reasoning_effort="medium", reasoning_max_tokens=None,
    )
    spend = round(m.total_cost_usd + p.total_cost_usd, 6)
    (SCRATCH / f"{slugify_model(model_id)}__spend.json").write_text(
        json.dumps({"model_id": model_id, "gross_spend_usd": spend}) + "\n", encoding="utf-8")
    print(json.dumps({"model": model_id, "rcr_mean": summary["metrics"]["rcr_mean"], "spend": spend}))


def merge() -> None:
    paths = CapPaths(root=ROOT, version=VERSION)
    main = WorkspacePaths(root=ROOT, version=VERSION)
    out = {
        "schema": "codebook-relay-spec-cap-ablation/1",
        "version": VERSION,
        "design": "K: tight spec cap",
        "spec_max_chars_ablation": CAP,
        "spec_max_chars_main": 3000,
        "runs_ablation": 3,
        "runs_main": 5,
        "spec_lift_runs_ablation": 1,
        "reasoning_effort": "medium",
        "max_tokens": 65536,
        "models": {},
        "spend_usd_gross": 0.0,
    }
    for mid in MODELS:
        slug = slugify_model(mid)
        f = SCRATCH / f"{slug}.json"
        if not f.is_file():
            continue
        ab = json.loads(f.read_text(encoding="utf-8"))
        base = json.loads((main.results_dir / f"{slug}.json").read_text(encoding="utf-8"))
        runs = [json.loads(rf.read_text(encoding="utf-8"))
                for rf in sorted((paths.runs_dir / slug).glob("run_*.json"))]
        main_runs = [json.loads(rf.read_text(encoding="utf-8"))
                     for rf in sorted((main.runs_dir / slug).glob("run_*.json"))]
        sp = SCRATCH / f"{slug}__spend.json"
        spend = json.loads(sp.read_text(encoding="utf-8"))["gross_spend_usd"] if sp.is_file() else 0.0
        out["spend_usd_gross"] = round(out["spend_usd_gross"] + spend, 6)
        out["models"][mid] = {
            "cap_1000": {
                **{k: ab["metrics"].get(k) for k in METRIC_KEYS},
                "per_run_rcr": ab.get("per_run_rcr"),
                "valid_runs": sum(1 for r in runs if r.get("spec_valid")),
                "n_runs": len(runs),
                "spec_chars": [r["spec_chars"] for r in runs],
                "spec_valid": [bool(r.get("spec_valid")) for r in runs],
                "truncated_runs": ab["model_usage"].get("truncated_runs"),
                "repair_runs": ab["model_usage"].get("repair_runs"),
                "gross_spend_usd": spend,
            },
            "cap_3000": {
                **{k: base["metrics"].get(k) for k in METRIC_KEYS},
                "per_run_rcr": base.get("per_run_rcr"),
                "valid_runs": sum(1 for r in main_runs if r.get("spec_valid")),
                "n_runs": len(main_runs),
                "spec_chars": [r["spec_chars"] for r in main_runs],
            },
        }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} models={list(out['models'])} spend=${out['spend_usd_gross']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--budget", type=float, default=1.0, help="per-model gross spend cap (USD)")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge()
    elif a.model:
        run_model(a.model, a.budget)
    else:
        ap.error("--model or --merge required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

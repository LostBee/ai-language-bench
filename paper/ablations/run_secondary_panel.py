"""Secondary stronger decoder panel (24B-35B) rescore ablation for Codebook Relay v1.0.0.

Re-decodes ARCHIVED with-spec runs (zero calls to tested models, no no-spec Spec Lift) on a
second 3-lab open-weight panel and compares to the primary panel's published aggregates.
Writes ONLY sanitized aggregates to paper/ablations/secondary_panel_v1.json (idempotent).

Usage:  python paper/ablations/run_secondary_panel.py [--step ceiling|rescore|all] [--budget 4.5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_language_bench.client import CachedLLMClient, load_api_key  # noqa: E402
from ai_language_bench.config import OPENROUTER_BASE_URL, DecoderSpec, WorkspacePaths  # noqa: E402
from ai_language_bench.prompts import PLAIN_ENGLISH_SPEC, encode_plain_english  # noqa: E402
from ai_language_bench.runner import (  # noqa: E402
    _aggregate_model_summary,
    decode_panel,
    load_datasets,
    normalize_provider_family,
)
from ai_language_bench.schema import get_slot_p_max  # noqa: E402
from ai_language_bench.scorer import score_lofo, score_run  # noqa: E402

VERSION = "1.0.0"
OUT_PATH = ROOT / "paper" / "ablations" / "secondary_panel_v1.json"

SECONDARY_PANEL: tuple[DecoderSpec, ...] = (
    DecoderSpec(
        family="qwen",
        model_id="qwen/qwen4-35b-a3b",
        hf_repo="Qwen/Qwen4-35B-A3B",
        extra_body={"reasoning": {"effort": "none"}},
    ),
    DecoderSpec(
        family="google",
        model_id="google/gemma-4-31b-it",
        hf_repo="google/gemma-4-31b-it",
        extra_body={"reasoning": {"effort": "none"}},
    ),
    DecoderSpec(
        family="mistral",
        model_id="mistralai/mistral-small-3.2-24b-instruct",
        hf_repo="mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    ),
)


def probe_http(decoders) -> dict:
    """Direct (uncached) 1-token probes: confirm decoder params are accepted without silent fallback."""
    key = load_api_key("OPENROUTER_API_KEY")
    out = {}
    for d in decoders:
        payload = {
            "model": d.model_id,
            "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        payload.update(d.extra_body or {})
        r = httpx.post(
            OPENROUTER_BASE_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=60.0,
        )
        out[d.model_id] = {"http_status": r.status_code, "extra_body": d.extra_body}
    return out


def load_out() -> dict:
    if OUT_PATH.is_file():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return {
        "schema": "codebook-relay-secondary-panel/1",
        "version": VERSION,
        "secondary_panel": [d.to_manifest() for d in SECONDARY_PANEL],
        "ceiling": None,
        "models": {},
        "spend_usd_gross": 0.0,
    }


def save_out(o: dict) -> None:
    OUT_PATH.write_text(json.dumps(o, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def step_ceiling(client, paths, out) -> None:
    _, test_items = load_datasets(paths)
    ids = [d.model_id for d in SECONDARY_PANEL]
    p_table = get_slot_p_max(VERSION)
    plain = encode_plain_english(test_items)
    out["probe"] = probe_http(SECONDARY_PANEL)
    dec = decode_panel(client, PLAIN_ENGLISH_SPEC, test_items, plain, SECONDARY_PANEL)
    maj = score_run(test_items, plain, dec, ids, slot_p_max=p_table)
    per = {}
    for did in ids:
        s = score_run(test_items, plain, dec, [did], slot_p_max=p_table)
        per[did] = {
            "plain_fidelity": round(s.mean_weighted_fidelity, 4),
            "plain_full_recovery": round(s.full_recovery_rate, 4),
        }
    out["ceiling"] = {
        "plain_majority_rcr": round(maj.rcr, 4),
        "plain_majority_fidelity": round(maj.mean_weighted_fidelity, 4),
        "plain_majority_full_recovery": round(maj.full_recovery_rate, 4),
        "per_decoder": per,
        "passed_ge_98pct": maj.mean_weighted_fidelity >= 0.98,
    }
    out["spend_usd_gross"] = round(out["spend_usd_gross"] + client.total_cost_usd, 6)
    save_out(out)


def rescore_model(client, paths, test_items, slug: str):
    ids = [d.model_id for d in SECONDARY_PANEL]
    p_table = get_slot_p_max(VERSION)
    run_files = sorted((paths.runs_dir / slug).glob("run_*.json"))
    recs, scores, lofo = [], [], []
    for rf in run_files:
        rec = json.loads(rf.read_text(encoding="utf-8"))
        fam = normalize_provider_family(rec["model_id"])
        non_family = [d.model_id for d in SECONDARY_PANEL if d.family.lower() != fam]
        dec = decode_panel(
            client,
            rec["spec"] if rec.get("spec_valid", True) else None,
            test_items,
            rec["messages"],
            SECONDARY_PANEL,
        )
        scores.append(score_run(test_items, rec["messages"], dec, ids, slot_p_max=p_table))
        if len(non_family) == len(SECONDARY_PANEL) - 1:
            lofo.append(score_lofo(test_items, rec["messages"], dec, non_family, slot_p_max=p_table))
        recs.append(rec)
    return _aggregate_model_summary(
        version=VERSION,
        model_id=recs[0]["model_id"],
        decoders=SECONDARY_PANEL,
        run_records=recs,
        run_scores=scores,
        nospec_scores=[],
        lofo_scores=lofo,
    )


def rank_corr(out: dict) -> None:
    rows = [(s, m) for s, m in out["models"].items() if not s.startswith("baseline__")]
    if len(rows) < 3:
        out["rank_correlation"] = None
        return
    prim = [m["primary"]["rcr_mean"] for _, m in rows]
    sec = [m["secondary"]["rcr_mean"] for _, m in rows]
    sp = stats.spearmanr(prim, sec)
    kt = stats.kendalltau(prim, sec)
    out["rank_correlation"] = {
        "n_models": len(rows),
        "spearman_rho": round(float(sp.statistic), 4),
        "kendall_tau": round(float(kt.statistic), 4),
        "mean_abs_rcr_diff": round(float(np.mean(np.abs(np.array(prim) - np.array(sec)))), 4),
    }


def step_rescore(client, paths, out, budget: float) -> None:
    _, test_items = load_datasets(paths)
    done = set(out["models"])
    for res in sorted(paths.results_dir.glob("*.json")):
        slug = res.stem
        if slug in ("baselines", "validation") or slug in done:
            continue
        if not (paths.runs_dir / slug).is_dir():
            continue
        prim = json.loads(res.read_text(encoding="utf-8"))
        n_files = len(list((paths.runs_dir / slug).glob("run_*.json")))
        if n_files != prim["runs"]:
            continue  # incomplete / stale
        before = client.total_cost_usd
        sec = rescore_model(client, paths, test_items, slug)
        out["models"][slug] = {
            "model_id": prim["model_id"],
            "primary": {k: prim["metrics"].get(k) for k in (
                "rcr_mean", "rcr_ci95_low", "rcr_ci95_high", "rcr_worst_run",
                "full_recovery_rate", "pass_at_k", "lofo_rcr")},
            "secondary": {k: sec["metrics"].get(k) for k in (
                "rcr_mean", "rcr_ci95_low", "rcr_ci95_high", "rcr_worst_run",
                "full_recovery_rate", "pass_at_k", "lofo_rcr")},
            "secondary_per_decoder_rcr": sec["per_decoder_rcr"],
            "secondary_slot_accuracy": sec["slot_accuracy"],
        }
        out["spend_usd_gross"] = round(out["spend_usd_gross"] + client.total_cost_usd - before, 6)
        rank_corr(out)
        save_out(out)
        print(f"{slug}: primary {prim['metrics']['rcr_mean']} -> secondary {sec['metrics']['rcr_mean']} "
              f"(gross spend ${out['spend_usd_gross']:.4f})", flush=True)
        if out["spend_usd_gross"] > budget:
            print("BUDGET EXCEEDED - stopping", flush=True)
            return
    rank_corr(out)
    save_out(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["ceiling", "rescore", "all"])
    ap.add_argument("--budget", type=float, default=4.5)
    args = ap.parse_args()
    paths = WorkspacePaths(root=ROOT, version=VERSION)
    client = CachedLLMClient(cache_dir=paths.cache_dir)
    out = load_out()
    if args.step in ("ceiling", "all") and out.get("ceiling") is None:
        step_ceiling(client, paths, out)
        print(json.dumps({"probe": out["probe"], "ceiling": out["ceiling"],
                          "spend": out["spend_usd_gross"]}, indent=1), flush=True)
        if not out["ceiling"]["passed_ge_98pct"]:
            print("CEILING < 98%: not proceeding to rescore", flush=True)
            return 1
    if args.step in ("rescore", "all"):
        if out.get("ceiling") is None or not out["ceiling"]["passed_ge_98pct"]:
            print("run ceiling step first")
            return 1
        step_rescore(client, paths, out, args.budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

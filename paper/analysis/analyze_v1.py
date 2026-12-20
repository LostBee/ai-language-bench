#!/usr/bin/env python3
"""Reproducible v1.0.0 comprehensive quantitative analysis for Codebook Relay.

Reads (read-only; NEVER emits raw private sentences, paraphrases, seeds, or API keys):
  - data/private/test_v1.0.0.json
  - data/private/runs/v1.0.0/<model>/run_{1..5}.json (75 sweep runs + 1 expert ref run)
  - results/v1.0.0/*.json (15 sweep models, baselines.json, validation.json, baseline__expert_reference.json)
  - paper/ablations/secondary_panel_v1.json
  - paper/ablations/spec_cap_1000_v1.json
  - paper/analysis/v1_analytics_raw.json

Writes:
  - paper/analysis/v1_metrics.json (sanitized aggregate & structural metrics)
  - paper/analysis/v1_deep_dive.md (publication-ready markdown report)

Usage:
  python paper/analysis/analyze_v1.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_language_bench.config import DEFAULT_DECODERS, REPAIR_LAMBDA
from ai_language_bench.schema import get_slot_p_max
from ai_language_bench.scorer import score_run

V1_SLOT_P_MAX = get_slot_p_max("1.0.0")

SWEEP_MODELS: list[tuple[str, str]] = [
    ("google/gemini-4-neon", "google__gemini-4-neon"),
    ("qwen/qwen4-max", "qwen__qwen4-max"),
    ("anthropic/claude-haiku-5.5", "anthropic__claude-haiku-5.5"),
    ("openai/gpt-6.3-astra", "openai__gpt-6.3-astra"),
    ("google/gemma-4-31b-it", "google__gemma-4-31b-it"),
    ("anthropic/claude-sonnet-5.5", "anthropic__claude-sonnet-5.5"),
    ("anthropic/claude-opus-5.5", "anthropic__claude-opus-5.5"),
    ("openai/gpt-6.2-sol", "openai__gpt-6.2-sol"),
    ("mistralai/mistral-large-4-0", "mistralai__mistral-large-4-0"),
    ("openai/gpt-6-luna", "openai__gpt-6-luna"),
    ("x-ai/grok-4.7", "x-ai__grok-4.7"),
    ("meta-llama/llama-4-maverick", "meta-llama__llama-4-maverick"),
    ("z-ai/glm-5.4", "z-ai__glm-5.4"),
    ("google/gemini-3.8-flash", "google__gemini-3.8-flash"),
    ("deepseek/deepseek-v4-pro", "deepseek__deepseek-v4-pro"),
]

EXPERT_MODEL = ("baseline/expert_reference", "baseline__expert_reference")

TOKENIZER_SPECS = [
    ("qwen35_9b", "Qwen/Qwen3.5-9B", "Qwen3.5-9B decoder-native BPE"),
    (
        "ministral_8b",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "Ministral-3-8B decoder-native BPE",
    ),
    ("gpt4o_o200k", "Xenova/gpt-4o", "GPT-4o o200k_base BPE"),
    ("gpt2_50k", "gpt2", "GPT-2 classic BPE"),
]

SHORT_NAMES: dict[str, str] = {
    "baseline/expert_reference": "Expert Ref (blind)",
    "google/gemini-4-neon": "Gemini 4 Neon",
    "qwen/qwen4-max": "Qwen4-Max",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "openai/gpt-6.3-astra": "GPT-6.3 Astra",
    "google/gemma-4-31b-it": "Gemma 4 31B",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic/claude-opus-5.5": "Claude Opus 5.5",
    "openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "mistralai/mistral-large-4-0": "Mistral Large 4",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "x-ai/grok-4.7": "Grok 4.7",
    "meta-llama/llama-4-maverick": "Llama 4 Maverick",
    "z-ai/glm-5.4": "GLM-5.4",
    "google/gemini-3.8-flash": "Gemini 3.8 Flash",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
}

ALL_16_SLOTS = [
    "actor",
    "action",
    "object",
    "quantity",
    "unit",
    "recipient",
    "location",
    "time_rel",
    "time_val",
    "tense",
    "modality",
    "negated",
    "relation",
    "sub_subject",
    "sub_action",
    "sub_value",
]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_corr(xs: list[float], ys: list[float]) -> dict[str, Any]:
    n = len(xs)
    if n < 3 or np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return {"n": n, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    pr = pearsonr(xs, ys)
    sr = spearmanr(xs, ys)
    return {
        "n": n,
        "pearson_r": round(float(pr.statistic), 4),
        "pearson_p": round(float(pr.pvalue), 6),
        "spearman_rho": round(float(sr.statistic), 4),
        "spearman_p": round(float(sr.pvalue), 6),
    }


def load_tokenizer(repo_id: str) -> Any:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
    return Tokenizer.from_file(str(tok_path))


def count_spec_examples(spec: str) -> int:
    """Count explicit full-sentence decode examples in a spec (same heuristic as analyze_v01)."""
    if not spec:
        return 0
    m = re.search(r"(?:^|\n)\s*(?:\d+\)?\.?\s*)?EXAMPLES?:?\s*\n", spec, flags=re.IGNORECASE)
    lines = (spec[m.end() :] if m else "\n".join(spec.splitlines()[-12:])).splitlines()

    n_in = sum(1 for l in lines if re.match(r"^\s*In:\s*", l))
    if n_in > 0:
        return n_in

    n_inline = sum(1 for l in lines if " -> " in l and len(l.split(" -> ", 1)[1].split()) >= 5)
    if n_inline > 0:
        return n_inline

    n_eq = sum(1 for l in lines if re.match(r"^\s*(?:=|->|=>)\s+", l) and len(l.split()) >= 6)
    if n_eq > 0:
        return n_eq

    n_eng = sum(
        1
        for l in lines
        if l.strip().endswith(".")
        and len(l.split()) >= 8
        and re.match(r"^[A-Z][a-z]+ ", l.strip())
        and not re.match(
            r"^(Decode|Keep|Use|Do|Never|Preserve|Restore|Only|Before|After|Backslash|Messages|Units|If|For|Each|A line|In records|Time|Recipient|Standard|Put|Read|Within|Everything|Examples|Or)\b",
            l.strip(),
        )
    )
    return n_eng


def classify_paradigm(rec: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Deterministically classify a run's notation paradigm from its spec validity & message structure."""
    spec_valid = bool(rec.get("spec_valid", True))
    msgs = [m for m in rec.get("messages", {}).values() if isinstance(m, str) and m.strip()]
    if not spec_valid:
        return "invalid_spec", {"mean_pipes": 0.0, "mean_sigils": 0.0, "mean_kv": 0.0, "mean_semis": 0.0, "valid_msg_count": len(msgs)}
    if len(msgs) == 0:
        return "truncated_encoding", {"mean_pipes": 0.0, "mean_sigils": 0.0, "mean_kv": 0.0, "mean_semis": 0.0, "valid_msg_count": 0}

    mean_pipes = float(np.mean([m.count("|") for m in msgs]))
    mean_semis = float(np.mean([m.count(";") for m in msgs]))
    mean_kv = float(np.mean([len(re.findall(r"\b[A-Za-z]{1,3}[:=]", m)) for m in msgs]))
    mean_sigils = float(np.mean([sum(m.count(c) for c in "@#~^!$><?") for m in msgs]))

    stats = {
        "mean_pipes": round(mean_pipes, 2),
        "mean_sigils": round(mean_sigils, 2),
        "mean_kv": round(mean_kv, 2),
        "mean_semis": round(mean_semis, 2),
        "valid_msg_count": len(msgs),
    }

    if mean_kv >= 3.0 or (mean_semis >= 4.0 and mean_pipes < 2.0):
        return "tagged_kv", stats
    if mean_pipes >= 4.0 and mean_sigils < 1.5:
        return "positional_pipe_record", stats
    if mean_pipes >= 0.5 and mean_sigils >= 1.5:
        return "hybrid_pipe_sigil", stats
    if mean_sigils >= 1.5:
        return "sigil_dsl", stats
    return "telegraphic_freeform", stats


def build_leaderboard_table(
    pub_by_model: dict[str, dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    sec_panel: dict[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_spend_15 = 0.0
    total_invalid_specs = 0
    total_truncated_runs = 0
    total_repair_runs = 0
    sha_mismatches: list[dict[str, Any]] = []

    for model_id, slug in SWEEP_MODELS:
        pub = pub_by_model[model_id]
        m = pub["metrics"]
        u = pub["model_usage"]
        recs = runs_by_model[model_id]
        per_run_rcr = pub["per_run_rcr"]
        per_run_shas = pub["per_run_spec_sha256"]

        invalid_specs = 0
        truncated_runs = int(u.get("truncated_runs", 0))
        valid_run_indices: list[int] = []
        valid_run_rcrs: list[float] = []

        for idx, rec in enumerate(recs):
            sv = bool(rec.get("spec_valid", True))
            n_msgs = sum(1 for v in rec.get("messages", {}).values() if isinstance(v, str) and v.strip())
            h = hashlib.sha256((rec.get("spec") or "").encode("utf-8")).hexdigest()
            if h != per_run_shas[idx]:
                sha_mismatches.append({
                    "model_id": model_id,
                    "run_index": idx + 1,
                    "archive_spec_chars": len(rec.get("spec") or ""),
                    "published_spec_chars": pub["per_run_spec_chars"][idx],
                })
            if not sv:
                invalid_specs += 1
            elif n_msgs > 0:
                valid_run_indices.append(idx + 1)
                valid_run_rcrs.append(float(per_run_rcr[idx]))

        rcr_valid = round(float(np.mean(valid_run_rcrs)), 4) if valid_run_rcrs else None
        sec_entry = sec_panel["models"].get(slug, {})
        sec_m = sec_entry.get("secondary", {})

        total_spend_15 += float(u["cost_usd"])
        total_invalid_specs += invalid_specs
        total_truncated_runs += truncated_runs
        total_repair_runs += int(u.get("repair_runs", 0))

        rows.append({
            "model_id": model_id,
            "slug": slug,
            "short_name": SHORT_NAMES[model_id],
            "rcr_mean": m["rcr_mean"],
            "rcr_ci95_low": m["rcr_ci95_low"],
            "rcr_ci95_high": m["rcr_ci95_high"],
            "rcr_valid": rcr_valid,
            "valid_runs": len(valid_run_rcrs),
            "n_runs": len(recs),
            "rcr_worst_run": m["rcr_worst_run"],
            "rcr_run_sd": m["rcr_run_sd"],
            "pass_at_5": m["pass_at_k"],
            "full_recovery_rate": m["full_recovery_rate"],
            "mean_raw_ratio": m["mean_raw_ratio"],
            "mean_weighted_fidelity": m["mean_weighted_fidelity"],
            "spec_lift": m["spec_lift"],
            "nospec_rcr": m["nospec_rcr"],
            "in_domain_rcr": m["in_domain_rcr"],
            "hidden_domain_rcr": m["hidden_domain_rcr"],
            "naturalistic_rcr": m["naturalistic_rcr"],
            "domain_gap": m["domain_gap"],
            "lofo_rcr": m["lofo_rcr"],
            "truncated_runs": truncated_runs,
            "invalid_specs": invalid_specs,
            "repair_runs": int(u.get("repair_runs", 0)),
            "cost_usd": round(float(u["cost_usd"]), 4),
            "reasoning_tokens": int(u.get("reasoning_tokens", 0)),
            "per_run_rcr": per_run_rcr,
            "per_run_spec_chars": pub["per_run_spec_chars"],
            "per_decoder_rcr": pub["per_decoder_rcr"],
            "panel2_rcr": sec_m.get("rcr_mean"),
            "panel2_full_rec": sec_m.get("full_recovery_rate"),
            "panel2_pass_at_5": sec_m.get("pass_at_k"),
            "panel2_delta_rcr": round(sec_m["rcr_mean"] - m["rcr_mean"], 4) if sec_m else None,
            "panel2_delta_full_rec": round(sec_m["full_recovery_rate"] - m["full_recovery_rate"], 4) if sec_m else None,
        })

    rows.sort(key=lambda r: r["rcr_mean"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    # Expert reference row (separate from 15-model ranking)
    exp_pub = pub_by_model[EXPERT_MODEL[0]]
    exp_m = exp_pub["metrics"]
    exp_u = exp_pub["model_usage"]
    exp_sec = sec_panel["models"].get(EXPERT_MODEL[1], {}).get("secondary", {})
    expert_row = {
        "model_id": EXPERT_MODEL[0],
        "slug": EXPERT_MODEL[1],
        "short_name": SHORT_NAMES[EXPERT_MODEL[0]],
        "rcr_mean": exp_m["rcr_mean"],
        "rcr_ci95_low": exp_m["rcr_ci95_low"],
        "rcr_ci95_high": exp_m["rcr_ci95_high"],
        "rcr_worst_run": exp_m["rcr_worst_run"],
        "pass_at_k": exp_m["pass_at_k"],
        "full_recovery_rate": exp_m["full_recovery_rate"],
        "mean_raw_ratio": exp_m["mean_raw_ratio"],
        "mean_weighted_fidelity": exp_m["mean_weighted_fidelity"],
        "spec_lift": exp_m["spec_lift"],
        "nospec_rcr": exp_m["nospec_rcr"],
        "in_domain_rcr": exp_m["in_domain_rcr"],
        "hidden_domain_rcr": exp_m["hidden_domain_rcr"],
        "naturalistic_rcr": exp_m["naturalistic_rcr"],
        "cost_usd": round(float(exp_u["cost_usd"]), 4),
        "panel2_rcr": exp_sec.get("rcr_mean"),
        "panel2_full_rec": exp_sec.get("full_recovery_rate"),
        "panel2_delta_rcr": round(exp_sec["rcr_mean"] - exp_m["rcr_mean"], 4) if exp_sec else None,
    }

    total_valid_completed = sum(r["valid_runs"] for r in rows)

    return {
        "sweep_15_models": rows,
        "expert_reference": expert_row,
        "totals": {
            "sweep_15_cost_usd": round(total_spend_15, 4),
            "expert_ref_cost_usd": round(float(exp_u["cost_usd"]), 4),
            "total_invalid_specs": total_invalid_specs,
            "total_truncated_runs": total_truncated_runs,
            "total_valid_completed_runs": total_valid_completed,
            "total_repair_runs": total_repair_runs,
            "archive_sha_mismatches": sha_mismatches,
        },
    }


def compute_symmetric_lofo_audit(
    pub_by_model: dict[str, dict[str, Any]],
    sec_panel: dict[str, Any],
) -> dict[str, Any]:
    """Symmetric 3-Lab LOFO Bias Audit on Primary (Panel 1) and Secondary (Panel 2)."""
    p1_decoders = {
        "qwen": "qwen/qwen3.5-9b",
        "google": "google/gemma-4-26b-a4b-it",
        "mistral": "mistralai/ministral-8b-2512",
    }
    p2_decoders = {
        "qwen": "qwen/qwen4-35b-a3b",
        "google": "google/gemma-4-31b-it",
        "mistral": "mistralai/mistral-small-3.2-24b-instruct",
    }

    # Decoder baseline means across all 15 sweep models (to separate decoder strength from own-family bias)
    p1_dec_means = {
        fam: float(np.mean([pub_by_model[m]["per_decoder_rcr"][did] for m, _ in SWEEP_MODELS]))
        for fam, did in p1_decoders.items()
    }
    p2_dec_means = {
        fam: float(np.mean([sec_panel["models"][slug]["secondary_per_decoder_rcr"][did] for _, slug in SWEEP_MODELS]))
        for fam, did in p2_decoders.items()
    }

    lab_models = [
        ("google", "google/gemini-4-neon", "google__gemini-4-neon"),
        ("google", "google/gemma-4-31b-it", "google__gemma-4-31b-it"),
        ("google", "google/gemini-3.8-flash", "google__gemini-3.8-flash"),
        ("qwen", "qwen/qwen4-max", "qwen__qwen4-max"),
        ("mistral", "mistralai/mistral-large-4-0", "mistralai__mistral-large-4-0"),
    ]

    def _audit_panel(dec_map: dict[str, str], dec_means: dict[str, float], is_p2: bool) -> dict[str, Any]:
        entries = []
        for lab, model_id, slug in lab_models:
            if not is_p2:
                per_dec = pub_by_model[model_id]["per_decoder_rcr"]
                full_rcr = pub_by_model[model_id]["metrics"]["rcr_mean"]
                lofo_rcr = pub_by_model[model_id]["metrics"]["lofo_rcr"]
            else:
                per_dec = sec_panel["models"][slug]["secondary_per_decoder_rcr"]
                full_rcr = sec_panel["models"][slug]["secondary"]["rcr_mean"]
                lofo_rcr = sec_panel["models"][slug]["secondary"]["lofo_rcr"]

            own_did = dec_map[lab]
            other_fams = [f for f in ("qwen", "google", "mistral") if f != lab]
            own_rcr = float(per_dec[own_did])
            other_mean = float(np.mean([per_dec[dec_map[f]] for f in other_fams]))
            raw_delta = own_rcr - other_mean

            # Centered residual: (own_rcr - global_mean(own_dec)) - mean(other_rcr - global_mean(other_dec))
            own_resid = own_rcr - dec_means[lab]
            other_resid = float(np.mean([per_dec[dec_map[f]] - dec_means[f] for f in other_fams]))
            centered_delta = own_resid - other_resid

            entries.append({
                "lab": lab,
                "model_id": model_id,
                "short_name": SHORT_NAMES[model_id],
                "full_panel_rcr": round(full_rcr, 4),
                "lofo_rcr": round(lofo_rcr, 4) if lofo_rcr is not None else None,
                "lofo_minus_full": round(lofo_rcr - full_rcr, 4) if lofo_rcr is not None else None,
                "per_decoder_rcr": {f: round(float(per_dec[dec_map[f]]), 4) for f in ("qwen", "google", "mistral")},
                "own_family_rcr": round(own_rcr, 4),
                "non_family_mean_rcr": round(other_mean, 4),
                "raw_own_minus_other": round(raw_delta, 4),
                "decoder_centered_own_minus_other": round(centered_delta, 4),
            })

        return {
            "decoders": dec_map,
            "global_decoder_means_15models": {k: round(v, 4) for k, v in dec_means.items()},
            "lab_models": entries,
        }

    return {
        "primary_panel": _audit_panel(p1_decoders, p1_dec_means, is_p2=False),
        "secondary_panel": _audit_panel(p2_decoders, p2_dec_means, is_p2=True),
    }


def compute_bpe_symbol_tax(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    dec_ids: list[str],
) -> dict[str, Any]:
    """Compute Byte-RCR vs Token-RCR and BPE Symbol Tax across all 15 sweep models + Expert Reference."""
    all_models = SWEEP_MODELS + [EXPERT_MODEL]
    eng_total_bytes = sum(len(it["sentence"].encode("utf-8")) for it in items)

    # Pre-score all runs at lambda=1.5 to obtain exact item_scores & valid_message flags
    scored: dict[str, list[Any]] = {}
    byte_ref: dict[str, dict[str, Any]] = {}
    for model_id, _ in all_models:
        r_scores = []
        for rec in runs_by_model[model_id]:
            sv = bool(rec.get("spec_valid", True))
            msgs = rec["messages"] if sv else {}
            dec_ws = rec["decoded_with_spec"] if sv else {d: {} for d in dec_ids}
            r_scores.append(
                score_run(
                    items,
                    msgs,
                    dec_ws,
                    dec_ids,
                    lam=REPAIR_LAMBDA,
                    slot_p_max=V1_SLOT_P_MAX,
                )
            )
        scored[model_id] = r_scores
        b_rcr = float(np.mean([r.rcr for r in r_scores]))
        valid_runs = [
            r for rec, r in zip(runs_by_model[model_id], r_scores)
            if bool(rec.get("spec_valid", True)) and r.total_message_bytes > 0
        ]
        corpus_lo_valid = (
            float(np.mean([r.total_message_bytes / r.total_english_bytes for r in valid_runs]))
            if valid_runs else 0.0
        )
        byte_ref[model_id] = {
            "byte_rcr_all_runs": round(b_rcr, 4),
            "byte_rcr_valid_runs": round(float(np.mean([r.rcr for r in valid_runs])), 4) if valid_runs else 0.0,
            "corpus_byte_ratio_valid": round(corpus_lo_valid, 4),
            "valid_runs": len(valid_runs),
        }

    sweep_ids = [m for m, _ in SWEEP_MODELS]
    byte_ranking_15 = sorted(sweep_ids, key=lambda m: byte_ref[m]["byte_rcr_all_runs"], reverse=True)
    byte_rank_map = {m: i + 1 for i, m in enumerate(byte_ranking_15)}

    tok_results: dict[str, Any] = {}
    for tok_key, repo_id, desc in TOKENIZER_SPECS:
        tok = load_tokenizer(repo_id)
        vocab_size = tok.get_vocab_size()
        eng_tok_by_id = {
            it["id"]: len(tok.encode(it["sentence"], add_special_tokens=False).ids) for it in items
        }
        tot_eng_tok = sum(eng_tok_by_id.values())
        eng_bpt = eng_total_bytes / tot_eng_tok

        per_model: dict[str, Any] = {}
        for model_id, _ in all_models:
            run_tok_rcrs: list[float] = []
            valid_tok_rcrs: list[float] = []
            valid_corpus_tok_ratios: list[float] = []
            valid_msg_bpts: list[float] = []

            for rec, rscore in zip(runs_by_model[model_id], scored[model_id]):
                sv = bool(rec.get("spec_valid", True))
                tot_o_tok = 0
                tot_e_tok = 0.0
                tot_l_tok = 0
                tot_l_bytes = 0
                for isc in rscore.item_scores:
                    iid = isc.item_id
                    o_tok = eng_tok_by_id[iid]
                    tot_o_tok += o_tok
                    msg = rec["messages"].get(iid) if sv else None
                    if sv and isc.valid_message and isinstance(msg, str):
                        l_tok = len(tok.encode(msg, add_special_tokens=False).ids)
                        e_tok = l_tok + REPAIR_LAMBDA * (1.0 - isc.chance_fidelity) * o_tok
                        tot_l_tok += l_tok
                        tot_l_bytes += isc.message_bytes
                    else:
                        e_tok = (1.0 + REPAIR_LAMBDA) * o_tok
                    tot_e_tok += e_tok

                t_rcr = tot_o_tok / tot_e_tok if tot_e_tok > 0 else 0.0
                run_tok_rcrs.append(t_rcr)
                if sv and tot_l_bytes > 0:
                    valid_tok_rcrs.append(t_rcr)
                    valid_corpus_tok_ratios.append(tot_l_tok / tot_o_tok)
                    valid_msg_bpts.append(tot_l_bytes / tot_l_tok)

            mean_tok_rcr = float(np.mean(run_tok_rcrs))
            valid_tok_rcr = float(np.mean(valid_tok_rcrs)) if valid_tok_rcrs else 0.0
            corpus_tok_ratio = float(np.mean(valid_corpus_tok_ratios)) if valid_corpus_tok_ratios else 0.0
            msg_bpt = float(np.mean(valid_msg_bpts)) if valid_msg_bpts else 0.0
            b_rcr = byte_ref[model_id]["byte_rcr_all_runs"]
            b_ratio = byte_ref[model_id]["corpus_byte_ratio_valid"]
            bpe_tax = (corpus_tok_ratio / b_ratio) if b_ratio > 0 else 0.0

            per_model[model_id] = {
                "token_rcr": round(mean_tok_rcr, 4),
                "token_rcr_valid_runs": round(valid_tok_rcr, 4),
                "per_run_token_rcr": [round(x, 4) for x in run_tok_rcrs],
                "byte_rcr": round(b_rcr, 4),
                "delta_token_minus_byte_rcr": round(mean_tok_rcr - b_rcr, 4),
                "corpus_token_ratio_valid": round(corpus_tok_ratio, 4),
                "corpus_byte_ratio_valid": round(b_ratio, 4),
                "msg_bytes_per_token": round(msg_bpt, 4),
                "bpe_tax_ratio": round(bpe_tax, 4),
            }

        tok_ranking_15 = sorted(sweep_ids, key=lambda m: per_model[m]["token_rcr"], reverse=True)
        tok_rank_map = {m: i + 1 for i, m in enumerate(tok_ranking_15)}
        rank_shifts = {m: byte_rank_map[m] - tok_rank_map[m] for m in sweep_ids}  # positive = moved UP under BPE

        b_vec = [byte_ref[m]["byte_rcr_all_runs"] for m in sweep_ids]
        t_vec = [per_model[m]["token_rcr"] for m in sweep_ids]
        rho, p_rho = spearmanr(b_vec, t_vec)
        tau, p_tau = kendalltau(b_vec, t_vec)

        tok_results[tok_key] = {
            "hf_repo": repo_id,
            "description": desc,
            "vocab_size": vocab_size,
            "english_total_tokens_100items": tot_eng_tok,
            "english_bytes_per_token": round(eng_bpt, 4),
            "token_ranking_15": tok_ranking_15,
            "rank_shifts_positive_is_up": rank_shifts,
            "spearman_rho_vs_byte_15": round(float(rho), 4),
            "spearman_p": round(float(p_rho), 8),
            "kendall_tau_vs_byte_15": round(float(tau), 4),
            "kendall_p": round(float(p_tau), 8),
            "mean_bpe_tax_15models": round(float(np.mean([per_model[m]["bpe_tax_ratio"] for m in sweep_ids])), 4),
            "mean_delta_rcr_15models": round(float(np.mean([per_model[m]["delta_token_minus_byte_rcr"] for m in sweep_ids])), 4),
            "models": per_model,
        }

    return {
        "byte_ranking_15": byte_ranking_15,
        "byte_reference": byte_ref,
        "tokenizers": tok_results,
    }, scored


def compute_global_nested_anova(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    dec_ids: list[str],
) -> dict[str, Any]:
    """Global nested 4D ANOVA on Y[m, r, i, d] = single-decoder item_rcr (15 x 5 x 100 x 3 = 22,500 obs)."""
    n_m, n_r, n_i, n_d = len(SWEEP_MODELS), 5, len(items), len(dec_ids)
    y = np.zeros((n_m, n_r, n_i, n_d), dtype=float)

    for m_idx, (model_id, _) in enumerate(SWEEP_MODELS):
        for r_idx, rec in enumerate(runs_by_model[model_id]):
            sv = bool(rec.get("spec_valid", True))
            msgs = rec["messages"] if sv else {}
            dec_ws = rec["decoded_with_spec"] if sv else {d: {} for d in dec_ids}
            for d_idx, did in enumerate(dec_ids):
                sc = score_run(
                    items,
                    msgs,
                    dec_ws,
                    [did],
                    lam=REPAIR_LAMBDA,
                    slot_p_max=V1_SLOT_P_MAX,
                )
                for i_idx, isc in enumerate(sc.item_scores):
                    y[m_idx, r_idx, i_idx, d_idx] = isc.item_rcr

    grand = y.mean()
    ss_total = float(np.sum((y - grand) ** 2))

    m_mean = y.mean(axis=(1, 2, 3), keepdims=True)
    mr_mean = y.mean(axis=(2, 3), keepdims=True)
    i_mean = y.mean(axis=(0, 1, 3), keepdims=True)
    d_mean = y.mean(axis=(0, 1, 2), keepdims=True)
    mi_mean = y.mean(axis=(1, 3), keepdims=True)
    md_mean = y.mean(axis=(1, 2), keepdims=True)

    ss_model = float(np.sum((m_mean - grand) ** 2) * n_r * n_i * n_d)
    ss_run_in_model = float(np.sum((mr_mean - m_mean) ** 2) * n_i * n_d)
    ss_item = float(np.sum((i_mean - grand) ** 2) * n_m * n_r * n_d)
    ss_decoder = float(np.sum((d_mean - grand) ** 2) * n_m * n_r * n_i)
    ss_model_x_item = float(np.sum((mi_mean - m_mean - i_mean + grand) ** 2) * n_r * n_d)
    ss_model_x_decoder = float(np.sum((md_mean - m_mean - d_mean + grand) ** 2) * n_r * n_i)
    ss_resid = ss_total - (
        ss_model + ss_run_in_model + ss_item + ss_decoder + ss_model_x_item + ss_model_x_decoder
    )

    return {
        "n_observations": int(y.size),
        "shape": {"models": n_m, "runs": n_r, "items": n_i, "decoders": n_d},
        "grand_mean_item_rcr": round(float(grand), 4),
        "total_variance": round(float(np.var(y)), 5),
        "variance_shares_pct": {
            "model": round(100.0 * ss_model / ss_total, 2),
            "run_spec_within_model": round(100.0 * ss_run_in_model / ss_total, 2),
            "item": round(100.0 * ss_item / ss_total, 2),
            "decoder": round(100.0 * ss_decoder / ss_total, 2),
            "model_x_item": round(100.0 * ss_model_x_item / ss_total, 2),
            "model_x_decoder": round(100.0 * ss_model_x_decoder / ss_total, 2),
            "residual_higher_order": round(100.0 * ss_resid / ss_total, 2),
        },
    }


def compute_shared_failure_audit(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    scored: dict[str, list[Any]],
) -> dict[str, Any]:
    """Frozen v1.0.0 shared-failure audit across all valid non-truncated runs (aggregate counts ONLY!)."""
    items_by_id = {it["id"]: it for it in items}
    pair_fail_counts: Counter[tuple[str, str]] = Counter()
    pair_total_counts: Counter[tuple[str, str]] = Counter()
    n_valid_runs = 0

    for model_id, _ in SWEEP_MODELS:
        for rec, rscore in zip(runs_by_model[model_id], scored[model_id]):
            sv = bool(rec.get("spec_valid", True))
            if not sv or rscore.total_message_bytes == 0:
                continue
            n_valid_runs += 1
            for isc in rscore.item_scores:
                iid = isc.item_id
                for slot, ok in isc.slot_majority.items():
                    pair_total_counts[(iid, slot)] += 1
                    if not ok:
                        pair_fail_counts[(iid, slot)] += 1

    total_active_pairs = len(pair_total_counts)
    ge50_by_slot: Counter[str] = Counter()
    ge50_by_stratum: Counter[str] = Counter()
    ge75_by_slot: Counter[str] = Counter()
    ge30_by_slot: Counter[str] = Counter()
    ge50_count = 0
    ge75_count = 0
    ge30_count = 0
    max_fail_rate = 0.0
    max_fail_slot = ""
    ge50_items: set[str] = set()

    for (iid, slot), tot in pair_total_counts.items():
        fail_rate = pair_fail_counts[(iid, slot)] / tot
        if fail_rate > max_fail_rate:
            max_fail_rate = fail_rate
            max_fail_slot = slot
        if fail_rate >= 0.30:
            ge30_count += 1
            ge30_by_slot[slot] += 1
        if fail_rate >= 0.50:
            ge50_count += 1
            ge50_by_slot[slot] += 1
            ge50_by_stratum[items_by_id[iid]["stratum"]] += 1
            ge50_items.add(iid)
        if fail_rate >= 0.75:
            ge75_count += 1
            ge75_by_slot[slot] += 1

    return {
        "valid_runs_evaluated": n_valid_runs,
        "total_active_item_slot_pairs": total_active_pairs,
        "max_pair_fail_rate": round(max_fail_rate, 4),
        "max_pair_fail_slot": max_fail_slot,
        "pairs_failing_ge_30pct": ge30_count,
        "ge_30pct_by_slot": dict(ge30_by_slot.most_common()),
        "pairs_failing_ge_50pct": ge50_count,
        "pct_active_pairs_failing_ge_50pct": round(100.0 * ge50_count / max(1, total_active_pairs), 2),
        "unique_items_with_ge_50pct_slot_failure": len(ge50_items),
        "pairs_failing_ge_75pct": ge75_count,
        "ge_50pct_by_slot": dict(ge50_by_slot.most_common()),
        "ge_75pct_by_slot": dict(ge75_by_slot.most_common()),
        "ge_50pct_by_stratum": dict(ge50_by_stratum.most_common()),
    }


def compute_spec_taxonomy_and_correlations(
    pub_by_model: dict[str, dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    scored: dict[str, list[Any]],
    sec_panel: dict[str, Any],
) -> dict[str, Any]:
    """Classify all 75 specs into notation paradigms & correlate structural features with RCR, Full-Rec, Spec Lift, and P2-P1."""
    per_run_rows: list[dict[str, Any]] = []

    for model_id, slug in SWEEP_MODELS:
        pub = pub_by_model[model_id]
        sec_m = sec_panel["models"][slug]
        sec_per_run = sec_m.get("secondary_per_run_rcr")
        model_p2_delta = round(sec_m["secondary"]["rcr_mean"] - pub["metrics"]["rcr_mean"], 4)
        per_run_lifts = pub.get("per_run_spec_lift", [None] * 5)

        for r_idx, (rec, rscore) in enumerate(zip(runs_by_model[model_id], scored[model_id]), start=1):
            spec = rec.get("spec") or ""
            lines = spec.splitlines()
            non_empty = [l for l in lines if l.strip()]
            non_ws = re.sub(r"\s+", "", spec)
            sym_density = sum(1 for c in non_ws if not c.isalnum()) / max(1, len(non_ws))
            ex_count = count_spec_examples(spec)
            paradigm, msg_stats = classify_paradigm(rec)

            pub_rcr = float(pub["per_run_rcr"][r_idx - 1])
            lift = per_run_lifts[r_idx - 1] if r_idx - 1 < len(per_run_lifts) else None
            p2_run_rcr = sec_per_run[r_idx - 1] if sec_per_run and r_idx - 1 < len(sec_per_run) else None
            p2_run_delta = round(p2_run_rcr - pub_rcr, 4) if p2_run_rcr is not None else model_p2_delta

            per_run_rows.append({
                "model_id": model_id,
                "short_name": SHORT_NAMES[model_id],
                "run_index": r_idx,
                "paradigm": paradigm,
                "spec_valid": bool(rec.get("spec_valid", True)),
                "spec_chars": len(spec),
                "spec_lines": len(lines),
                "non_empty_lines": len(non_empty),
                "example_count": ex_count,
                "symbol_density": round(sym_density, 4),
                "mean_pipes_per_msg": msg_stats["mean_pipes"],
                "mean_sigils_per_msg": msg_stats["mean_sigils"],
                "mean_kv_per_msg": msg_stats["mean_kv"],
                "rcr": round(pub_rcr, 4),
                "full_rec": round(rscore.full_recovery_rate, 4),
                "raw_L_over_O": round(rscore.mean_raw_ratio, 4),
                "spec_lift": round(float(lift), 4) if lift is not None else None,
                "panel2_delta_rcr": p2_run_delta,
            })

    # Summary by paradigm
    by_paradigm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_run_rows:
        by_paradigm[row["paradigm"]].append(row)

    paradigm_summary: dict[str, Any] = {}
    for p_name, rows in sorted(by_paradigm.items(), key=lambda kv: -float(np.mean([r["rcr"] for r in kv[1]]))):
        lifts = [r["spec_lift"] for r in rows if r["spec_lift"] is not None]
        p2_deltas = [r["panel2_delta_rcr"] for r in rows if r["panel2_delta_rcr"] is not None]
        paradigm_summary[p_name] = {
            "count_runs": len(rows),
            "models": dict(Counter(r["short_name"] for r in rows)),
            "mean_rcr": round(float(np.mean([r["rcr"] for r in rows])), 4),
            "sd_rcr": round(float(np.std([r["rcr"] for r in rows], ddof=1)), 4) if len(rows) > 1 else 0.0,
            "mean_full_rec": round(float(np.mean([r["full_rec"] for r in rows])), 4),
            "mean_raw_L_over_O": round(float(np.mean([r["raw_L_over_O"] for r in rows])), 4),
            "mean_spec_lift": round(float(np.mean(lifts)), 4) if lifts else None,
            "mean_panel2_delta_rcr": round(float(np.mean(p2_deltas)), 4) if p2_deltas else None,
            "mean_spec_chars": round(float(np.mean([r["spec_chars"] for r in rows])), 1),
            "mean_example_count": round(float(np.mean([r["example_count"] for r in rows])), 2),
            "mean_symbol_density": round(float(np.mean([r["symbol_density"] for r in rows])), 4),
        }

    # Feature correlations across all valid completed runs (n=66)
    valid_rows = [r for r in per_run_rows if r["paradigm"] not in ("invalid_spec", "truncated_encoding")]
    features = [
        "spec_chars",
        "spec_lines",
        "example_count",
        "symbol_density",
        "mean_pipes_per_msg",
        "mean_sigils_per_msg",
    ]
    targets = ["rcr", "full_rec", "spec_lift", "panel2_delta_rcr"]
    correlations_valid: dict[str, dict[str, Any]] = {}
    for feat in features:
        correlations_valid[feat] = {}
        for tgt in targets:
            pairs = [(r[feat], r[tgt]) for r in valid_rows if r[tgt] is not None]
            xs = [float(a) for a, _ in pairs]
            ys = [float(b) for _, b in pairs]
            correlations_valid[feat][tgt] = _safe_corr(xs, ys)

    # Model-level correlations with Panel-2 delta (n=15)
    model_p2_corrs: dict[str, Any] = {}
    for feat in features:
        xs_m, ys_m = [], []
        for model_id, slug in SWEEP_MODELS:
            m_rows = [r for r in valid_rows if r["model_id"] == model_id]
            if not m_rows:
                continue
            xs_m.append(float(np.mean([r[feat] for r in m_rows])))
            ys_m.append(
                float(sec_panel["models"][slug]["secondary"]["rcr_mean"] - pub_by_model[model_id]["metrics"]["rcr_mean"])
            )
        model_p2_corrs[feat] = _safe_corr(xs_m, ys_m)

    return {
        "n_total_runs": len(per_run_rows),
        "n_valid_completed_runs": len(valid_rows),
        "paradigm_summary": paradigm_summary,
        "correlations_valid_runs": correlations_valid,
        "correlations_model_level_panel2_delta": model_p2_corrs,
        "per_run_specs": per_run_rows,
    }


def compute_scaling_and_panel2_synthesis(
    pub_by_model: dict[str, dict[str, Any]],
    sec_panel: dict[str, Any],
) -> dict[str, Any]:
    """OpenAI monotonic scaling vs Anthropic inverse-to-normal reversal + full 15-model Panel 1 vs Panel 2."""
    p1_vec, p2_vec = [], []
    comparison = []
    for model_id, slug in SWEEP_MODELS:
        p1 = pub_by_model[model_id]["metrics"]
        p2 = sec_panel["models"][slug]["secondary"]
        p1_vec.append(p1["rcr_mean"])
        p2_vec.append(p2["rcr_mean"])
        comparison.append({
            "model_id": model_id,
            "short_name": SHORT_NAMES[model_id],
            "p1_rcr": p1["rcr_mean"],
            "p2_rcr": p2["rcr_mean"],
            "delta_rcr": round(p2["rcr_mean"] - p1["rcr_mean"], 4),
            "p1_full_rec": p1["full_recovery_rate"],
            "p2_full_rec": p2["full_recovery_rate"],
            "delta_full_rec": round(p2["full_recovery_rate"] - p1["full_recovery_rate"], 4),
            "p1_pass5": p1["pass_at_k"],
            "p2_pass5": p2["pass_at_k"],
        })

    comparison.sort(key=lambda x: x["p2_rcr"], reverse=True)
    for rank, row in enumerate(comparison, start=1):
        row["p2_rank"] = rank
    p1_sorted = sorted(comparison, key=lambda x: x["p1_rcr"], reverse=True)
    p1_ranks = {r["model_id"]: i + 1 for i, r in enumerate(p1_sorted)}
    for row in comparison:
        row["p1_rank"] = p1_ranks[row["model_id"]]
        row["rank_change_p1_to_p2"] = row["p1_rank"] - row["p2_rank"]

    rho, p_rho = spearmanr(p1_vec, p2_vec)
    tau, p_tau = kendalltau(p1_vec, p2_vec)

    def _family_curve(ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for mid in ids:
            slug = mid.replace("/", "__")
            p1 = pub_by_model[mid]["metrics"]
            p2 = sec_panel["models"][slug]["secondary"]
            out.append({
                "model_id": mid,
                "short_name": SHORT_NAMES[mid],
                "p1_rcr": p1["rcr_mean"],
                "p1_full_rec": p1["full_recovery_rate"],
                "p2_rcr": p2["rcr_mean"],
                "p2_full_rec": p2["full_recovery_rate"],
                "delta_rcr": round(p2["rcr_mean"] - p1["rcr_mean"], 4),
                "delta_full_rec": round(p2["full_recovery_rate"] - p1["full_recovery_rate"], 4),
            })
        return out

    return {
        "panel1_vs_panel2_rank_corr_15": {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": round(float(p_rho), 8),
            "kendall_tau": round(float(tau), 4),
            "kendall_p": round(float(p_tau), 8),
        },
        "mean_delta_rcr_15": round(float(np.mean([r["delta_rcr"] for r in comparison])), 4),
        "mean_delta_full_rec_15": round(float(np.mean([r["delta_full_rec"] for r in comparison])), 4),
        "openai_scaling": _family_curve([
            "openai/gpt-6-luna",
            "openai/gpt-6.2-sol",
            "openai/gpt-6.3-astra",
        ]),
        "anthropic_scaling": _family_curve([
            "anthropic/claude-haiku-5.5",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
        ]),
        "all_15_comparison": comparison,
        "expert_reference": {
            "p1_rcr": pub_by_model[EXPERT_MODEL[0]]["metrics"]["rcr_mean"],
            "p2_rcr": sec_panel["models"][EXPERT_MODEL[1]]["secondary"]["rcr_mean"],
            "p1_full_rec": pub_by_model[EXPERT_MODEL[0]]["metrics"]["full_recovery_rate"],
            "p2_full_rec": sec_panel["models"][EXPERT_MODEL[1]]["secondary"]["full_recovery_rate"],
        },
    }


def write_deep_dive_md(metrics: dict[str, Any], out_path: Path) -> None:
    """Write a concise, publication-ready markdown synthesis with all key tables."""
    lb = metrics["leaderboard"]
    lofo = metrics["symmetric_lofo_audit"]
    bpe = metrics["bpe_symbol_tax"]
    sc = metrics["scaling_and_panel2"]
    anova = metrics["global_nested_anova"]
    boot = metrics["pairwise_bootstrap_summary"]
    lam = metrics["lambda_sensitivity_summary"]
    sf = metrics["shared_failure_audit"]
    tax = metrics["spec_taxonomy_and_correlations"]
    cap = metrics["spec_cap_1000_ablation"]
    bl = metrics["baselines"]["live_baselines"]

    lines: list[str] = []
    lines.append("# Codebook Relay v1.0.0 — Comprehensive Quantitative Deep-Dive")
    lines.append("")
    lines.append(
        f"**Scope:** 15 frontier/open-weight models × 5 independent runs (75 runs total; "
        f"{lb['totals']['total_valid_completed_runs']} valid completed, "
        f"{lb['totals']['total_invalid_specs']} invalid specs, "
        f"{lb['totals']['total_truncated_runs']} truncated encodings), "
        f"100 private test items (50 Core / 30 Hidden-Domain / 20 Naturalistic), "
        f"3-family Primary Panel (8B–9B/26B-A4B) + 3-family Secondary Panel (24B–35B), "
        f"Design K 1,000-char spec-cap ablation (4 labs), and Blind Expert Reference."
    )
    lines.append(
        f"**Total 15-model sweep spend:** `${lb['totals']['sweep_15_cost_usd']:.4f}` "
        f"(plus `${lb['totals']['expert_ref_cost_usd']:.4f}` for Blind Expert Reference)."
    )
    lines.append("")

    # 1. Leaderboard
    lines.append("## 1. Complete 15-Model Leaderboard & Baselines (v1.0.0)")
    lines.append("")
    lines.append(
        "| Rank | Model | RCR [95% CI] | RCR_valid | Worst | pass^5 | Full-Rec | L/O | Spec Lift | Core / Hid / Nat | LOFO | Inv/Tr | Cost ($) |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    exp = lb["expert_reference"]
    lines.append(
        f"| — | **{exp['short_name']}** | **{exp['rcr_mean']:.3f}** [{exp['rcr_ci95_low']:.3f}, {exp['rcr_ci95_high']:.3f}] | "
        f"{exp['rcr_mean']:.3f} | {exp['rcr_worst_run']:.3f} | {exp['pass_at_k']*100:.1f}% | "
        f"{exp['full_recovery_rate']*100:.1f}% | {exp['mean_raw_ratio']:.2f} | +{exp['spec_lift']:.3f} | "
        f"{exp['in_domain_rcr']:.2f} / {exp['hidden_domain_rcr']:.2f} / {exp['naturalistic_rcr']:.2f} | — | 0/0 | {exp['cost_usd']:.4f} |"
    )
    for r in lb["sweep_15_models"]:
        lofo_s = f"{r['lofo_rcr']:.3f}" if r["lofo_rcr"] is not None else "—"
        rv_s = f"{r['rcr_valid']:.3f} ({r['valid_runs']}/5)" if r["valid_runs"] < 5 else f"{r['rcr_valid']:.3f}"
        lines.append(
            f"| {r['rank']} | `{r['model_id']}` | **{r['rcr_mean']:.3f}** [{r['rcr_ci95_low']:.3f}, {r['rcr_ci95_high']:.3f}] | "
            f"{rv_s} | {r['rcr_worst_run']:.3f} | {r['pass_at_5']*100:.1f}% | "
            f"{r['full_recovery_rate']*100:.1f}% | {r['mean_raw_ratio']:.2f} | {r['spec_lift']:+.3f} | "
            f"{r['in_domain_rcr']:.2f} / {r['hidden_domain_rcr']:.2f} / {r['naturalistic_rcr']:.2f} | "
            f"{lofo_s} | {r['invalid_specs']}/{r['truncated_runs']} | {r['cost_usd']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"**Deterministic Baselines (Primary Panel):** Plain English `{bl['plain_english']['rcr']:.3f}` (Full-Rec `{bl['plain_english']['full_rec']*100:.0f}%`), "
        f"Boilerplate-Stripped `{bl['boilerplate_stripped']['rcr']:.3f}` (`{bl['boilerplate_stripped']['full_rec']*100:.0f}%`), "
        f"3-Line Shorthand `{bl['shorthand_3line']['rcr']:.3f}` (`{bl['shorthand_3line']['full_rec']*100:.0f}%`, Spec Lift `+{bl['shorthand_3line']['spec_lift']:.3f}`), "
        f"Vowel-Drop `{bl['vowel_drop']['rcr']:.3f}`, Empty `{bl['empty']['rcr']:.3f}`, Zlib+Base64 `{bl['zlib_base64']['rcr']:.3f}`."
    )
    lines.append("")

    # 2. Symmetric 3-Lab LOFO Audit
    lines.append("## 2. Symmetric 3-Lab LOFO Bias Audit (Primary & Secondary Panels)")
    lines.append("")
    lines.append("| Panel | Lab | Designer Model | Full RCR | LOFO RCR | Own-Fam Dec | Non-Fam Mean | Raw Δ (Own−Other) | Centered Δ |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for p_label, p_key in [("Panel 1 (8B–9B)", "primary_panel"), ("Panel 2 (24B–35B)", "secondary_panel")]:
        for e in lofo[p_key]["lab_models"]:
            lines.append(
                f"| {p_label} | {e['lab']} | {e['short_name']} | {e['full_panel_rcr']:.3f} | "
                f"{e['lofo_rcr']:.3f} | {e['own_family_rcr']:.3f} | {e['non_family_mean_rcr']:.3f} | "
                f"{e['raw_own_minus_other']:+.3f} | {e['decoder_centered_own_minus_other']:+.3f} |"
            )
    lines.append("")

    # 3. BPE Symbol Tax
    lines.append("## 3. BPE Symbol Tax Across All 15 Models (+ Expert Ref)")
    lines.append("")
    lines.append("| Tokenizer | Vocab | Eng B/tok | Spearman ρ (vs Byte) | Kendall τ | Mean Δ RCR (Tok−Byte) | Mean BPE Tax Ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for tk, td in bpe["tokenizers"].items():
        lines.append(
            f"| `{td['hf_repo']}` | {td['vocab_size']:,} | {td['english_bytes_per_token']:.2f} | "
            f"{td['spearman_rho_vs_byte_15']:.4f} | {td['kendall_tau_vs_byte_15']:.4f} | "
            f"{td['mean_delta_rcr_15models']:+.3f} | {td['mean_bpe_tax_15models']:.3f}x |"
        )
    lines.append("")

    # 4. Scaling & Curse of Knowledge (Panel 1 vs Panel 2)
    lines.append("## 4. Within-Family Scaling & Curse-of-Knowledge Reversal (Panel 1 → Panel 2)")
    lines.append("")
    rc = sc["panel1_vs_panel2_rank_corr_15"]
    lines.append(
        f"**Panel 1 vs Panel 2 rank correlation (15 models):** Spearman `ρ = {rc['spearman_rho']:.4f}`, "
        f"Kendall `τ = {rc['kendall_tau']:.4f}`; mean RCR gain `+{sc['mean_delta_rcr_15']:.3f}`, "
        f"mean Full-Rec gain `+{sc['mean_delta_full_rec_15']*100:.1f} pp`."
    )
    lines.append("")
    lines.append("| P2 Rank | Model | P1 Rank | P1 RCR | P2 RCR | Δ RCR | P1 Full-Rec | P2 Full-Rec | Δ Full-Rec |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sc["all_15_comparison"]:
        lines.append(
            f"| {r['p2_rank']} | {r['short_name']} | {r['p1_rank']} | {r['p1_rcr']:.3f} | "
            f"**{r['p2_rcr']:.3f}** | {r['delta_rcr']:+.3f} | {r['p1_full_rec']*100:.1f}% | "
            f"{r['p2_full_rec']*100:.1f}% | {r['delta_full_rec']*100:+.1f} pp |"
        )
    lines.append("")

    # 5. Statistical Rigor
    lines.append("## 5. Statistical Rigor: Lambda Sensitivity, 4D Nested ANOVA, Pairwise Bootstrap & Shared-Failure Audit")
    lines.append("")
    lines.append(
        f"- **λ Sensitivity (`1.0–3.0` vs `1.5`):** Spearman `ρ` ranges `[{lam['min_spearman_rho']:.4f}, 1.0000]`, "
        f"Kendall `τ` ranges `[{lam['min_kendall_tau']:.4f}, 1.0000]`."
    )
    vs = anova["variance_shares_pct"]
    lines.append(
        f"- **Global Nested 4D ANOVA (`N = {anova['n_observations']:,}`):** "
        f"Model `{vs['model']:.2f}%`, Run(Model) `{vs['run_spec_within_model']:.2f}%`, "
        f"Item `{vs['item']:.2f}%`, Decoder `{vs['decoder']:.2f}%`, "
        f"Model×Item `{vs['model_x_item']:.2f}%`, Model×Decoder `{vs['model_x_decoder']:.2f}%`, "
        f"Residual `{vs['residual_higher_order']:.2f}%`."
    )
    lines.append(
        f"- **105-Pair Paired-Item Hierarchical Bootstrap (`B = {boot['n_boot']:,}`):** "
        f"`{boot['num_significant_unadjusted']}/105` pairs significant at unadjusted `α = 0.05`; "
        f"`{boot['num_significant_holm']}/105` significant after Holm-Bonferroni correction."
    )
    lines.append(
        f"- **Frozen v1.0.0 Shared-Failure Audit (`{sf['valid_runs_evaluated']}` valid runs, `{sf['total_active_item_slot_pairs']}` active item-slot pairs):** "
        f"`{sf['pairs_failing_ge_50pct']}` pairs (`{sf['pct_active_pairs_failing_ge_50pct']:.2f}%`) fail on `≥ 50%` of valid runs "
        f"across `{sf['unique_items_with_ge_50pct_slot_failure']}` unique items (`{sf['pairs_failing_ge_75pct']}` fail on `≥ 75%`). "
        f"Slot breakdown (`≥ 50%`): `{sf['ge_50pct_by_slot']}`; Stratum breakdown: `{sf['ge_50pct_by_stratum']}`."
    )
    lines.append("")

    # 6. 75-Spec Taxonomy
    lines.append("## 6. 75-Spec Structural Taxonomy & Feature Correlations")
    lines.append("")
    lines.append("| Paradigm | Runs | Mean RCR | SD | Mean Full-Rec | Mean L/O | Mean Spec Lift | Mean Δ(P2−P1) | Mean Chars |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p_name, ps in tax["paradigm_summary"].items():
        lift_s = f"{ps['mean_spec_lift']:+.3f}" if ps["mean_spec_lift"] is not None else "—"
        p2_s = f"{ps['mean_panel2_delta_rcr']:+.3f}" if ps["mean_panel2_delta_rcr"] is not None else "—"
        lines.append(
            f"| `{p_name}` | {ps['count_runs']} | **{ps['mean_rcr']:.3f}** | {ps['sd_rcr']:.3f} | "
            f"{ps['mean_full_rec']*100:.1f}% | {ps['mean_raw_L_over_O']:.2f} | {lift_s} | {p2_s} | {ps['mean_spec_chars']:.0f} |"
        )
    lines.append("")

    # 7. Design K Spec-Cap Ablation
    lines.append("## 7. Design K: 3,000 vs 1,000-Char Spec-Cap Ablation (4 Labs)")
    lines.append("")
    lines.append("| Model | 3k RCR | 1k RCR | Δ RCR | 3k Full-Rec | 1k Full-Rec | Δ Full-Rec | 1k Spec Chars |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mid, mdata in cap["models"].items():
        c3 = mdata["cap_3000"]
        c1 = mdata["cap_1000"]
        lines.append(
            f"| {SHORT_NAMES.get(mid, mid)} | {c3['rcr_mean']:.3f} | {c1['rcr_mean']:.3f} | "
            f"{c1['rcr_mean'] - c3['rcr_mean']:+.3f} | {c3['full_recovery_rate']*100:.1f}% | "
            f"{c1['full_recovery_rate']*100:.1f}% | {(c1['full_recovery_rate']-c3['full_recovery_rate'])*100:+.1f} pp | "
            f"{np.mean(c1['spec_chars']):.0f} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    items = _load_json(REPO_ROOT / "data" / "private" / "test_v1.0.0.json")
    baselines = _load_json(REPO_ROOT / "results" / "v1.0.0" / "baselines.json")
    validation = _load_json(REPO_ROOT / "results" / "v1.0.0" / "validation.json")
    sec_panel = _load_json(REPO_ROOT / "paper" / "ablations" / "secondary_panel_v1.json")
    spec_cap = _load_json(REPO_ROOT / "paper" / "ablations" / "spec_cap_1000_v1.json")
    raw_analytics = _load_json(REPO_ROOT / "paper" / "analysis" / "v1_analytics_raw.json")
    dec_ids = [d.model_id for d in DEFAULT_DECODERS]

    pub_by_model: dict[str, dict[str, Any]] = {}
    runs_by_model: dict[str, list[dict[str, Any]]] = {}

    for model_id, slug in SWEEP_MODELS + [EXPERT_MODEL]:
        pub_by_model[model_id] = _load_json(REPO_ROOT / "results" / "v1.0.0" / f"{slug}.json")
        rdir = REPO_ROOT / "data" / "private" / "runs" / "v1.0.0" / slug
        run_files = sorted(rdir.glob("run_*.json"))
        runs_by_model[model_id] = [_load_json(rf) for rf in run_files]

    leaderboard = build_leaderboard_table(pub_by_model, runs_by_model, sec_panel)
    lofo_audit = compute_symmetric_lofo_audit(pub_by_model, sec_panel)
    bpe_tax, scored = compute_bpe_symbol_tax(items, runs_by_model, dec_ids)
    scaling_p2 = compute_scaling_and_panel2_synthesis(pub_by_model, sec_panel)
    global_anova = compute_global_nested_anova(items, runs_by_model, dec_ids)
    shared_failures = compute_shared_failure_audit(items, runs_by_model, scored)
    taxonomy = compute_spec_taxonomy_and_correlations(pub_by_model, runs_by_model, scored, sec_panel)

    # Summarize lambda sensitivity & pairwise bootstrap from v1_analytics_raw.json
    lam_per = raw_analytics["lambda_sensitivity"]["per_lambda"]
    rhos = [v["spearman_rho"] for v in lam_per.values() if v["spearman_rho"] is not None]
    taus = [v["kendall_tau"] for v in lam_per.values() if v["kendall_tau"] is not None]
    lambda_summary = {
        "lambdas": raw_analytics["lambda_sensitivity"]["lambdas"],
        "min_spearman_rho": min(rhos),
        "min_kendall_tau": min(taus),
        "per_lambda": {
            k: {
                "spearman_rho": v["spearman_rho"],
                "kendall_tau": v["kendall_tau"],
                "top5": v["ranking"][:5],
            }
            for k, v in lam_per.items()
        },
    }

    pb = raw_analytics["pairwise_bootstrap"]
    pairs = [dict(p) for p in pb["pairs"]]
    # Compute exact step-down Holm-Bonferroni adjusted p-values across all 105 pairs
    order = sorted(range(len(pairs)), key=lambda idx: float(pairs[idx]["p_value"]))
    m_tests = len(pairs)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(pairs[idx]["p_value"]) * (m_tests - rank))
        running_max = max(running_max, adj)
        pairs[idx]["p_holm"] = round(running_max, 6)
        pairs[idx]["significant_holm_0_05"] = bool(running_max < 0.05)

    n_sig_unadj = sum(1 for p in pairs if p.get("significant_005") or p.get("significant_0_05") or p.get("ci95_low", 0) > 0 or p.get("ci95_high", 0) < 0)
    n_sig_holm = sum(1 for p in pairs if p["significant_holm_0_05"])
    neon_pairs = [
        p for p in pairs
        if p["model_a"] == "google/gemini-4-neon" or p["model_b"] == "google/gemini-4-neon"
    ]
    pairwise_summary = {
        "n_boot": pb["n_boot"],
        "seed": pb["seed"],
        "num_pairs": len(pairs),
        "num_significant_unadjusted": n_sig_unadj,
        "num_significant_holm": n_sig_holm,
        "neon_vs_all_14": neon_pairs,
    }

    # 16-slot accuracy matrix (Primary & Secondary)
    slot_matrix_p1 = {
        m: pub_by_model[m]["slot_accuracy"] for m, _ in SWEEP_MODELS + [EXPERT_MODEL]
    }
    slot_matrix_p2 = {
        m: sec_panel["models"][slug]["secondary_slot_accuracy"]
        for m, slug in SWEEP_MODELS + [EXPERT_MODEL]
        if slug in sec_panel["models"]
    }

    payload = {
        "schema": "codebook-relay-v1-deep-dive/1",
        "dataset_version": "1.0.0",
        "n_sweep_models": len(SWEEP_MODELS),
        "n_runs_per_model": 5,
        "n_items": len(items),
        "validation": validation,
        "baselines": baselines,
        "leaderboard": leaderboard,
        "symmetric_lofo_audit": lofo_audit,
        "bpe_symbol_tax": bpe_tax,
        "scaling_and_panel2": scaling_p2,
        "lambda_sensitivity_summary": lambda_summary,
        "global_nested_anova": global_anova,
        "within_model_anova_mean": raw_analytics["variance_decomposition"]["mean_across_models"],
        "pairwise_bootstrap_summary": pairwise_summary,
        "shared_failure_audit": shared_failures,
        "spec_taxonomy_and_correlations": taxonomy,
        "spec_cap_1000_ablation": spec_cap,
        "slot_accuracy_primary": slot_matrix_p1,
        "slot_accuracy_secondary": slot_matrix_p2,
    }

    out_json = REPO_ROOT / "paper" / "analysis" / "v1_metrics.json"
    out_md = REPO_ROOT / "paper" / "analysis" / "v1_deep_dive.md"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    write_deep_dive_md(payload, out_md)
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)")
    print(f"Wrote {out_md} ({out_md.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

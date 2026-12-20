#!/usr/bin/env python3
"""Reproducible v0.1.0 deep-dive quantitative analysis for Codebook Relay.

Reads:
  - data/private/test_v0.1.0.json (read-only; NEVER emits raw private sentences)
  - data/private/runs/v0.1.0/<model>/run_{1..5}.json (30 archived runs)
  - results/v0.1.0/*.json (cross-verification of published metrics)

Writes:
  - paper/analysis/v01_metrics.json (sanitized aggregate & structural metrics)

Usage:
  python paper/analysis/analyze_v01.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_language_bench.config import DEFAULT_DECODERS, REPAIR_LAMBDA
from ai_language_bench.schema import get_slot_p_max
from ai_language_bench.scorer import (
    active_fact_slots,
    compute_pass_at_k,
    compute_slot_weights,
    hierarchical_bootstrap_ci,
    score_run,
    validate_message,
)

V01_SLOT_P_MAX = get_slot_p_max("0.1.0")

MODELS = [
    ("google/gemini-4-neon", "google__gemini-4-neon"),
    ("anthropic/claude-opus-5.5", "anthropic__claude-opus-5.5"),
    ("google/gemini-4-carbon", "google__gemini-4-carbon"),
    ("anthropic/claude-fable-5.2", "anthropic__claude-fable-5.2"),
    ("openai/gpt-6.3-astra", "openai__gpt-6.3-astra"),
    ("openai/gpt-6.2-sol", "openai__gpt-6.2-sol"),
]

LAMBDAS = [1.0, 1.25, 1.5, 2.0, 3.0]

TOKENIZER_SPECS = [
    ("gpt4o_o200k", "Xenova/gpt-4o", "GPT-4o o200k_base BPE (200k vocab)"),
    ("qwen35_9b", "Qwen/Qwen3.5-9B", "Qwen3.5-9B decoder-native BPE (248k vocab)"),
    (
        "ministral_8b",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "Ministral-3-8B decoder-native BPE (131k vocab)",
    ),
    ("gpt2_50k", "gpt2", "GPT-2 classic BPE (50k vocab)"),
]

# Grounded manual+rule taxonomy assignment for all 30 archived v0.1.0 specs
# Verified by inspecting every spec's syntax template, delimiters, and lexicon.
SPEC_PARADIGM: dict[tuple[str, int], str] = {
    # Neon: 1-2 core pipes + sigil-prefixed optional fields
    ("google/gemini-4-neon", 1): "hybrid_pipe_sigil",
    ("google/gemini-4-neon", 2): "hybrid_pipe_sigil",
    ("google/gemini-4-neon", 3): "hybrid_pipe_sigil",
    ("google/gemini-4-neon", 4): "hybrid_pipe_sigil",
    ("google/gemini-4-neon", 5): "hybrid_pipe_sigil",
    # Opus: space-separated core + sigil-prefixed optional fields
    ("anthropic/claude-opus-5.5", 1): "sigil_dsl",
    ("anthropic/claude-opus-5.5", 2): "sigil_dsl",
    ("anthropic/claude-opus-5.5", 3): "sigil_dsl",
    ("anthropic/claude-opus-5.5", 4): "sigil_dsl",
    ("anthropic/claude-opus-5.5", 5): "sigil_dsl",
    # Carbon: fixed 7-column positional pipe records (S1|S2|...|S7)
    ("google/gemini-4-carbon", 1): "positional_pipe_record",
    ("google/gemini-4-carbon", 2): "positional_pipe_record",
    ("google/gemini-4-carbon", 3): "positional_pipe_record",
    ("google/gemini-4-carbon", 4): "positional_pipe_record",
    ("google/gemini-4-carbon", 5): "positional_pipe_record",
    # Fable: space-separated explicit-keyword sigil DSL
    ("anthropic/claude-fable-5.2", 1): "sigil_dsl",
    ("anthropic/claude-fable-5.2", 2): "sigil_dsl",
    ("anthropic/claude-fable-5.2", 3): "sigil_dsl",
    ("anthropic/claude-fable-5.2", 4): "sigil_dsl",
    ("anthropic/claude-fable-5.2", 5): "sigil_dsl",
    # Astra: telegraphic/compressed English + single-letter verb micro-lexicon
    ("openai/gpt-6.3-astra", 1): "telegraphic_micro_lexicon",
    ("openai/gpt-6.3-astra", 2): "telegraphic_micro_lexicon",
    ("openai/gpt-6.3-astra", 3): "telegraphic_micro_lexicon",
    ("openai/gpt-6.3-astra", 4): "telegraphic_micro_lexicon",
    ("openai/gpt-6.3-astra", 5): "telegraphic_micro_lexicon",
    # Sol: R2 is 7-col positional pipe record; R1/R3/R4/R5 are hybrid pipe+sigil
    ("openai/gpt-6.2-sol", 1): "hybrid_pipe_sigil",
    ("openai/gpt-6.2-sol", 2): "positional_pipe_record",
    ("openai/gpt-6.2-sol", 3): "hybrid_pipe_sigil",
    ("openai/gpt-6.2-sol", 4): "hybrid_pipe_sigil",
    ("openai/gpt-6.2-sol", 5): "hybrid_pipe_sigil",
}


def load_test_items() -> list[dict[str, Any]]:
    path = REPO_ROOT / "data" / "private" / "test_v0.1.0.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all_runs() -> dict[str, list[dict[str, Any]]]:
    runs_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_id, slug in MODELS:
        model_runs: list[dict[str, Any]] = []
        for r in range(1, 6):
            p = REPO_ROOT / "data" / "private" / "runs" / "v0.1.0" / slug / f"run_{r}.json"
            with p.open("r", encoding="utf-8") as f:
                model_runs.append(json.load(f))
        runs_by_model[model_id] = model_runs
    return runs_by_model


def verify_against_published(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    dec_ids: list[str],
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Score all 30 runs at lambda=1.5 and verify exact match with results/v0.1.0/*.json."""
    scored: dict[str, list[Any]] = {}
    verification: dict[str, Any] = {}
    for model_id, slug in MODELS:
        pub_path = REPO_ROOT / "results" / "v0.1.0" / f"{slug}.json"
        with pub_path.open("r", encoding="utf-8") as f:
            pub = json.load(f)

        run_scores = [
            score_run(
                items,
                rec["messages"],
                rec["decoded_with_spec"],
                dec_ids,
                lam=REPAIR_LAMBDA,
                slot_p_max=V01_SLOT_P_MAX,
            )
            for rec in runs_by_model[model_id]
        ]
        scored[model_id] = run_scores

        rcr_mean = round(float(np.mean([r.rcr for r in run_scores])), 4)
        full_rec = round(float(np.mean([r.full_recovery_rate for r in run_scores])), 4)
        pass_k = round(compute_pass_at_k(run_scores), 4)
        worst = round(float(min(r.rcr for r in run_scores)), 4)

        pm = pub["metrics"]
        diffs = {
            "rcr_mean_diff": round(abs(rcr_mean - pm["rcr_mean"]), 6),
            "full_rec_diff": round(abs(full_rec - pm["full_recovery_rate"]), 6),
            "pass_at_k_diff": round(abs(pass_k - pm["pass_at_k"]), 6),
            "worst_run_diff": round(abs(worst - pm["rcr_worst_run"]), 6),
        }
        verification[model_id] = {
            "recomputed": {
                "rcr_mean": rcr_mean,
                "full_recovery_rate": full_rec,
                "pass_at_k": pass_k,
                "rcr_worst_run": worst,
                "per_run_rcr": [round(r.rcr, 4) for r in run_scores],
                "per_run_full_rec": [round(r.full_recovery_rate, 4) for r in run_scores],
                "per_run_raw_ratio": [round(r.mean_raw_ratio, 4) for r in run_scores],
                "spec_lift": pm.get("spec_lift"),
                "nospec_rcr": pm.get("nospec_rcr"),
                "lofo_rcr": pm.get("lofo_rcr"),
                "cost_usd": pub["model_usage"]["cost_usd"],
                "reasoning_tokens": pub["model_usage"]["reasoning_tokens"],
                "repair_runs": pub["model_usage"]["repair_runs"],
            },
            "max_abs_diff_vs_published": max(diffs.values()),
            "exact_match": max(diffs.values()) <= 1e-4,
        }
    return scored, verification


def compute_lambda_sensitivity(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    dec_ids: list[str],
) -> dict[str, Any]:
    """Sweep lambda in [1.0, 1.25, 1.5, 2.0, 3.0] and compute rank correlations vs lambda=1.5."""
    by_lambda: dict[str, dict[str, Any]] = {}
    model_scores_by_lam: dict[float, list[float]] = {}
    run30_scores_by_lam: dict[float, list[float]] = {}

    for lam in LAMBDAS:
        m_means: dict[str, float] = {}
        m_vec: list[float] = []
        r30_vec: list[float] = []
        for model_id, _ in MODELS:
            rcrs = [
                score_run(
                    items,
                    rec["messages"],
                    rec["decoded_with_spec"],
                    dec_ids,
                    lam=lam,
                    slot_p_max=V01_SLOT_P_MAX,
                ).rcr
                for rec in runs_by_model[model_id]
            ]
            mean_v = float(np.mean(rcrs))
            m_means[model_id] = round(mean_v, 4)
            m_vec.append(mean_v)
            r30_vec.extend(rcrs)
        model_scores_by_lam[lam] = m_vec
        run30_scores_by_lam[lam] = r30_vec
        ranking = [m for m, _ in sorted(m_means.items(), key=lambda kv: kv[1], reverse=True)]
        by_lambda[str(lam)] = {
            "model_rcr": m_means,
            "ranking": ranking,
        }

    ref_m = model_scores_by_lam[1.5]
    ref_r = run30_scores_by_lam[1.5]
    for lam in LAMBDAS:
        rho_m, p_rho_m = spearmanr(ref_m, model_scores_by_lam[lam])
        tau_m, p_tau_m = kendalltau(ref_m, model_scores_by_lam[lam])
        rho_r, p_rho_r = spearmanr(ref_r, run30_scores_by_lam[lam])
        tau_r, p_tau_r = kendalltau(ref_r, run30_scores_by_lam[lam])
        by_lambda[str(lam)]["vs_lambda_1_5"] = {
            "model_spearman_rho": round(float(rho_m), 4),
            "model_spearman_p": round(float(p_rho_m), 6),
            "model_kendall_tau": round(float(tau_m), 4),
            "model_kendall_p": round(float(p_tau_m), 6),
            "run30_spearman_rho": round(float(rho_r), 4),
            "run30_spearman_p": round(float(p_rho_r), 8),
            "run30_kendall_tau": round(float(tau_r), 4),
            "run30_kendall_p": round(float(p_tau_r), 8),
            "ranking_identical_to_1_5": (
                by_lambda[str(lam)]["ranking"] == by_lambda["1.5"]["ranking"]
            ),
        }

    return {
        "lambdas": LAMBDAS,
        "reference_lambda": 1.5,
        "sweep": by_lambda,
    }


def compute_bpe_token_vs_byte_rcr(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    scored_default: dict[str, list[Any]],
) -> dict[str, Any]:
    """Compare ASCII Byte-RCR vs BPE Token-RCR across 4 BPE tokenizers."""
    results: dict[str, Any] = {
        "tokenizers": {},
        "byte_reference": {},
    }

    # Byte-level reference per model
    byte_rcr_vec: list[float] = []
    eng_total_bytes = sum(len(it["sentence"].encode("utf-8")) for it in items)
    for model_id, _ in MODELS:
        r_list = scored_default[model_id]
        b_rcr = float(np.mean([r.rcr for r in r_list]))
        b_ratio = float(np.mean([r.mean_raw_ratio for r in r_list]))
        pooled_ratio = float(
            np.mean([r.total_message_bytes / r.total_english_bytes for r in r_list])
        )
        byte_rcr_vec.append(b_rcr)
        results["byte_reference"][model_id] = {
            "byte_rcr": round(b_rcr, 4),
            "mean_item_byte_ratio": round(b_ratio, 4),
            "corpus_byte_ratio": round(pooled_ratio, 4),
        }

    byte_ranking = [
        m
        for m, _ in sorted(
            results["byte_reference"].items(), key=lambda kv: kv[1]["byte_rcr"], reverse=True
        )
    ]
    results["byte_ranking"] = byte_ranking

    for tok_key, repo_id, desc in TOKENIZER_SPECS:
        tok = Tokenizer.from_pretrained(repo_id)
        vocab_size = tok.get_vocab_size()

        eng_tok_by_id = {
            it["id"]: len(tok.encode(it["sentence"], add_special_tokens=False).ids) for it in items
        }
        tot_eng_tok = sum(eng_tok_by_id.values())
        eng_bytes_per_tok = eng_total_bytes / tot_eng_tok

        per_model: dict[str, Any] = {}
        tok_rcr_vec: list[float] = []

        for model_id, _ in MODELS:
            run_tok_rcrs: list[float] = []
            run_tok_ratios_mean: list[float] = []
            run_tok_ratios_corpus: list[float] = []
            run_msg_bpt: list[float] = []

            for rec, rscore in zip(runs_by_model[model_id], scored_default[model_id]):
                tot_o_tok = 0
                tot_e_tok = 0.0
                tot_l_tok = 0
                tot_l_bytes = 0
                item_ratios: list[float] = []

                for isc in rscore.item_scores:
                    iid = isc.item_id
                    o_tok = eng_tok_by_id[iid]
                    tot_o_tok += o_tok
                    msg = rec["messages"].get(iid)
                    if isc.valid_message and isinstance(msg, str):
                        l_tok = len(tok.encode(msg, add_special_tokens=False).ids)
                        e_tok = l_tok + REPAIR_LAMBDA * (1.0 - isc.chance_fidelity) * o_tok
                        tot_l_tok += l_tok
                        tot_l_bytes += isc.message_bytes
                        item_ratios.append(l_tok / o_tok)
                    else:
                        e_tok = (1.0 + REPAIR_LAMBDA) * o_tok
                    tot_e_tok += e_tok

                run_tok_rcrs.append(tot_o_tok / tot_e_tok if tot_e_tok > 0 else 0.0)
                run_tok_ratios_mean.append(float(np.mean(item_ratios)) if item_ratios else 0.0)
                run_tok_ratios_corpus.append(tot_l_tok / tot_o_tok if tot_o_tok > 0 else 0.0)
                run_msg_bpt.append(tot_l_bytes / tot_l_tok if tot_l_tok > 0 else 0.0)

            mean_tok_rcr = float(np.mean(run_tok_rcrs))
            mean_tok_ratio = float(np.mean(run_tok_ratios_mean))
            corpus_tok_ratio = float(np.mean(run_tok_ratios_corpus))
            msg_bpt = float(np.mean(run_msg_bpt))
            b_rcr = results["byte_reference"][model_id]["byte_rcr"]
            b_ratio = results["byte_reference"][model_id]["corpus_byte_ratio"]

            # BPE fragmentation penalty: how much worse token ratio is vs byte ratio
            # (> 1.0 means BPE fragments the invented language more than plain English)
            bpe_tax_ratio = corpus_tok_ratio / b_ratio if b_ratio > 0 else 0.0

            tok_rcr_vec.append(mean_tok_rcr)
            per_model[model_id] = {
                "token_rcr": round(mean_tok_rcr, 4),
                "per_run_token_rcr": [round(x, 4) for x in run_tok_rcrs],
                "mean_item_token_ratio": round(mean_tok_ratio, 4),
                "corpus_token_ratio": round(corpus_tok_ratio, 4),
                "byte_rcr": round(b_rcr, 4),
                "delta_token_minus_byte_rcr": round(mean_tok_rcr - b_rcr, 4),
                "msg_bytes_per_token": round(msg_bpt, 4),
                "bpe_fragmentation_tax": round(bpe_tax_ratio, 4),
            }

        tok_ranking = [
            m for m, _ in sorted(per_model.items(), key=lambda kv: kv[1]["token_rcr"], reverse=True)
        ]
        rho, p_rho = spearmanr(byte_rcr_vec, tok_rcr_vec)
        tau, p_tau = kendalltau(byte_rcr_vec, tok_rcr_vec)

        results["tokenizers"][tok_key] = {
            "hf_repo": repo_id,
            "description": desc,
            "vocab_size": vocab_size,
            "english_total_tokens_60items": tot_eng_tok,
            "english_mean_tokens_per_item": round(tot_eng_tok / len(items), 3),
            "english_bytes_per_token": round(eng_bytes_per_tok, 4),
            "token_ranking": tok_ranking,
            "ranking_matches_byte_rcr": tok_ranking == byte_ranking,
            "spearman_rho_vs_byte_rcr": round(float(rho), 4),
            "spearman_p": round(float(p_rho), 6),
            "kendall_tau_vs_byte_rcr": round(float(tau), 4),
            "kendall_p": round(float(p_tau), 6),
            "models": per_model,
        }

    return results


def compute_variance_decomposition(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    dec_ids: list[str],
) -> dict[str, Any]:
    """ANOVA / sum-of-squares variance decomposition across models, runs/specs, items, and decoders.

    Constructs the complete 4D tensor Y[m, r, i, d] = single-decoder item_rcr
    with shape (6 models, 5 runs, 60 items, 3 decoders) = 5,400 observations.
    """
    n_m, n_r, n_i, n_d = len(MODELS), 5, len(items), len(dec_ids)
    y = np.zeros((n_m, n_r, n_i, n_d), dtype=float)

    for m_idx, (model_id, _) in enumerate(MODELS):
        for r_idx, rec in enumerate(runs_by_model[model_id]):
            for d_idx, did in enumerate(dec_ids):
                sc = score_run(
                    items,
                    rec["messages"],
                    rec["decoded_with_spec"],
                    [did],
                    lam=REPAIR_LAMBDA,
                    slot_p_max=V01_SLOT_P_MAX,
                )
                for i_idx, isc in enumerate(sc.item_scores):
                    y[m_idx, r_idx, i_idx, d_idx] = isc.item_rcr

    # 1. Global nested ANOVA decomposition (orthogonal sum of squares)
    # Factors: Model (M), Run nested in Model (R(M)), Item (I), Decoder (D),
    #          Model x Item (M*I), Model x Decoder (M*D), Residual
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
        ss_model
        + ss_run_in_model
        + ss_item
        + ss_decoder
        + ss_model_x_item
        + ss_model_x_decoder
    )

    global_decomp = {
        "n_observations": int(y.size),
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

    # 2. Within-model variance decomposition (each model has 5 runs x 60 items x 3 decoders = 900 obs)
    within_model: dict[str, Any] = {}
    for m_idx, (model_id, _) in enumerate(MODELS):
        ym = y[m_idx]  # (5, 60, 3)
        gm = ym.mean()
        sst = float(np.sum((ym - gm) ** 2))
        rm = ym.mean(axis=(1, 2), keepdims=True)
        im = ym.mean(axis=(0, 2), keepdims=True)
        dm = ym.mean(axis=(0, 1), keepdims=True)
        rim = ym.mean(axis=2, keepdims=True)

        ss_r = float(np.sum((rm - gm) ** 2) * n_i * n_d)
        ss_i = float(np.sum((im - gm) ** 2) * n_r * n_d)
        ss_d = float(np.sum((dm - gm) ** 2) * n_r * n_i)
        ss_ri = float(np.sum((rim - rm - im + gm) ** 2) * n_d)
        ss_res = sst - (ss_r + ss_i + ss_d + ss_ri)

        within_model[model_id] = {
            "mean_single_decoder_item_rcr": round(float(gm), 4),
            "total_sd": round(float(np.std(ym)), 4),
            "variance_shares_pct": {
                "run_spec": round(100.0 * ss_r / sst, 2),
                "item": round(100.0 * ss_i / sst, 2),
                "decoder": round(100.0 * ss_d / sst, 2),
                "run_x_item": round(100.0 * ss_ri / sst, 2),
                "residual_decoder_interaction": round(100.0 * ss_res / sst, 2),
            },
        }

    return {
        "global_nested_anova": global_decomp,
        "within_model_anova": within_model,
    }


def compute_pairwise_bootstrap(
    scored_default: dict[str, list[Any]],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired-item hierarchical bootstrap across all 15 model pairs.

    Items (n=60) are paired across models A and B (same resampled item indices);
    runs (k=5) are resampled independently per model since each model's 5 runs
    are independent language designs.
    """
    rng = np.random.default_rng(seed)
    model_ids = [m for m, _ in MODELS]
    n_runs = 5
    n_items = len(scored_default[model_ids[0]][0].item_scores)

    o_mats = {
        m: np.array([[sc.english_bytes for sc in r.item_scores] for r in scored_default[m]], dtype=float)
        for m in model_ids
    }
    e_mats = {
        m: np.array([[sc.effective_bytes for sc in r.item_scores] for r in scored_default[m]], dtype=float)
        for m in model_ids
    }
    point_rcrs = {m: float(np.mean([r.rcr for r in scored_default[m]])) for m in model_ids}

    pairs: list[dict[str, Any]] = []
    for i in range(len(model_ids)):
        for j in range(i + 1, len(model_ids)):
            ma, mb = model_ids[i], model_ids[j]
            oa, ea = o_mats[ma], e_mats[ma]
            ob, eb = o_mats[mb], e_mats[mb]
            diffs = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                i_idx = rng.integers(0, n_items, size=n_items)
                ra_idx = rng.integers(0, n_runs, size=n_runs)
                rb_idx = rng.integers(0, n_runs, size=n_runs)
                rcr_a = (oa[np.ix_(ra_idx, i_idx)].sum(axis=1) / ea[np.ix_(ra_idx, i_idx)].sum(axis=1)).mean()
                rcr_b = (ob[np.ix_(rb_idx, i_idx)].sum(axis=1) / eb[np.ix_(rb_idx, i_idx)].sum(axis=1)).mean()
                diffs[b] = rcr_a - rcr_b

            point_diff = point_rcrs[ma] - point_rcrs[mb]
            ci_lo = float(np.quantile(diffs, 0.025))
            ci_hi = float(np.quantile(diffs, 0.975))
            # Two-sided bootstrap p-value with +1/(B+1) continuity correction
            p_le = (float(np.sum(diffs <= 0.0)) + 1.0) / (n_boot + 1.0)
            p_ge = (float(np.sum(diffs >= 0.0)) + 1.0) / (n_boot + 1.0)
            p_two = min(1.0, 2.0 * min(p_le, p_ge))

            pairs.append(
                {
                    "model_a": ma,
                    "model_b": mb,
                    "diff_a_minus_b": round(point_diff, 4),
                    "ci95_low": round(ci_lo, 4),
                    "ci95_high": round(ci_hi, 4),
                    "p_value": round(p_two, 5),
                    "significant_alpha_0_05": bool(ci_lo > 0.0 or ci_hi < 0.0),
                }
            )

    # Holm-Bonferroni correction across the 15 pairs
    order = sorted(range(len(pairs)), key=lambda idx: pairs[idx]["p_value"])
    m_tests = len(pairs)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pairs[idx]["p_value"] * (m_tests - rank))
        running_max = max(running_max, adj)
        pairs[idx]["p_holm"] = round(running_max, 5)
        pairs[idx]["significant_holm_0_05"] = bool(running_max < 0.05)

    return {
        "n_boot": n_boot,
        "seed": seed,
        "method": "paired_item_hierarchical_run_bootstrap",
        "num_pairs": len(pairs),
        "num_significant_unadjusted": sum(1 for p in pairs if p["significant_alpha_0_05"]),
        "num_significant_holm": sum(1 for p in pairs if p["significant_holm_0_05"]),
        "pairs": pairs,
    }


def compute_boilerplate_estimate(
    items: list[dict[str, Any]],
    scored_default: dict[str, list[Any]],
) -> dict[str, Any]:
    """Estimate active-fact span byte share vs syntactic/framing boilerplate in v0.1.0."""
    closed_enum_slots = {"tense", "modality", "negated", "relation", "time_rel"}

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        eng_bytes_list: list[int] = []
        span_sum_list: list[int] = []
        open_fact_bytes_list: list[int] = []
        minimal_fact_bytes_list: list[int] = []

        for it in subset:
            eb = len(it["sentence"].encode("utf-8"))
            active = active_fact_slots(it)
            spans = it["spans"]
            span_sum = sum(int(spans[s]) for s in active)

            # Open-class literal fact strings (names, verbs, objects, qty, unit, places, time_val, sub_*)
            open_parts = []
            enum_count = 0
            for s in active:
                val = it["facts"][s]
                if s in closed_enum_slots:
                    enum_count += 1
                else:
                    open_parts.append(str(val))
            # Open literal content with 1-byte space separators
            open_bytes = len(" ".join(open_parts).encode("utf-8"))
            # Add 1 byte per closed-class enum slot (idealized 1-char codebook flag)
            minimal_bytes = open_bytes + enum_count

            eng_bytes_list.append(eb)
            span_sum_list.append(span_sum)
            open_fact_bytes_list.append(open_bytes)
            minimal_fact_bytes_list.append(minimal_bytes)

        tot_eng = sum(eng_bytes_list)
        tot_span = sum(span_sum_list)
        tot_open = sum(open_fact_bytes_list)
        tot_min = sum(minimal_fact_bytes_list)

        return {
            "n_items": len(subset),
            "mean_english_bytes": round(float(np.mean(eng_bytes_list)), 2),
            "mean_active_span_bytes": round(float(np.mean(span_sum_list)), 2),
            "active_span_share": round(tot_span / tot_eng, 4),
            "framing_boilerplate_share": round(1.0 - (tot_span / tot_eng), 4),
            "span_only_implied_rcr_ceiling": round(tot_eng / tot_span, 4),
            "mean_open_literal_bytes": round(float(np.mean(open_fact_bytes_list)), 2),
            "mean_minimal_fact_plus_1b_enum_bytes": round(float(np.mean(minimal_fact_bytes_list)), 2),
            "minimal_fact_ratio_L_over_O": round(tot_min / tot_eng, 4),
            "minimal_fact_implied_rcr_ceiling": round(tot_eng / tot_min, 4),
        }

    overall = _summarize(items)
    core = _summarize([it for it in items if it["stratum"] == "core"])
    hidden = _summarize([it for it in items if it["stratum"] != "core"])

    # Compare each model's corpus L/O against the span-share and minimal-fact floor
    model_vs_floor: dict[str, Any] = {}
    span_share = overall["active_span_share"]
    min_ratio = overall["minimal_fact_ratio_L_over_O"]
    for model_id, _ in MODELS:
        r_list = scored_default[model_id]
        corpus_lo = float(np.mean([r.total_message_bytes / r.total_english_bytes for r in r_list]))
        model_vs_floor[model_id] = {
            "corpus_L_over_O": round(corpus_lo, 4),
            "ratio_vs_active_span_bytes": round(corpus_lo / span_share, 4),
            "ratio_vs_minimal_fact_bytes": round(corpus_lo / min_ratio, 4),
            "compresses_below_active_spans": corpus_lo < span_share,
            "compresses_below_minimal_facts": corpus_lo < min_ratio,
        }

    return {
        "overall_60items": overall,
        "core_40items": core,
        "hidden_20items": hidden,
        "model_comparison_vs_floors": model_vs_floor,
    }


def count_spec_examples(spec: str) -> int:
    """Robustly count full sentence-level decode examples in a spec (line-by-line)."""
    m = re.search(r"(?:^|\n)\s*(?:\d+\)?\.?\s*)?EXAMPLES?:?\s*\n", spec, flags=re.IGNORECASE)
    lines = (spec[m.end() :] if m else "\n".join(spec.splitlines()[-10:])).splitlines()

    # 1. "In:" / "Out:" pairs
    n_in = sum(1 for l in lines if re.match(r"^\s*In:\s*", l))
    if n_in > 0:
        return n_in

    # 2. Inline " -> " with a decoded English sentence (>=5 words after ->) on the same line
    n_inline = sum(1 for l in lines if " -> " in l and len(l.split(" -> ", 1)[1].split()) >= 5)
    if n_inline > 0:
        return n_inline

    # 3. Standalone lines starting with "= " or "-> " with >=5 words
    n_eq = sum(1 for l in lines if re.match(r"^\s*(?:=|->)\s+", l) and len(l.split()) >= 6)
    if n_eq > 0:
        return n_eq

    # 4. Unlabelled code/English sentence pairs at the end of the spec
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


def compute_spec_structural_metrics_and_taxonomy(
    runs_by_model: dict[str, list[dict[str, Any]]],
    scored_default: dict[str, list[Any]],
    verification: dict[str, Any],
    bpe_results: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-run spec structural metrics, correlations, and 30-spec taxonomy."""
    per_run_rows: list[dict[str, Any]] = []
    gpt4o_models = bpe_results["tokenizers"]["gpt4o_o200k"]["models"]

    for model_id, _ in MODELS:
        pass_k = verification[model_id]["recomputed"]["pass_at_k"]
        spec_lift_r1 = verification[model_id]["recomputed"]["spec_lift"]
        for r_idx, (rec, rscore) in enumerate(
            zip(runs_by_model[model_id], scored_default[model_id]), start=1
        ):
            spec = rec["spec"]
            lines = spec.splitlines()
            non_empty_lines = [l for l in lines if l.strip()]
            non_ws = re.sub(r"\s+", "", spec)
            sym_count = sum(1 for ch in non_ws if not ch.isalnum())
            sym_density = sym_count / max(1, len(non_ws))

            msgs = [m for m in rec["messages"].values() if isinstance(m, str)]
            mean_pipes_per_msg = float(np.mean([m.count("|") for m in msgs])) if msgs else 0.0
            delimiter_style = (
                "positional_pipe"
                if mean_pipes_per_msg >= 4.0
                else ("hybrid_pipe_sigil" if mean_pipes_per_msg >= 0.3 else "space_sigil")
            )

            uses_underscore_join = bool(
                re.search(r"Harbor_Desk|New_York|\"_\" = space|_ joins|_ = space", spec)
            )
            has_verb_micro_lexicon = bool(
                re.search(
                    r"(Verb numbers:|1 inspect|k check|~ar\s*=|Short verbs|verb code)", spec, re.I
                )
            )
            ex_count = count_spec_examples(spec)
            paradigm = SPEC_PARADIGM[(model_id, r_idx)]
            tok_rcr_run = gpt4o_models[model_id]["per_run_token_rcr"][r_idx - 1]

            per_run_rows.append(
                {
                    "model_id": model_id,
                    "run_index": r_idx,
                    "paradigm": paradigm,
                    "delimiter_style": delimiter_style,
                    "spec_chars": len(spec),
                    "spec_lines": len(lines),
                    "spec_non_empty_lines": len(non_empty_lines),
                    "avg_line_len": round(len(spec) / max(1, len(non_empty_lines)), 2),
                    "example_count": ex_count,
                    "symbol_density": round(sym_density, 4),
                    "mean_pipes_per_msg": round(mean_pipes_per_msg, 2),
                    "uses_underscore_join": uses_underscore_join,
                    "has_verb_micro_lexicon": has_verb_micro_lexicon,
                    "rcr": round(rscore.rcr, 4),
                    "gpt4o_token_rcr": round(tok_rcr_run, 4),
                    "full_rec": round(rscore.full_recovery_rate, 4),
                    "raw_L_over_O": round(rscore.mean_raw_ratio, 4),
                    "weighted_fidelity": round(rscore.mean_weighted_fidelity, 4),
                    "spec_lift_run1": spec_lift_r1 if r_idx == 1 else None,
                    "model_pass_at_5": pass_k,
                }
            )

    # Correlations across all 30 runs
    features = [
        "spec_chars",
        "spec_lines",
        "avg_line_len",
        "example_count",
        "symbol_density",
        "mean_pipes_per_msg",
    ]
    targets_30 = ["rcr", "gpt4o_token_rcr", "full_rec", "raw_L_over_O", "model_pass_at_5"]
    correlations_30: dict[str, dict[str, Any]] = {}
    for feat in features:
        x = [row[feat] for row in per_run_rows]
        correlations_30[feat] = {}
        for tgt in targets_30:
            y = [row[tgt] for row in per_run_rows]
            r_val, r_p = pearsonr(x, y)
            rho_val, rho_p = spearmanr(x, y)
            correlations_30[feat][tgt] = {
                "pearson_r": round(float(r_val), 4),
                "pearson_p": round(float(r_p), 5),
                "spearman_rho": round(float(rho_val), 4),
                "spearman_p": round(float(rho_p), 5),
            }

    # Correlations with Run-1 Spec Lift (n=6)
    r1_rows = [row for row in per_run_rows if row["run_index"] == 1]
    correlations_spec_lift_n6: dict[str, Any] = {}
    for feat in features:
        x = [row[feat] for row in r1_rows]
        y = [row["spec_lift_run1"] for row in r1_rows]
        r_val, r_p = pearsonr(x, y)
        rho_val, rho_p = spearmanr(x, y)
        correlations_spec_lift_n6[feat] = {
            "pearson_r": round(float(r_val), 4),
            "pearson_p": round(float(r_p), 5),
            "spearman_rho": round(float(rho_val), 4),
            "spearman_p": round(float(rho_p), 5),
        }

    # Taxonomy summary by paradigm
    by_paradigm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_run_rows:
        by_paradigm[row["paradigm"]].append(row)

    taxonomy_summary: dict[str, Any] = {}
    for paradigm, rows in sorted(
        by_paradigm.items(), key=lambda kv: -float(np.mean([r["rcr"] for r in kv[1]]))
    ):
        model_counts = Counter(r["model_id"] for r in rows)
        r1_lifts = [r["spec_lift_run1"] for r in rows if r["spec_lift_run1"] is not None]
        taxonomy_summary[paradigm] = {
            "count_specs": len(rows),
            "counts_per_model": dict(model_counts),
            "mean_rcr": round(float(np.mean([r["rcr"] for r in rows])), 4),
            "sd_rcr": round(float(np.std([r["rcr"] for r in rows], ddof=1)), 4)
            if len(rows) > 1
            else 0.0,
            "mean_gpt4o_token_rcr": round(
                float(np.mean([r["gpt4o_token_rcr"] for r in rows])), 4
            ),
            "mean_full_rec": round(float(np.mean([r["full_rec"] for r in rows])), 4),
            "mean_raw_L_over_O": round(float(np.mean([r["raw_L_over_O"] for r in rows])), 4),
            "mean_example_count": round(float(np.mean([r["example_count"] for r in rows])), 2),
            "mean_symbol_density": round(float(np.mean([r["symbol_density"] for r in rows])), 4),
            "mean_spec_lift_r1": round(float(np.mean(r1_lifts)), 4) if r1_lifts else None,
        }

    return {
        "per_run_specs": per_run_rows,
        "correlations_n30": correlations_30,
        "correlations_spec_lift_n6": correlations_spec_lift_n6,
        "taxonomy_summary": taxonomy_summary,
    }


def compute_case_study_diagnostics(
    items: list[dict[str, Any]],
    runs_by_model: dict[str, list[dict[str, Any]]],
    scored_default: dict[str, list[Any]],
    dec_ids: list[str],
) -> dict[str, Any]:
    """Compute exact sanitized counts backing the 5 qualitative root-cause case studies."""
    items_by_id = {it["id"]: it for it in items}

    # 1. Opus 5.5 underscore root cause across runs 1-5
    opus_runs = []
    for r_idx, (rec, rscore) in enumerate(
        zip(
            runs_by_model["anthropic/claude-opus-5.5"],
            scored_default["anthropic/claude-opus-5.5"],
        ),
        start=1,
    ):
        slot_errs = Counter()
        us_errs = Counter()
        loc_confusion = 0
        for isc in rscore.item_scores:
            iid = isc.item_id
            gold_rec = items_by_id[iid]["facts"].get("recipient")
            for s, ok in isc.slot_majority.items():
                if not ok:
                    slot_errs[s] += 1
                    preds = [rec["decoded_with_spec"][d].get(iid, {}).get(s) for d in dec_ids]
                    if any(p and "_" in str(p) for p in preds):
                        us_errs[s] += 1
                    if s == "recipient":
                        loc_preds = [
                            rec["decoded_with_spec"][d].get(iid, {}).get("location")
                            for d in dec_ids
                        ]
                        if any(
                            lp and gold_rec and gold_rec.lower() in str(lp).lower()
                            for lp in loc_preds
                        ):
                            loc_confusion += 1
        opus_runs.append(
            {
                "run": r_idx,
                "rcr": round(rscore.rcr, 4),
                "full_rec": round(rscore.full_recovery_rate, 4),
                "recipient_acc": round(rscore.slot_accuracy.get("recipient", 0.0), 4),
                "actor_acc": round(rscore.slot_accuracy.get("actor", 0.0), 4),
                "slot_error_counts": dict(slot_errs),
                "underscore_error_counts": dict(us_errs),
                "recipient_leaked_into_location_count": loc_confusion,
            }
        )

    # 2. Carbon Run 3 relation cliff
    c3_rec = runs_by_model["google/gemini-4-carbon"][2]
    c3_score = scored_default["google/gemini-4-carbon"][2]
    c3_by_gold_rel: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    c3_fallback_to_because = 0
    c3_wrong_total = 0
    for isc in c3_score.item_scores:
        if "relation" in isc.slot_majority:
            iid = isc.item_id
            gold_rel = items_by_id[iid]["facts"]["relation"]
            c3_by_gold_rel[gold_rel]["total"] += 1
            if isc.slot_majority["relation"] == 1:
                c3_by_gold_rel[gold_rel]["correct"] += 1
            else:
                c3_wrong_total += 1
                preds = [c3_rec["decoded_with_spec"][d].get(iid, {}).get("relation") for d in dec_ids]
                if preds.count("because") >= 2:
                    c3_fallback_to_because += 1

    # 3. Sol Run 1 literal-English ":" escape hatch
    sol_r1 = runs_by_model["openai/gpt-6.2-sol"][0]
    sol_r1_msgs = sol_r1["messages"]
    sol_r1_colon_escape = sum(
        1 for m in sol_r1_msgs.values() if isinstance(m, str) and m.startswith(":")
    )
    sol_r1_codebook = sum(1 for m in sol_r1_msgs.values() if isinstance(m, str) and "|" in m)
    sol_r1_core_codebook = sum(
        1
        for it in items
        if it["stratum"] == "core" and "|" in (sol_r1_msgs.get(it["id"]) or "")
    )
    sol_r1_hidden_codebook = sum(
        1
        for it in items
        if it["stratum"] != "core" and "|" in (sol_r1_msgs.get(it["id"]) or "")
    )

    # 4. Astra: per-slot accuracy mean across 5 runs & no-spec vs with-spec
    astra_slot_acc: dict[str, float] = {}
    all_slots = sorted(scored_default["openai/gpt-6.3-astra"][0].slot_accuracy.keys())
    for s in all_slots:
        astra_slot_acc[s] = round(
            float(
                np.mean(
                    [r.slot_accuracy[s] for r in scored_default["openai/gpt-6.3-astra"]]
                )
            ),
            4,
        )

    # 5. Fable: slots at 100.0% across all 5 runs and item-level pass^5 stability
    fable_slot_acc: dict[str, float] = {}
    for s in all_slots:
        fable_slot_acc[s] = round(
            float(
                np.mean(
                    [r.slot_accuracy[s] for r in scored_default["anthropic/claude-fable-5.2"]]
                )
            ),
            4,
        )
    fable_perfect_slots = [s for s, v in fable_slot_acc.items() if v == 1.0]

    return {
        "opus_5_5_underscore_root_cause": opus_runs,
        "carbon_run3_relation_cliff": {
            "overall_relation_acc": round(c3_score.slot_accuracy.get("relation", 0.0), 4),
            "overall_full_rec": round(c3_score.full_recovery_rate, 4),
            "by_gold_relation": dict(c3_by_gold_rel),
            "wrong_total": c3_wrong_total,
            "majority_fallback_to_because": c3_fallback_to_because,
        },
        "sol_run1_escape_hatch": {
            "total_items": len(items),
            "colon_literal_english_escape_count": sol_r1_colon_escape,
            "codebook_encoded_count": sol_r1_codebook,
            "codebook_in_core_40": sol_r1_core_codebook,
            "codebook_in_hidden_20": sol_r1_hidden_codebook,
            "run1_L_over_O": round(scored_default["openai/gpt-6.2-sol"][0].mean_raw_ratio, 4),
            "run2_invalid_none_count": scored_default["openai/gpt-6.2-sol"][1].invalid_count,
        },
        "astra_slot_accuracy_5run_mean": astra_slot_acc,
        "fable_reliability_profile": {
            "perfect_100pct_slots_count": len(fable_perfect_slots),
            "perfect_100pct_slots": fable_perfect_slots,
            "slot_accuracy_5run_mean": fable_slot_acc,
        },
    }


def main() -> None:
    items = load_test_items()
    runs_by_model = load_all_runs()
    dec_ids = [d.model_id for d in DEFAULT_DECODERS]

    scored_default, verification = verify_against_published(items, runs_by_model, dec_ids)
    for m, v in verification.items():
        if not v["exact_match"]:
            raise RuntimeError(f"Mismatch vs published results for {m}: {v}")

    lambda_sweep = compute_lambda_sensitivity(items, runs_by_model, dec_ids)
    bpe_vs_byte = compute_bpe_token_vs_byte_rcr(items, runs_by_model, scored_default)
    var_decomp = compute_variance_decomposition(items, runs_by_model, dec_ids)
    pairwise_boot = compute_pairwise_bootstrap(scored_default, n_boot=10000, seed=42)
    boilerplate = compute_boilerplate_estimate(items, scored_default)
    spec_struct = compute_spec_structural_metrics_and_taxonomy(
        runs_by_model, scored_default, verification, bpe_vs_byte
    )
    case_studies = compute_case_study_diagnostics(items, runs_by_model, scored_default, dec_ids)

    payload = {
        "schema": "codebook-relay-v01-deep-dive/1",
        "dataset_version": "v0.1.0",
        "n_models": len(MODELS),
        "n_runs_per_model": 5,
        "n_total_runs": 30,
        "n_items": len(items),
        "decoder_panel": dec_ids,
        "published_verification": verification,
        "lambda_sensitivity": lambda_sweep,
        "bpe_token_vs_byte_rcr": bpe_vs_byte,
        "variance_decomposition": var_decomp,
        "pairwise_bootstrap": pairwise_boot,
        "boilerplate_estimate": boilerplate,
        "spec_structure_and_taxonomy": spec_struct,
        "case_study_diagnostics": case_studies,
    }

    out_path = REPO_ROOT / "paper" / "analysis" / "v01_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print("Verification against results/v0.1.0/: ALL 6 MODELS EXACT MATCH")


if __name__ == "__main__":
    main()

"""Publication-grade offline analytics: lambda sweep, Token-RCR, variance decomposition, bootstrap tests, spec features."""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from scipy import stats

from .config import DEFAULT_DECODERS, REPAIR_LAMBDA, DecoderSpec, WorkspacePaths
from .schema import get_slot_p_max
from .scorer import RunScore, _score_single_view, compute_pass_at_k, score_run


class TokenizerAdapter(Protocol):
    """Minimal tokenizer interface for offline Token-RCR evaluation."""

    name: str
    backend: str

    def count_tokens(self, text: str) -> int: ...


class FallbackRegexTokenizer:
    """Documented deterministic pure-Python BPE-style fallback tokenizer (used when HF/tiktoken are unavailable).

    Splits ASCII text into GPT-style pre-tokens (words, 1-3 digit chunks, punctuation, whitespace)
    and chunks alphabetic words longer than 6 characters into ceil(len/4) subword pieces.
    """

    _PRETOK = re.compile(r"[A-Za-z]+|\d{1,3}|[^\sA-Za-z0-9]|\s+")

    def __init__(self, name: str = "fallback-ascii-bpe-approx") -> None:
        self.name = name
        self.backend = "fallback-regex"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        total = 0
        for tok in self._PRETOK.findall(text):
            if tok.isspace():
                # Spaces merge with following word in BPE; only count multi-space runs as extra tokens.
                if len(tok) > 1:
                    total += len(tok) - 1
            elif tok.isalpha() and len(tok) > 6:
                total += math.ceil(len(tok) / 4.0)
            else:
                total += 1
        return max(1, total)


class TiktokenAdapter:
    """Adapter wrapping `tiktoken` BPE encodings when installed."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken  # type: ignore[import-not-found]

        self._enc = tiktoken.get_encoding(encoding_name)
        self.name = f"tiktoken:{encoding_name}"
        self.backend = "tiktoken"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._enc.encode(text, disallowed_special=()))


class HFTokenizersAdapter:
    """Adapter wrapping HuggingFace `tokenizers.Tokenizer` loaded from local JSON or HF Hub."""

    def __init__(self, name: str, tokenizer_obj: Any) -> None:
        self.name = name
        self.backend = "hf-tokenizers"
        self._tok = tokenizer_obj

    @classmethod
    def from_file(cls, path: str | Path, name: str | None = None) -> HFTokenizersAdapter:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        p = Path(path)
        return cls(name=name or f"hf-file:{p.stem}", tokenizer_obj=Tokenizer.from_file(str(p)))

    @classmethod
    def from_hf_repo(cls, hf_repo: str, *, allow_download: bool = False) -> HFTokenizersAdapter:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok_path = hf_hub_download(
            repo_id=hf_repo,
            filename="tokenizer.json",
            local_files_only=not allow_download,
        )
        return cls(name=f"hf:{hf_repo}", tokenizer_obj=Tokenizer.from_file(str(tok_path)))

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text, add_special_tokens=False).ids)


def load_available_tokenizers(
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    *,
    allow_hf_download: bool = False,
    tokenizer_files: Mapping[str, str | Path] | None = None,
    include_fallback: bool = True,
) -> list[TokenizerAdapter]:
    """Load all available offline tokenizers (explicit local files, HF decoder tokenizers, tiktoken, and fallback)."""
    adapters: list[TokenizerAdapter] = []
    seen_names: set[str] = set()

    if tokenizer_files:
        for name, path in tokenizer_files.items():
            try:
                ad = HFTokenizersAdapter.from_file(path, name=name)
                adapters.append(ad)
                seen_names.add(ad.name)
            except Exception:
                continue

    for dec in decoders:
        try:
            ad = HFTokenizersAdapter.from_hf_repo(dec.hf_repo, allow_download=allow_hf_download)
            if ad.name not in seen_names:
                adapters.append(ad)
                seen_names.add(ad.name)
        except Exception:
            continue

    for enc_name in ("o200k_base", "cl100k_base"):
        try:
            ad_t = TiktokenAdapter(enc_name)
            if ad_t.name not in seen_names:
                adapters.append(ad_t)
                seen_names.add(ad_t.name)
        except Exception:
            continue

    if include_fallback or not adapters:
        fb = FallbackRegexTokenizer()
        if fb.name not in seen_names:
            adapters.append(fb)
    return adapters


def load_archived_model_runs(
    paths: WorkspacePaths,
    *,
    model_slugs: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    """Load private test items and archived model run files (`run_*.json`), skipping `_archive*` folders."""
    if not paths.test_path.is_file():
        raise FileNotFoundError(f"Test dataset not found at {paths.test_path}")
    test_items: list[dict[str, Any]] = json.loads(paths.test_path.read_text(encoding="utf-8"))

    if not paths.runs_dir.is_dir():
        raise FileNotFoundError(f"Archived runs directory not found at {paths.runs_dir}")

    runs_by_model: dict[str, list[dict[str, Any]]] = {}
    inferred_decoders: list[str] = []
    filter_set = set(model_slugs) if model_slugs else None

    for subdir in sorted(paths.runs_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("_"):
            continue
        if filter_set is not None and subdir.name not in filter_set:
            continue
        run_files = sorted(subdir.glob("run_*.json"))
        if not run_files:
            continue
        recs: list[dict[str, Any]] = []
        model_id = subdir.name
        for rf in run_files:
            rec = json.loads(rf.read_text(encoding="utf-8"))
            if "decoded_with_spec" not in rec or "messages" not in rec:
                continue
            model_id = str(rec.get("model_id") or subdir.name)
            if not inferred_decoders and isinstance(rec.get("decoded_with_spec"), dict):
                inferred_decoders = list(rec["decoded_with_spec"].keys())
            recs.append(rec)
        if recs:
            runs_by_model[model_id] = recs

    if not inferred_decoders:
        inferred_decoders = [d.model_id for d in DEFAULT_DECODERS]
    return test_items, runs_by_model, inferred_decoders


def _safe_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | None]:
    if len(xs) < 2 or len(xs) != len(ys):
        return {"spearman_rho": None, "spearman_p": None, "kendall_tau": None, "kendall_p": None}
    if np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return {"spearman_rho": None, "spearman_p": None, "kendall_tau": None, "kendall_p": None}
    sp = stats.spearmanr(xs, ys)
    kt = stats.kendalltau(xs, ys)
    return {
        "spearman_rho": None if math.isnan(float(sp.statistic)) else round(float(sp.statistic), 4),
        "spearman_p": None if math.isnan(float(sp.pvalue)) else round(float(sp.pvalue), 6),
        "kendall_tau": None if math.isnan(float(kt.statistic)) else round(float(kt.statistic), 4),
        "kendall_p": None if math.isnan(float(kt.pvalue)) else round(float(kt.pvalue), 6),
    }


def _safe_pearson_spearman(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | None]:
    n = len(xs)
    if n < 3 or n != len(ys):
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }
    if np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }
    pr = stats.pearsonr(xs, ys)
    sp = stats.spearmanr(xs, ys)
    return {
        "n": n,
        "pearson_r": None if math.isnan(float(pr.statistic)) else round(float(pr.statistic), 4),
        "pearson_p": None if math.isnan(float(pr.pvalue)) else round(float(pr.pvalue), 6),
        "spearman_rho": None if math.isnan(float(sp.statistic)) else round(float(sp.statistic), 4),
        "spearman_p": None if math.isnan(float(sp.pvalue)) else round(float(sp.pvalue), 6),
    }


def lambda_sensitivity_sweep(
    items: Sequence[dict[str, Any]],
    runs_by_model: Mapping[str, Sequence[dict[str, Any]]],
    decoder_ids: Sequence[str],
    *,
    lambdas: Sequence[float] = (1.0, 1.25, 1.5, 2.0, 3.0),
    ref_lambda: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Sweep repair penalty lambda and compute Spearman rho & Kendall tau rank correlations vs ref_lambda."""
    all_lambdas = sorted(set(float(x) for x in lambdas) | {float(ref_lambda)})
    models = sorted(runs_by_model.keys())
    scores_by_lam: dict[float, dict[str, float]] = {}

    for lam in all_lambdas:
        lam_map: dict[str, float] = {}
        for m in models:
            rcrs = [
                score_run(items, rec["messages"], rec["decoded_with_spec"], decoder_ids, lam=lam, slot_p_max=slot_p_max).rcr
                for rec in runs_by_model[m]
            ]
            lam_map[m] = float(np.mean(rcrs)) if rcrs else 0.0
        scores_by_lam[lam] = lam_map

    ref_vec = [scores_by_lam[float(ref_lambda)][m] for m in models]
    per_lambda: dict[str, Any] = {}
    for lam in [float(x) for x in lambdas]:
        vec = [scores_by_lam[lam][m] for m in models]
        ranked = sorted(models, key=lambda m: scores_by_lam[lam][m], reverse=True)
        corr = _safe_rank_corr(vec, ref_vec)
        per_lambda[f"{lam:g}"] = {
            "lambda": lam,
            "model_rcr": {m: round(scores_by_lam[lam][m], 4) for m in ranked},
            "ranking": ranked,
            **corr,
        }

    return {
        "ref_lambda": float(ref_lambda),
        "lambdas": [float(x) for x in lambdas],
        "per_lambda": per_lambda,
    }


def _score_run_token_rcr(
    items: Sequence[dict[str, Any]],
    messages: Mapping[str, Any],
    run_score: RunScore,
    tokenizer: TokenizerAdapter,
    *,
    lam: float = REPAIR_LAMBDA,
) -> tuple[float, float]:
    """Compute Token-RCR and mean raw token ratio (T_msg / T_eng) for a single scored run."""
    item_by_id = {it["id"]: it for it in items}
    tot_o_tok = 0
    tot_e_tok = 0.0
    valid_ratios: list[float] = []

    for sc in run_score.item_scores:
        it = item_by_id[sc.item_id]
        o_tok = max(1, tokenizer.count_tokens(it["sentence"]))
        if sc.valid_message:
            msg = messages.get(sc.item_id) or ""
            l_tok = tokenizer.count_tokens(msg)
            e_tok = l_tok + lam * (1.0 - sc.chance_fidelity) * o_tok
            valid_ratios.append(l_tok / o_tok)
        else:
            e_tok = (1.0 + lam) * o_tok
        tot_o_tok += o_tok
        tot_e_tok += e_tok

    tok_rcr = tot_o_tok / tot_e_tok if tot_e_tok > 0 else 0.0
    mean_tok_ratio = float(np.mean(valid_ratios)) if valid_ratios else 0.0
    return tok_rcr, mean_tok_ratio


def compute_token_vs_byte_rcr(
    items: Sequence[dict[str, Any]],
    runs_by_model: Mapping[str, Sequence[dict[str, Any]]],
    decoder_ids: Sequence[str],
    tokenizers: Sequence[TokenizerAdapter],
    *,
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare ASCII Byte-RCR against BPE Token-RCR across all supplied tokenizers."""
    models = sorted(runs_by_model.keys())
    run_scores_by_model: dict[str, list[RunScore]] = {
        m: [
            score_run(items, rec["messages"], rec["decoded_with_spec"], decoder_ids, lam=lam, slot_p_max=slot_p_max)
            for rec in runs_by_model[m]
        ]
        for m in models
    }

    byte_summary: dict[str, dict[str, float]] = {}
    for m in models:
        rs = run_scores_by_model[m]
        byte_summary[m] = {
            "byte_rcr": float(np.mean([r.rcr for r in rs])) if rs else 0.0,
            "mean_byte_ratio": float(np.mean([r.mean_raw_ratio for r in rs])) if rs else 0.0,
        }

    byte_vec = [byte_summary[m]["byte_rcr"] for m in models]
    by_tokenizer: dict[str, Any] = {}

    for tok in tokenizers:
        per_model: dict[str, Any] = {}
        tok_vec: list[float] = []
        for m in models:
            tok_rcrs: list[float] = []
            tok_ratios: list[float] = []
            for rec, rs in zip(runs_by_model[m], run_scores_by_model[m]):
                trcr, tratio = _score_run_token_rcr(items, rec["messages"], rs, tok, lam=lam)
                tok_rcrs.append(trcr)
                tok_ratios.append(tratio)
            mean_tok_rcr = float(np.mean(tok_rcrs)) if tok_rcrs else 0.0
            mean_tok_ratio = float(np.mean(tok_ratios)) if tok_ratios else 0.0
            b_rcr = byte_summary[m]["byte_rcr"]
            b_ratio = byte_summary[m]["mean_byte_ratio"]
            tok_vec.append(mean_tok_rcr)
            per_model[m] = {
                "byte_rcr": round(b_rcr, 4),
                "token_rcr": round(mean_tok_rcr, 4),
                "rcr_delta": round(mean_tok_rcr - b_rcr, 4),
                "token_to_byte_rcr_ratio": round(mean_tok_rcr / b_rcr, 4) if b_rcr > 0 else None,
                "mean_byte_ratio": round(b_ratio, 4),
                "mean_token_ratio": round(mean_tok_ratio, 4),
                "per_run_token_rcr": [round(x, 4) for x in tok_rcrs],
            }

        ranked_byte = sorted(models, key=lambda m: byte_summary[m]["byte_rcr"], reverse=True)
        ranked_tok = sorted(models, key=lambda m: per_model[m]["token_rcr"], reverse=True)
        by_tokenizer[tok.name] = {
            "tokenizer_name": tok.name,
            "backend": tok.backend,
            "byte_ranking": ranked_byte,
            "token_ranking": ranked_tok,
            "rank_correlation_vs_byte": _safe_rank_corr(byte_vec, tok_vec),
            "models": {m: per_model[m] for m in ranked_tok},
        }

    return {
        "lambda": float(lam),
        "tokenizers_evaluated": [t.name for t in tokenizers],
        "by_tokenizer": by_tokenizer,
    }


def _anova_3way(y: np.ndarray) -> dict[str, Any]:
    """Balanced 3-way (R x I x D) random-effects ANOVA variance decomposition."""
    R, I, D = y.shape
    grand = float(y.mean())
    ss_total = float(np.sum((y - grand) ** 2))

    m_r = y.mean(axis=(1, 2), keepdims=True)
    m_i = y.mean(axis=(0, 2), keepdims=True)
    m_d = y.mean(axis=(0, 1), keepdims=True)

    m_ri = y.mean(axis=2, keepdims=True)
    m_rd = y.mean(axis=1, keepdims=True)
    m_id = y.mean(axis=0, keepdims=True)

    ss_r = float(I * D * np.sum((m_r - grand) ** 2))
    ss_i = float(R * D * np.sum((m_i - grand) ** 2))
    ss_d = float(R * I * np.sum((m_d - grand) ** 2))

    ss_ri = float(D * np.sum((m_ri - m_r - m_i + grand) ** 2))
    ss_rd = float(I * np.sum((m_rd - m_r - m_d + grand) ** 2))
    ss_id = float(R * np.sum((m_id - m_i - m_d + grand) ** 2))

    ss_rid = float(np.sum((y - m_ri - m_rd - m_id + m_r + m_i + m_d - grand) ** 2))

    # Mean squares & unbiased ANOVA variance components (clamped at 0)
    ms_r = ss_r / max(1, R - 1) if R > 1 else 0.0
    ms_i = ss_i / max(1, I - 1) if I > 1 else 0.0
    ms_d = ss_d / max(1, D - 1) if D > 1 else 0.0
    ms_ri = ss_ri / max(1, (R - 1) * (I - 1)) if (R > 1 and I > 1) else 0.0
    ms_rd = ss_rd / max(1, (R - 1) * (D - 1)) if (R > 1 and D > 1) else 0.0
    ms_id = ss_id / max(1, (I - 1) * (D - 1)) if (I > 1 and D > 1) else 0.0
    ms_rid = ss_rid / max(1, (R - 1) * (I - 1) * (D - 1)) if (R > 1 and I > 1 and D > 1) else 0.0

    var_rid = max(0.0, ms_rid)
    var_ri = max(0.0, (ms_ri - ms_rid) / D) if (R > 1 and I > 1) else 0.0
    var_rd = max(0.0, (ms_rd - ms_rid) / I) if (R > 1 and D > 1) else 0.0
    var_id = max(0.0, (ms_id - ms_rid) / R) if (I > 1 and D > 1) else 0.0
    var_r = max(0.0, (ms_r - ms_ri - ms_rd + ms_rid) / (I * D)) if R > 1 else 0.0
    var_i = max(0.0, (ms_i - ms_ri - ms_id + ms_rid) / (R * D)) if I > 1 else 0.0
    var_d = max(0.0, (ms_d - ms_rd - ms_id + ms_rid) / (R * I)) if D > 1 else 0.0

    var_sum = var_r + var_i + var_d + var_ri + var_rd + var_id + var_rid

    def _share(val: float, denom: float) -> float:
        return round(val / denom, 4) if denom > 1e-12 else 0.0

    return {
        "shape": {"runs": R, "items": I, "decoders": D},
        "grand_mean_item_rcr": round(grand, 4),
        "total_variance": round(float(np.var(y)), 6),
        "ss_shares": {
            "run": _share(ss_r, ss_total),
            "item": _share(ss_i, ss_total),
            "decoder": _share(ss_d, ss_total),
            "run_x_item": _share(ss_ri, ss_total),
            "run_x_decoder": _share(ss_rd, ss_total),
            "item_x_decoder": _share(ss_id, ss_total),
            "residual_3way": _share(ss_rid, ss_total),
        },
        "variance_components": {
            "run": round(var_r, 6),
            "item": round(var_i, 6),
            "decoder": round(var_d, 6),
            "run_x_item": round(var_ri, 6),
            "run_x_decoder": round(var_rd, 6),
            "item_x_decoder": round(var_id, 6),
            "residual_3way": round(var_rid, 6),
        },
        "variance_shares": {
            "run": _share(var_r, var_sum),
            "item": _share(var_i, var_sum),
            "decoder": _share(var_d, var_sum),
            "run_x_item": _share(var_ri, var_sum),
            "run_x_decoder": _share(var_rd, var_sum),
            "item_x_decoder": _share(var_id, var_sum),
            "residual_3way": _share(var_rid, var_sum),
        },
    }


def _anova_2way(y: np.ndarray) -> dict[str, Any]:
    """Balanced 2-way (R x I) random-effects ANOVA variance decomposition for majority-voted item RCR."""
    R, I = y.shape
    grand = float(y.mean())
    ss_total = float(np.sum((y - grand) ** 2))
    m_r = y.mean(axis=1, keepdims=True)
    m_i = y.mean(axis=0, keepdims=True)

    ss_r = float(I * np.sum((m_r - grand) ** 2))
    ss_i = float(R * np.sum((m_i - grand) ** 2))
    ss_ri = float(np.sum((y - m_r - m_i + grand) ** 2))

    ms_r = ss_r / max(1, R - 1) if R > 1 else 0.0
    ms_i = ss_i / max(1, I - 1) if I > 1 else 0.0
    ms_ri = ss_ri / max(1, (R - 1) * (I - 1)) if (R > 1 and I > 1) else 0.0

    var_ri = max(0.0, ms_ri)
    var_r = max(0.0, (ms_r - ms_ri) / I) if R > 1 else 0.0
    var_i = max(0.0, (ms_i - ms_ri) / R) if I > 1 else 0.0
    var_sum = var_r + var_i + var_ri

    def _share(val: float, denom: float) -> float:
        return round(val / denom, 4) if denom > 1e-12 else 0.0

    return {
        "shape": {"runs": R, "items": I},
        "grand_mean_item_rcr": round(grand, 4),
        "ss_shares": {
            "run": _share(ss_r, ss_total),
            "item": _share(ss_i, ss_total),
            "run_x_item_residual": _share(ss_ri, ss_total),
        },
        "variance_shares": {
            "run": _share(var_r, var_sum),
            "item": _share(var_i, var_sum),
            "run_x_item_residual": _share(var_ri, var_sum),
        },
    }


def decompose_variance(
    items: Sequence[dict[str, Any]],
    runs_by_model: Mapping[str, Sequence[dict[str, Any]]],
    decoder_ids: Sequence[str],
    *,
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Decompose item-level RCR variance across runs/specs, items, and decoders (per model + pooled mean)."""
    per_model: dict[str, Any] = {}
    models = sorted(runs_by_model.keys())

    for m in models:
        recs = runs_by_model[m]
        if not recs:
            continue
        R = len(recs)
        I = len(items)
        D = len(decoder_ids)
        mat_3d = np.zeros((R, I, D), dtype=float)
        mat_2d = np.zeros((R, I), dtype=float)

        for r_idx, rec in enumerate(recs):
            maj_sc = score_run(items, rec["messages"], rec["decoded_with_spec"], decoder_ids, lam=lam, slot_p_max=slot_p_max)
            mat_2d[r_idx, :] = [sc.item_rcr for sc in maj_sc.item_scores]
            for d_idx, did in enumerate(decoder_ids):
                _, _, dec_item_scores = _score_single_view(
                    items,
                    rec["messages"],
                    rec["decoded_with_spec"],
                    [did],
                    min_votes=1,
                    lam=lam,
                    slot_p_max=slot_p_max,
                )
                mat_3d[r_idx, :, d_idx] = [sc.item_rcr for sc in dec_item_scores]

        per_model[m] = {
            "three_way_run_item_decoder": _anova_3way(mat_3d),
            "two_way_majority_run_item": _anova_2way(mat_2d),
        }

    # Mean variance shares across evaluated models for quick paper summary
    pooled_3way_keys = ("run", "item", "decoder", "run_x_item", "run_x_decoder", "item_x_decoder", "residual_3way")
    pooled_2way_keys = ("run", "item", "run_x_item_residual")
    mean_3way_var = {
        k: round(float(np.mean([per_model[m]["three_way_run_item_decoder"]["variance_shares"][k] for m in per_model])), 4)
        for k in pooled_3way_keys
    } if per_model else {}
    mean_3way_ss = {
        k: round(float(np.mean([per_model[m]["three_way_run_item_decoder"]["ss_shares"][k] for m in per_model])), 4)
        for k in pooled_3way_keys
    } if per_model else {}
    mean_2way_var = {
        k: round(float(np.mean([per_model[m]["two_way_majority_run_item"]["variance_shares"][k] for m in per_model])), 4)
        for k in pooled_2way_keys
    } if per_model else {}

    return {
        "metric": "item_rcr",
        "lambda": float(lam),
        "mean_across_models": {
            "three_way_variance_shares": mean_3way_var,
            "three_way_ss_shares": mean_3way_ss,
            "two_way_majority_variance_shares": mean_2way_var,
        },
        "per_model": per_model,
    }


def pairwise_bootstrap_tests(
    items: Sequence[dict[str, Any]],
    runs_by_model: Mapping[str, Sequence[dict[str, Any]]],
    decoder_ids: Sequence[str],
    *,
    lam: float = REPAIR_LAMBDA,
    n_boot: int = 5000,
    seed: int = 42,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Paired-item hierarchical bootstrap significance tests across all unordered model pairs."""
    item_ids = [it["id"] for it in items]
    n_items = len(item_ids)
    o_mats: dict[str, np.ndarray] = {}
    e_mats: dict[str, np.ndarray] = {}
    item_rcr_means: dict[str, np.ndarray] = {}
    point_rcrs: dict[str, float] = {}

    for m, recs in runs_by_model.items():
        if not recs:
            continue
        run_scores = [
            score_run(items, rec["messages"], rec["decoded_with_spec"], decoder_ids, lam=lam, slot_p_max=slot_p_max)
            for rec in recs
        ]
        point_rcrs[m] = float(np.mean([rs.rcr for rs in run_scores]))
        run_maps = [{sc.item_id: sc for sc in rs.item_scores} for rs in run_scores]
        o_mats[m] = np.array([[rm[iid].english_bytes for iid in item_ids] for rm in run_maps], dtype=float)
        e_mats[m] = np.array([[rm[iid].effective_bytes for iid in item_ids] for rm in run_maps], dtype=float)
        item_rcr_means[m] = np.mean(
            np.array([[rm[iid].item_rcr for iid in item_ids] for rm in run_maps], dtype=float),
            axis=0,
        )

    ordered_models = sorted(point_rcrs.keys(), key=lambda m: point_rcrs[m], reverse=True)
    rng = np.random.default_rng(seed)
    pairs_out: list[dict[str, Any]] = []

    for m_a, m_b in itertools.combinations(ordered_models, 2):
        r_a = o_mats[m_a].shape[0]
        r_b = o_mats[m_b].shape[0]
        diffs = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            i_idx = rng.integers(0, n_items, size=n_items)
            ra_idx = rng.integers(0, r_a, size=r_a)
            rb_idx = rng.integers(0, r_b, size=r_b)
            rcr_a = (o_mats[m_a][np.ix_(ra_idx, i_idx)].sum(axis=1) / e_mats[m_a][np.ix_(ra_idx, i_idx)].sum(axis=1)).mean()
            rcr_b = (o_mats[m_b][np.ix_(rb_idx, i_idx)].sum(axis=1) / e_mats[m_b][np.ix_(rb_idx, i_idx)].sum(axis=1)).mean()
            diffs[b] = rcr_a - rcr_b

        point_diff = point_rcrs[m_a] - point_rcrs[m_b]
        ci_lo = float(np.quantile(diffs, 0.025))
        ci_hi = float(np.quantile(diffs, 0.975))
        n_le = int(np.sum(diffs <= 0.0))
        n_ge = int(np.sum(diffs >= 0.0))
        p_val = min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_boot + 1.0))
        boot_win = float(np.mean(diffs > 0.0))

        # Item-level win rate (ties count as 0.5)
        ia = item_rcr_means[m_a]
        ib = item_rcr_means[m_b]
        item_win = float(np.mean((ia > ib + 1e-12).astype(float) + 0.5 * (np.abs(ia - ib) <= 1e-12).astype(float)))

        pairs_out.append({
            "model_a": m_a,
            "model_b": m_b,
            "mean_rcr_a": round(point_rcrs[m_a], 4),
            "mean_rcr_b": round(point_rcrs[m_b], 4),
            "mean_rcr_diff": round(point_diff, 4),
            "ci95_low": round(ci_lo, 4),
            "ci95_high": round(ci_hi, 4),
            "p_value": round(p_val, 6),
            "boot_win_rate": round(boot_win, 4),
            "item_win_rate": round(item_win, 4),
            "significant_005": bool(p_val < 0.05),
        })

    return {
        "n_boot": n_boot,
        "seed": seed,
        "lambda": float(lam),
        "p_value_method": "two-sided paired-item hierarchical bootstrap with (min(n_le, n_ge)+1)/(n_boot+1) continuity",
        "model_order": ordered_models,
        "pairs": pairs_out,
    }


_DELIMITER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pipe", re.compile(r"\|")),
    ("semicolon", re.compile(r";")),
    ("colon", re.compile(r":")),
    ("comma", re.compile(r",")),
    ("slash", re.compile(r"/")),
    ("equals", re.compile(r"=")),
    ("at_sigil", re.compile(r"@")),
    ("tilde", re.compile(r"~")),
    ("caret_or_bang", re.compile(r"[!^]")),
    ("angle_bracket", re.compile(r"[<>]")),
    ("square_bracket", re.compile(r"[\[\]]")),
    ("brace", re.compile(r"[{}]")),
)

_EXAMPLE_LINE_RE = re.compile(
    r"(?:^\s*(?:ex(?:ample)?s?\s*\d*[:.\-]|\-\s*in:|in:|input:|out:|output:|eng:|enc:|code:|msg:|sentence:))|(?:->|=>)",
    re.IGNORECASE,
)
_RULE_LINE_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+]\s+)")
_MAPPING_LINE_RE = re.compile(r"(?:^|\s)[A-Za-z0-9_~!?@#%^&*+/<>|\\-]{1,8}\s*(?:=|:|->|=>)\s*\S+")
_HEADER_LINE_RE = re.compile(r"^\s*(?:#{1,4}\s+\S|[A-Z][A-Z0-9 /_-]{2,}:?\s*$|={3,}|-{3,})")
_MD_TABLE_RE = re.compile(r"\|.+\|")


def extract_spec_features(spec: str) -> dict[str, Any]:
    """Extract structural features from a language specification string (leak-free metadata)."""
    normalized = (spec or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    non_ws = [ch for ch in normalized if not ch.isspace()]
    n_non_ws = max(1, len(non_ws))

    non_alnum_count = sum(1 for ch in non_ws if not ch.isalnum())
    digit_count = sum(1 for ch in non_ws if ch.isdigit())
    upper_count = sum(1 for ch in non_ws if ch.isupper())

    delimiters = [name for name, pat in _DELIMITER_PATTERNS if pat.search(normalized)]
    example_lines = sum(1 for ln in non_empty if _EXAMPLE_LINE_RE.search(ln))
    rule_lines = sum(1 for ln in non_empty if _RULE_LINE_RE.match(ln))
    mapping_lines = sum(1 for ln in non_empty if _MAPPING_LINE_RE.search(ln))
    header_lines = sum(1 for ln in non_empty if _HEADER_LINE_RE.match(ln))
    md_table_lines = sum(1 for ln in non_empty if _MD_TABLE_RE.search(ln))
    has_table = bool(md_table_lines >= 2 or mapping_lines >= 4)

    return {
        "spec_chars": len(normalized),
        "line_count": len(lines),
        "non_empty_lines": len(non_empty),
        "word_count": len(normalized.split()),
        "avg_line_chars": round(sum(len(ln) for ln in non_empty) / max(1, len(non_empty)), 2),
        "non_alnum_symbol_density": round(non_alnum_count / n_non_ws, 4),
        "digit_density": round(digit_count / n_non_ws, 4),
        "uppercase_density": round(upper_count / n_non_ws, 4),
        "explicit_example_count": example_lines,
        "delimiter_types": delimiters,
        "delimiter_count": len(delimiters),
        "has_table": has_table,
        "rule_line_count": rule_lines,
        "mapping_line_count": mapping_lines,
        "section_header_count": header_lines,
    }


NUMERIC_SPEC_FEATURES: tuple[str, ...] = (
    "spec_chars",
    "line_count",
    "non_empty_lines",
    "word_count",
    "avg_line_chars",
    "non_alnum_symbol_density",
    "digit_density",
    "uppercase_density",
    "explicit_example_count",
    "delimiter_count",
    "has_table",
    "rule_line_count",
    "mapping_line_count",
    "section_header_count",
)


def analyze_spec_features(
    items: Sequence[dict[str, Any]],
    runs_by_model: Mapping[str, Sequence[dict[str, Any]]],
    decoder_ids: Sequence[str],
    *,
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Extract per-run spec structural features and correlate them with RCR, Full-Rec, Spec Lift, and pass^k."""
    per_run_rows: list[dict[str, Any]] = []
    model_pass_rows: list[dict[str, Any]] = []

    for m in sorted(runs_by_model.keys()):
        recs = runs_by_model[m]
        run_scores: list[RunScore] = []
        model_feats: list[dict[str, Any]] = []
        for idx, rec in enumerate(recs, start=1):
            feats = extract_spec_features(rec.get("spec") or "")
            sc = score_run(items, rec["messages"], rec["decoded_with_spec"], decoder_ids, lam=lam, slot_p_max=slot_p_max)
            run_scores.append(sc)
            model_feats.append(feats)

            spec_lift: float | None = None
            decoded_no = rec.get("decoded_no_spec")
            if isinstance(decoded_no, dict) and decoded_no:
                sc_no = score_run(items, rec["messages"], decoded_no, decoder_ids, lam=lam, slot_p_max=slot_p_max)
                spec_lift = sc.rcr - sc_no.rcr

            per_run_rows.append({
                "model_id": m,
                "run_index": int(rec.get("run_index", idx)),
                "rcr": round(sc.rcr, 4),
                "full_recovery_rate": round(sc.full_recovery_rate, 4),
                "spec_lift": round(spec_lift, 4) if spec_lift is not None else None,
                "features": feats,
            })

        if run_scores and model_feats:
            pk = compute_pass_at_k(run_scores)
            agg_feats = {
                f: float(np.mean([float(mf[f]) for mf in model_feats]))
                for f in NUMERIC_SPEC_FEATURES
            }
            model_pass_rows.append({
                "model_id": m,
                "pass_at_k": round(pk, 4),
                "mean_features": {k: round(v, 4) for k, v in agg_feats.items()},
            })

    correlations: dict[str, dict[str, Any]] = {}
    for feat in NUMERIC_SPEC_FEATURES:
        xs_all = [float(r["features"][feat]) for r in per_run_rows]
        ys_rcr = [float(r["rcr"]) for r in per_run_rows]
        ys_full = [float(r["full_recovery_rate"]) for r in per_run_rows]

        lift_pairs = [
            (float(r["features"][feat]), float(r["spec_lift"]))
            for r in per_run_rows
            if r["spec_lift"] is not None
        ]
        xs_lift = [p[0] for p in lift_pairs]
        ys_lift = [p[1] for p in lift_pairs]

        xs_pk = [float(mr["mean_features"][feat]) for mr in model_pass_rows]
        ys_pk = [float(mr["pass_at_k"]) for mr in model_pass_rows]

        correlations[feat] = {
            "vs_rcr": _safe_pearson_spearman(xs_all, ys_rcr),
            "vs_full_recovery_rate": _safe_pearson_spearman(xs_all, ys_full),
            "vs_spec_lift": _safe_pearson_spearman(xs_lift, ys_lift),
            "vs_model_pass_at_k": _safe_pearson_spearman(xs_pk, ys_pk),
        }

    return {
        "run_count": len(per_run_rows),
        "model_count": len(model_pass_rows),
        "correlations": correlations,
        "per_run": per_run_rows,
        "per_model_pass_at_k": model_pass_rows,
    }


def run_full_offline_analysis(
    paths: WorkspacePaths,
    *,
    lambdas: Sequence[float] = (1.0, 1.25, 1.5, 2.0, 3.0),
    n_boot: int = 5000,
    seed: int = 42,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    allow_hf_download: bool = False,
    tokenizer_files: Mapping[str, str | Path] | None = None,
    model_slugs: Sequence[str] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 5 publication-grade offline analyses on archived runs and optionally write sanitized JSON."""
    items, runs_by_model, decoder_ids = load_archived_model_runs(paths, model_slugs=model_slugs)
    p_table = get_slot_p_max(paths.version)
    tokenizers = load_available_tokenizers(
        decoders=decoders,
        allow_hf_download=allow_hf_download,
        tokenizer_files=tokenizer_files,
        include_fallback=True,
    )

    report = {
        "schema": "codebook-relay-analytics/1",
        "version": paths.version,
        "item_count": len(items),
        "model_count": len(runs_by_model),
        "models": sorted(runs_by_model.keys()),
        "decoder_ids": list(decoder_ids),
        "lambda_sensitivity": lambda_sensitivity_sweep(
            items, runs_by_model, decoder_ids, lambdas=lambdas, slot_p_max=p_table
        ),
        "token_vs_byte_rcr": compute_token_vs_byte_rcr(
            items, runs_by_model, decoder_ids, tokenizers, slot_p_max=p_table
        ),
        "variance_decomposition": decompose_variance(
            items, runs_by_model, decoder_ids, slot_p_max=p_table
        ),
        "pairwise_bootstrap": pairwise_bootstrap_tests(
            items, runs_by_model, decoder_ids, n_boot=n_boot, seed=seed, slot_p_max=p_table
        ),
        "spec_structural_features": analyze_spec_features(
            items, runs_by_model, decoder_ids, slot_p_max=p_table
        ),
    }

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report

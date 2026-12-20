"""Hardened deterministic RCR scorer, validators, LOFO audit, pass^k, and hierarchical bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .config import REPAIR_LAMBDA, SPEC_MAX_CHARS
from .normalizer import slot_matches
from .schema import SLOT_P_MAX, UNIVERSAL_SLOTS


def validate_spec(spec: str) -> tuple[bool, str]:
    """Validate spec constraints: <= 3000 chars, printable ASCII (0x20-0x7E) plus LF (0x0A)."""
    if not isinstance(spec, str) or not spec.strip():
        return False, "Spec is empty."
    normalized = spec.replace("\r\n", "\n").replace("\r", "\n")
    if len(normalized) > SPEC_MAX_CHARS:
        return False, f"Spec exceeds {SPEC_MAX_CHARS} chars ({len(normalized)})."
    for idx, ch in enumerate(normalized):
        code = ord(ch)
        if not (0x20 <= code <= 0x7E or code == 0x0A):
            return False, f"Invalid char U+{code:04X} at index {idx} in spec."
    return True, "ok"


def validate_message(msg: Any) -> tuple[bool, str]:
    """Validate encoded message: single-line printable ASCII only (0x20-0x7E)."""
    if not isinstance(msg, str):
        return False, "Message is not a string."
    for idx, ch in enumerate(msg):
        code = ord(ch)
        if not (0x20 <= code <= 0x7E):
            return False, f"Invalid char U+{code:04X} at index {idx} in message."
    return True, "ok"


@dataclass
class ItemScore:
    item_id: str
    stratum: str
    english_bytes: int
    message_bytes: int
    valid_message: bool
    active_slots: list[str]
    slot_weights: dict[str, float]
    slot_majority: dict[str, int]
    slot_per_decoder: dict[str, list[int]]
    raw_weighted_fidelity: float
    unclamped_chance_fidelity: float
    chance_fidelity: float
    effective_bytes: float
    item_rcr: float
    full_recovery: bool


@dataclass
class RunScore:
    rcr: float
    pooled_rcr: float
    mean_raw_ratio: float
    mean_weighted_fidelity: float
    mean_chance_fidelity: float
    full_recovery_rate: float
    invalid_count: int
    total_english_bytes: int
    total_message_bytes: int
    total_effective_bytes: float
    per_decoder_rcr: dict[str, float]
    per_stratum_rcr: dict[str, float]
    in_domain_rcr: float
    hidden_domain_rcr: float
    slot_accuracy: dict[str, float]
    item_scores: list[ItemScore] = field(default_factory=list)
    naturalistic_rcr: float | None = None


def active_fact_slots(item: dict[str, Any]) -> list[str]:
    """Return active ground-truth slots for an item (all non-null slots)."""
    facts = item["facts"]
    return [s for s in UNIVERSAL_SLOTS if facts.get(s) is not None]


def compute_slot_weights(item: dict[str, Any]) -> dict[str, float]:
    """Normalize per-fact English span byte lengths so they sum to 1.0."""
    active = active_fact_slots(item)
    spans = item["spans"]
    raw = {s: max(2, int(spans[s])) for s in active}
    total = sum(raw.values())
    return {s: raw[s] / total for s in active}


def _score_single_view(
    items: Sequence[dict[str, Any]],
    messages: dict[str, Any],
    decoded_by_decoder: dict[str, dict[str, dict[str, Any]]],
    decoder_ids: Sequence[str],
    min_votes: int,
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> tuple[float, float, list[ItemScore]]:
    p_table = slot_p_max if slot_p_max is not None else SLOT_P_MAX
    item_scores: list[ItemScore] = []
    tot_o = 0
    tot_e = 0.0
    pooled_num = 0.0
    pooled_den = 0.0

    for item in items:
        iid = item["id"]
        o_bytes = len(item["sentence"].encode("utf-8"))
        active = active_fact_slots(item)
        weights = compute_slot_weights(item)

        msg = messages.get(iid)
        is_valid, _ = validate_message(msg)
        l_bytes = len(msg.encode("ascii")) if is_valid else 0

        slot_maj: dict[str, int] = {}
        slot_per_dec: dict[str, list[int]] = {}
        for s in active:
            gold_val = item["facts"][s]
            votes: list[int] = []
            for did in decoder_ids:
                pred_rec = decoded_by_decoder.get(did, {}).get(iid) or {}
                votes.append(1 if (is_valid and slot_matches(s, gold_val, pred_rec.get(s))) else 0)
            slot_per_dec[s] = votes
            slot_maj[s] = 1 if sum(votes) >= min_votes else 0

        raw_fid = sum(weights[s] * slot_maj[s] for s in active)
        # Non-clamped per-fact chance correction summed BEFORE clamping at 0.
        unclamped_s = 0.0
        for s in active:
            p_max = p_table[s]
            s_ij = (slot_maj[s] - p_max) / (1.0 - p_max)
            unclamped_s += weights[s] * s_ij
        f_prime = max(0.0, unclamped_s)

        if is_valid:
            e_bytes = l_bytes + lam * (1.0 - f_prime) * o_bytes
            pooled_num += o_bytes * unclamped_s
            pooled_den += o_bytes
        else:
            e_bytes = (1.0 + lam) * o_bytes

        item_rcr = o_bytes / e_bytes if e_bytes > 0 else 0.0
        full_rec = is_valid and all(slot_maj[s] == 1 for s in active)

        tot_o += o_bytes
        tot_e += e_bytes

        item_scores.append(
            ItemScore(
                item_id=iid,
                stratum=item["stratum"],
                english_bytes=o_bytes,
                message_bytes=l_bytes,
                valid_message=is_valid,
                active_slots=active,
                slot_weights=weights,
                slot_majority=slot_maj,
                slot_per_decoder=slot_per_dec,
                raw_weighted_fidelity=raw_fid,
                unclamped_chance_fidelity=unclamped_s,
                chance_fidelity=f_prime,
                effective_bytes=e_bytes,
                item_rcr=item_rcr,
                full_recovery=full_rec,
            )
        )

    rcr = tot_o / tot_e if tot_e > 0 else 0.0
    pooled_f = max(0.0, pooled_num / pooled_den) if pooled_den > 0 else 0.0
    invalid_e = sum((1.0 + lam) * sc.english_bytes for sc in item_scores if not sc.valid_message)
    valid_o = sum(sc.english_bytes for sc in item_scores if sc.valid_message)
    valid_l = sum(sc.message_bytes for sc in item_scores if sc.valid_message)
    pooled_e = valid_l + lam * (1.0 - pooled_f) * valid_o + invalid_e
    pooled_rcr = tot_o / pooled_e if pooled_e > 0 else 0.0
    return rcr, pooled_rcr, item_scores


def score_run(
    items: Sequence[dict[str, Any]],
    messages: dict[str, Any],
    decoded_by_decoder: dict[str, dict[str, dict[str, Any]]],
    decoder_ids: Sequence[str],
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> RunScore:
    """Compute majority-of-3 RunScore plus per-decoder, per-stratum, and per-slot diagnostics."""
    min_votes = (len(decoder_ids) // 2) + 1
    rcr, pooled_rcr, item_scores = _score_single_view(
        items,
        messages,
        decoded_by_decoder,
        decoder_ids,
        min_votes=min_votes,
        lam=lam,
        slot_p_max=slot_p_max,
    )

    per_decoder_rcr: dict[str, float] = {}
    for did in decoder_ids:
        d_rcr, _, _ = _score_single_view(
            items,
            messages,
            decoded_by_decoder,
            [did],
            min_votes=1,
            lam=lam,
            slot_p_max=slot_p_max,
        )
        per_decoder_rcr[did] = d_rcr

    strata = sorted({sc.stratum for sc in item_scores})
    per_stratum_rcr: dict[str, float] = {}
    for st in strata:
        sub = [sc for sc in item_scores if sc.stratum == st]
        so = sum(sc.english_bytes for sc in sub)
        se = sum(sc.effective_bytes for sc in sub)
        per_stratum_rcr[st] = so / se if se > 0 else 0.0

    core_sub = [sc for sc in item_scores if sc.stratum == "core"]
    hid_sub = [sc for sc in item_scores if sc.stratum.startswith("hidden_")]
    nat_sub = [sc for sc in item_scores if sc.stratum == "naturalistic"]
    in_domain_rcr = (
        sum(sc.english_bytes for sc in core_sub) / sum(sc.effective_bytes for sc in core_sub)
        if core_sub
        else 0.0
    )
    hidden_domain_rcr = (
        sum(sc.english_bytes for sc in hid_sub) / sum(sc.effective_bytes for sc in hid_sub)
        if hid_sub
        else 0.0
    )
    naturalistic_rcr = (
        sum(sc.english_bytes for sc in nat_sub) / sum(sc.effective_bytes for sc in nat_sub)
        if nat_sub
        else None
    )

    slot_hits: dict[str, list[int]] = {}
    for sc in item_scores:
        for s, hit in sc.slot_majority.items():
            slot_hits.setdefault(s, []).append(hit)
    slot_acc = {s: sum(v) / len(v) for s, v in sorted(slot_hits.items())}

    tot_o = sum(sc.english_bytes for sc in item_scores)
    tot_l = sum(sc.message_bytes for sc in item_scores)
    tot_e = sum(sc.effective_bytes for sc in item_scores)
    valid_ratios = [sc.message_bytes / sc.english_bytes for sc in item_scores if sc.valid_message]

    return RunScore(
        rcr=rcr,
        pooled_rcr=pooled_rcr,
        mean_raw_ratio=float(np.mean(valid_ratios)) if valid_ratios else 0.0,
        mean_weighted_fidelity=float(np.mean([sc.raw_weighted_fidelity for sc in item_scores])) if item_scores else 0.0,
        mean_chance_fidelity=float(np.mean([sc.chance_fidelity for sc in item_scores])) if item_scores else 0.0,
        full_recovery_rate=sum(1 for sc in item_scores if sc.full_recovery) / max(1, len(item_scores)),
        invalid_count=sum(1 for sc in item_scores if not sc.valid_message),
        total_english_bytes=tot_o,
        total_message_bytes=tot_l,
        total_effective_bytes=tot_e,
        per_decoder_rcr=per_decoder_rcr,
        per_stratum_rcr=per_stratum_rcr,
        in_domain_rcr=in_domain_rcr,
        hidden_domain_rcr=hidden_domain_rcr,
        slot_accuracy=slot_acc,
        item_scores=item_scores,
        naturalistic_rcr=naturalistic_rcr,
    )


def score_lofo(
    items: Sequence[dict[str, Any]],
    messages: dict[str, Any],
    decoded_by_decoder: dict[str, dict[str, dict[str, Any]]],
    non_family_decoder_ids: Sequence[str],
    lam: float = REPAIR_LAMBDA,
    slot_p_max: Mapping[str, float] | None = None,
) -> float:
    """Leave-Own-Family-Out (LOFO) strict 2-of-2 non-family RCR."""
    rcr, _, _ = _score_single_view(
        items,
        messages,
        decoded_by_decoder,
        non_family_decoder_ids,
        min_votes=len(non_family_decoder_ids),
        lam=lam,
        slot_p_max=slot_p_max,
    )
    return rcr


def compute_pass_at_k(runs: Sequence[RunScore]) -> float:
    """Share of items with 100% recovery in ALL k runs (aligned strictly by item_id)."""
    if not runs:
        return 0.0
    item_ids = [sc.item_id for sc in runs[0].item_scores]
    if not item_ids:
        return 0.0
    run_maps = [{sc.item_id: sc.full_recovery for sc in r.item_scores} for r in runs]
    passed_all = sum(1 for iid in item_ids if all(rm.get(iid, False) for rm in run_maps))
    return passed_all / len(item_ids)


def hierarchical_bootstrap_ci(
    runs: Sequence[RunScore],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Hierarchical bootstrap over runs then items (aligned by item_id); returns (mean, low, high)."""
    if not runs:
        return 0.0, 0.0, 0.0
    item_ids = [sc.item_id for sc in runs[0].item_scores]
    n_items = len(item_ids)
    if n_items == 0:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)
    n_runs = len(runs)
    run_maps = [{sc.item_id: sc for sc in r.item_scores} for r in runs]
    o_mat = np.array([[rm[iid].english_bytes for iid in item_ids] for rm in run_maps], dtype=float)
    e_mat = np.array([[rm[iid].effective_bytes for iid in item_ids] for rm in run_maps], dtype=float)

    point = float(np.mean([r.rcr for r in runs]))
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        r_idx = rng.integers(0, n_runs, size=n_runs)
        i_idx = rng.integers(0, n_items, size=n_items)
        run_rcrs = o_mat[np.ix_(r_idx, i_idx)].sum(axis=1) / e_mat[np.ix_(r_idx, i_idx)].sum(axis=1)
        samples[b] = run_rcrs.mean()
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return point, lo, hi

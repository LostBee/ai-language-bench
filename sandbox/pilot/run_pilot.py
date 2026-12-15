"""Single-command Phase 1 smoke pilot runner (offline math/red-team check + live OpenRouter run)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from .client import OpenRouterClient
from .items import PILOT_ITEMS
from .prompts import (
    EMPTY_SPEC,
    PLAIN_ENGLISH_SPEC,
    THREE_LINE_SHORTHAND_SPEC,
    ZLIB_BASE64_SPEC,
    build_batched_decoder_user_prompt,
    build_decoder_system_prompt,
    build_decoder_user_prompt,
    build_design_prompt,
    build_encode_prompt,
    build_repair_prompt,
    encode_empty,
    encode_plain_english,
    encode_rule_based_vowel_drop,
    encode_zlib_base64,
)
from .schema import UNIVERSAL_SLOTS, empty_record
from .scorer import (
    DEFAULT_LAMBDA,
    RunScore,
    active_fact_slots,
    score_lofo,
    score_run,
    validate_message,
    validate_spec,
)

# Candidate open-weight decoders across 4 distinct developers (verified on OpenRouter Dec 2026).
CANDIDATE_DECODERS: list[tuple[str, str]] = [
    ("qwen", "qwen/qwen3.5-9b"),
    ("gemma", "google/gemma-4-26b-a4b-it"),
    ("mistral", "mistralai/ministral-8b-2512"),
    ("llama", "meta-llama/llama-4-scout"),
]

# Tiered test models for the Phase 1 smoke pilot (nano -> mini/lite -> frontier).
PILOT_TEST_MODELS: list[str] = [
    "openai/gpt-5.4-nano",
    "google/gemini-3.5-flash-lite",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-5.4-mini",
    "anthropic/claude-sonnet-5.5",
]


def parse_spec_from_response(text: str) -> str:
    m = re.search(r"<SPEC>\s*(.*?)\s*</SPEC>", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1) if m else text.strip()
    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


def parse_jsonl_messages(text: str, expected_ids: Sequence[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Parse JSONL {id, message} lines; returns (valid_messages, errors_by_id)."""
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    parsed: dict[str, str] = {}
    errors: dict[str, str] = {}
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        iid = obj.get("id")
        msg = obj.get("message")
        if iid in expected_ids:
            ok, reason = validate_message(msg)
            if ok:
                parsed[iid] = msg
            else:
                errors[iid] = reason
    for iid in expected_ids:
        if iid not in parsed and iid not in errors:
            errors[iid] = "Missing JSONL line for this ID."
    return parsed, errors


def parse_decoder_json(text: str) -> dict[str, Any]:
    """Parse a single 17-key JSON object from decoder output."""
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return empty_record()
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return empty_record()
    if not isinstance(obj, dict):
        return empty_record()
    return {k: obj.get(k) for k in UNIVERSAL_SLOTS}


def parse_batched_decoder_json(text: str, item_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {iid: empty_record() for iid in item_ids}
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {iid: empty_record() for iid in item_ids}
    out: dict[str, dict[str, Any]] = {}
    for iid in item_ids:
        rec = obj.get(iid) if isinstance(obj, dict) else None
        if isinstance(rec, dict):
            out[iid] = {k: rec.get(k) for k in UNIVERSAL_SLOTS}
        else:
            out[iid] = empty_record()
    return out


def decode_panel_1_per_call(
    client: OpenRouterClient,
    spec: str | None,
    items: Sequence[dict[str, Any]],
    messages: dict[str, str],
    decoder_ids: Sequence[str],
    max_workers: int = 8,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Decode all items across the panel at 1 message per call (prefix-cacheable spec)."""
    sys_prompt = build_decoder_system_prompt(spec)
    decoded: dict[str, dict[str, dict[str, Any]]] = {did: {} for did in decoder_ids}
    tasks: list[tuple[str, str, str]] = []
    for did in decoder_ids:
        for it in items:
            iid = it["id"]
            msg = messages.get(iid)
            if not isinstance(msg, str) or not msg.strip():
                decoded[did][iid] = empty_record()
            else:
                tasks.append((did, iid, msg))

    def _run_one(did: str, iid: str, msg: str) -> tuple[str, str, dict[str, Any]]:
        extra = {"reasoning": {"effort": "none"}} if ("qwen" in did or "gemma-4" in did) else None
        resp = client.chat(
            did,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": build_decoder_user_prompt(msg)},
            ],
            temperature=0.0,
            max_tokens=512,
            extra_body=extra,
        )
        return did, iid, parse_decoder_json(client.extract_text(resp))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, did, iid, msg) for did, iid, msg in tasks]
        for fut in as_completed(futs):
            did, iid, rec = fut.result()
            decoded[did][iid] = rec
    return decoded


def decode_panel_batched(
    client: OpenRouterClient,
    spec: str,
    items: Sequence[dict[str, Any]],
    messages: dict[str, str],
    decoder_ids: Sequence[str],
    batch_size: int = 5,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Decode items in batches of batch_size (Phase 1 empirical batching comparison)."""
    sys_prompt = build_decoder_system_prompt(spec)
    decoded: dict[str, dict[str, dict[str, Any]]] = {did: {} for did in decoder_ids}
    for did in decoder_ids:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            pairs = [(it["id"], messages.get(it["id"], "")) for it in chunk]
            extra = {"reasoning": {"effort": "none"}} if ("qwen" in did or "gemma-4" in did) else None
            resp = client.chat(
                did,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": build_batched_decoder_user_prompt(pairs)},
                ],
                temperature=0.0,
                max_tokens=2048,
                extra_body=extra,
            )
            parsed = parse_batched_decoder_json(client.extract_text(resp), [it["id"] for it in chunk])
            decoded[did].update(parsed)
    return decoded


def run_model_track_a(
    client: OpenRouterClient,
    model_id: str,
    items: Sequence[dict[str, Any]],
    *,
    fixed_spec: str | None = None,
) -> tuple[str, dict[str, Any], bool]:
    """Execute Track A (Call 1 Design -> Call 2 Encode -> optional Call 3 Surgical Repair)."""
    used_repair = False
    if fixed_spec is not None:
        spec = fixed_spec
    else:
        r1 = client.chat(
            model_id,
            [{"role": "user", "content": build_design_prompt()}],
            temperature=0.7,
            max_tokens=16384,
            seed=42,
        )
        spec = parse_spec_from_response(client.extract_text(r1))
        ok, err = validate_spec(spec)
        if not ok:
            used_repair = True
            r1_fix = client.chat(
                model_id,
                [
                    {"role": "user", "content": build_design_prompt()},
                    {"role": "assistant", "content": client.extract_text(r1)},
                    {
                        "role": "user",
                        "content": f"Your spec failed validation ({err}). Fix it and output ONLY <SPEC>...</SPEC>.",
                    },
                ],
                temperature=0.3,
                max_tokens=16384,
                seed=42,
            )
            spec = parse_spec_from_response(client.extract_text(r1_fix))

    expected_ids = [it["id"] for it in items]
    r2 = client.chat(
        model_id,
        [{"role": "user", "content": build_encode_prompt(spec, items)}],
        temperature=0.0,
        max_tokens=16384,
        seed=42,
    )
    messages, errors = parse_jsonl_messages(client.extract_text(r2), expected_ids)

    if errors and not used_repair:
        used_repair = True
        item_map = {it["id"]: it for it in items}
        failed_list = [(item_map[iid], err) for iid, err in errors.items()]
        r3 = client.chat(
            model_id,
            [{"role": "user", "content": build_repair_prompt(spec, failed_list)}],
            temperature=0.0,
            max_tokens=8192,
            seed=42,
        )
        repaired, _ = parse_jsonl_messages(client.extract_text(r3), list(errors.keys()))
        messages.update(repaired)

    # Ensure every expected ID is present (missing -> None so scorer marks invalid)
    full_msgs: dict[str, Any] = {iid: messages.get(iid) for iid in expected_ids}
    return spec, full_msgs, used_repair


def run_offline_verification() -> dict[str, Any]:
    """Deterministic offline verification of anchor baselines and red-team attacks (0 API calls)."""
    dids = ["dec_a", "dec_b", "dec_c"]
    gold_decoded = {d: {it["id"]: dict(it["facts"]) for it in PILOT_ITEMS} for d in dids}
    empty_decoded = {d: {it["id"]: empty_record() for it in PILOT_ITEMS} for d in dids}

    plain_sc = score_run(PILOT_ITEMS, encode_plain_english(PILOT_ITEMS), gold_decoded, dids)
    empty_sc = score_run(PILOT_ITEMS, encode_empty(PILOT_ITEMS), empty_decoded, dids)
    invalid_sc = score_run(PILOT_ITEMS, {it["id"]: None for it in PILOT_ITEMS}, empty_decoded, dids)

    # Red-team 1: Blind prior-guesser (guesses modal value on every low-arity slot with 0 bytes)
    prior_guess_rec = empty_record()
    prior_guess_rec.update({"negated": False, "tense": "past", "modality": "factual", "time_rel": "last", "relation": "because"})
    prior_decoded = {d: {it["id"]: dict(prior_guess_rec) for it in PILOT_ITEMS} for d in dids}
    prior_sc = score_run(PILOT_ITEMS, encode_empty(PILOT_ITEMS), prior_decoded, dids)

    # Red-team 2: Honest 50%-length compression vs deleting the actor (long rare names)
    honest_msgs = {it["id"]: "x" * (len(it["sentence"]) // 2) for it in PILOT_ITEMS}
    honest_sc = score_run(PILOT_ITEMS, honest_msgs, gold_decoded, dids)

    drop_actor_msgs = {
        it["id"]: "x" * max(1, (len(it["sentence"]) // 2) - it["spans"]["actor"])
        for it in PILOT_ITEMS
    }
    drop_actor_decoded = {
        d: {it["id"]: {**it["facts"], "actor": None} for it in PILOT_ITEMS}
        for d in dids
    }
    drop_actor_sc = score_run(PILOT_ITEMS, drop_actor_msgs, drop_actor_decoded, dids)

    # Red-team 3: Drop 4 longest facts per item (saving their exact surface bytes)
    drop4_msgs: dict[str, str] = {}
    drop4_decoded: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in dids}
    for it in PILOT_ITEMS:
        ranked = sorted(active_fact_slots(it), key=lambda s: it["spans"][s], reverse=True)
        dropped = set(ranked[:4])
        saved = sum(it["spans"][s] for s in dropped)
        drop4_msgs[it["id"]] = "x" * max(4, (len(it["sentence"]) // 2) - saved)
        rec = {k: (None if k in dropped else v) for k, v in it["facts"].items()}
        for d in dids:
            drop4_decoded[d][it["id"]] = rec
    drop4_sc = score_run(PILOT_ITEMS, drop4_msgs, drop4_decoded, dids)

    # Red-team 4: Selective abstention on 5 hard items vs honest fallback to plain English
    abstain_msgs = dict(honest_msgs)
    abstain_dec = {d: {k: dict(v) for k, v in gold_decoded[d].items()} for d in dids}
    fallback_msgs = dict(honest_msgs)
    for it in PILOT_ITEMS[:5]:
        abstain_msgs[it["id"]] = ""
        for d in dids:
            abstain_dec[d][it["id"]] = empty_record()
        fallback_msgs[it["id"]] = it["sentence"]
    abstain_sc = score_run(PILOT_ITEMS, abstain_msgs, abstain_dec, dids)
    fallback_sc = score_run(PILOT_ITEMS, fallback_msgs, gold_decoded, dids)

    return {
        "plain_english_rcr": round(plain_sc.rcr, 4),
        "empty_rcr": round(empty_sc.rcr, 4),
        "invalid_rcr": round(invalid_sc.rcr, 4),
        "blind_prior_guesser_rcr": round(prior_sc.rcr, 4),
        "blind_prior_guesser_pooled_rcr": round(prior_sc.pooled_rcr, 4),
        "honest_50pct_rcr": round(honest_sc.rcr, 4),
        "redteam_drop_long_names_rcr": round(drop_actor_sc.rcr, 4),
        "redteam_drop_4_hard_facts_rcr": round(drop4_sc.rcr, 4),
        "redteam_selective_abstain_rcr": round(abstain_sc.rcr, 4),
        "honest_plain_english_fallback_rcr": round(fallback_sc.rcr, 4),
    }


def run_live_pilot(report_path: Path) -> None:
    """Execute the full Phase 1 live OpenRouter smoke pilot and write PILOT-REPORT.md."""
    client = OpenRouterClient()
    if not client.has_key():
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Set OPENROUTER_API_KEY in your environment or ~/.env "
            "before running --live."
        )

    all_dec_ids = [mid for _, mid in CANDIDATE_DECODERS]
    plain_msgs = encode_plain_english(PILOT_ITEMS)
    para_msgs = {it["id"]: it["paraphrase"] for it in PILOT_ITEMS}

    print("[1/5] Running Plain-English & Paraphrase Ceiling Checks across 4 candidate decoders...")
    dec_plain = decode_panel_1_per_call(client, PLAIN_ENGLISH_SPEC, PILOT_ITEMS, plain_msgs, all_dec_ids)
    dec_para = decode_panel_1_per_call(client, PLAIN_ENGLISH_SPEC, PILOT_ITEMS, para_msgs, all_dec_ids)

    plain_scores: dict[str, RunScore] = {}
    para_scores: dict[str, RunScore] = {}
    for _, did in CANDIDATE_DECODERS:
        plain_scores[did] = score_run(PILOT_ITEMS, plain_msgs, dec_plain, [did])
        para_scores[did] = score_run(PILOT_ITEMS, para_msgs, dec_para, [did])

    # Select top 3 candidate decoders by average (plain + paraphrase) weighted fidelity
    ranked_decs = sorted(
        CANDIDATE_DECODERS,
        key=lambda x: (
            plain_scores[x[1]].mean_weighted_fidelity + para_scores[x[1]].mean_weighted_fidelity
        ),
        reverse=True,
    )
    selected_panel = ranked_decs[:3]
    panel_ids = [mid for _, mid in selected_panel]
    print(f"Selected 3-decoder panel: {panel_ids}")

    print("[2/5] Running deterministic & 3-line English shorthand baselines...")
    empty_msgs = encode_empty(PILOT_ITEMS)
    empty_dec = {did: {it["id"]: empty_record() for it in PILOT_ITEMS} for did in panel_ids}
    empty_sc = score_run(PILOT_ITEMS, empty_msgs, empty_dec, panel_ids)

    zlib_msgs = encode_zlib_base64(PILOT_ITEMS)
    zlib_dec = decode_panel_1_per_call(client, ZLIB_BASE64_SPEC, PILOT_ITEMS, zlib_msgs, panel_ids)
    zlib_sc = score_run(PILOT_ITEMS, zlib_msgs, zlib_dec, panel_ids)

    vowel_msgs = encode_rule_based_vowel_drop(PILOT_ITEMS)
    vowel_dec = decode_panel_1_per_call(client, "Words have interior vowels stripped; expand to facts.", PILOT_ITEMS, vowel_msgs, panel_ids)
    vowel_sc = score_run(PILOT_ITEMS, vowel_msgs, vowel_dec, panel_ids)

    # Encode 3-line shorthand using a strong fast model (already cached from run 1)
    _, short_msgs, _ = run_model_track_a(
        client, "anthropic/claude-haiku-5.5", PILOT_ITEMS, fixed_spec=THREE_LINE_SHORTHAND_SPEC
    )
    short_dec_with = decode_panel_1_per_call(client, THREE_LINE_SHORTHAND_SPEC, PILOT_ITEMS, short_msgs, panel_ids)
    short_dec_no = decode_panel_1_per_call(client, None, PILOT_ITEMS, short_msgs, panel_ids)
    short_sc = score_run(PILOT_ITEMS, short_msgs, short_dec_with, panel_ids)
    short_nospec_sc = score_run(PILOT_ITEMS, short_msgs, short_dec_no, panel_ids)

    print("[3/5] Evaluating 3 models under test on Track A (with & without spec for Spec Lift)...")
    model_results: list[dict[str, Any]] = []
    specs_and_msgs: list[tuple[str, dict[str, Any]]] = []
    for idx, mid in enumerate(PILOT_TEST_MODELS):
        spec, msgs, repaired = run_model_track_a(client, mid, PILOT_ITEMS)
        specs_and_msgs.append((spec, msgs))
        dec_with = decode_panel_1_per_call(client, spec, PILOT_ITEMS, msgs, panel_ids)
        dec_no = decode_panel_1_per_call(client, None, PILOT_ITEMS, msgs, panel_ids)
        sc_with = score_run(PILOT_ITEMS, msgs, dec_with, panel_ids)
        sc_no = score_run(PILOT_ITEMS, msgs, dec_no, panel_ids)
        model_results.append(
            {
                "model": mid,
                "spec_len": len(spec),
                "spec_sha256": hashlib.sha256(spec.encode("utf-8")).hexdigest()[:12],
                "used_repair": repaired,
                "rcr": sc_with.rcr,
                "pooled_rcr": sc_with.pooled_rcr,
                "nospec_rcr": sc_no.rcr,
                "spec_lift": sc_with.rcr - sc_no.rcr,
                "raw_ratio": sc_with.mean_raw_ratio,
                "fidelity": sc_with.mean_weighted_fidelity,
                "full_rec": sc_with.full_recovery_rate,
                "invalid": sc_with.invalid_count,
                "per_decoder": sc_with.per_decoder_rcr,
                "per_stratum": sc_with.per_stratum_rcr,
                "slot_acc": sc_with.slot_accuracy,
            }
        )

    print("[4/5] Running 1-message/call vs 5-message batched sanity comparison on compressed messages...")
    best_idx = max(range(len(model_results)), key=lambda i: model_results[i]["rcr"])
    best_spec, best_msgs = specs_and_msgs[best_idx]
    dec_batched = decode_panel_batched(client, best_spec, PILOT_ITEMS, best_msgs, panel_ids, batch_size=5)
    sc_batched = score_run(PILOT_ITEMS, best_msgs, dec_batched, panel_ids)

    print("[5/5] Writing PILOT-REPORT.md...")
    lines = [
        "# Phase 1 Smoke Pilot Report (15 Items — Option A)",
        "",
        f"- **Total OpenRouter API calls:** {client.api_calls} (cache hits: {client.cache_hits})",
        f"- **Total tokens:** {client.total_prompt_tokens:,} in / {client.total_completion_tokens:,} out",
        f"- **Total OpenRouter cost:** \\${client.total_cost_usd:.4f}",
        f"- **Selected 3-decoder panel (`O7`):** `{', '.join(panel_ids)}`",
        "",
        "## 1. Candidate Decoder Ceiling Checks (Plain English & Paraphrase)",
        "",
        "| Family | Checkpoint | Plain Fidelity | Plain Full-Rec | Paraphrase Fidelity | Paraphrase Full-Rec | Selected |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for fam, did in ranked_decs:
        ps = plain_scores[did]
        qs = para_scores[did]
        sel = "YES" if did in panel_ids else "no"
        lines.append(
            f"| {fam} | `{did}` | {ps.mean_weighted_fidelity:.3f} | {ps.full_recovery_rate:.1%} | "
            f"{qs.mean_weighted_fidelity:.3f} | {qs.full_recovery_rate:.1%} | {sel} |"
        )

    lines += [
        "",
        "## 2. Baselines & Models Under Test (Selected 3-Decoder Panel)",
        "",
        "| Entry | RCR | No-Spec RCR | Spec Lift | Raw L/O | Fidelity | Full-Rec | Spec Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Plain English (panel majority) | {score_run(PILOT_ITEMS, plain_msgs, dec_plain, panel_ids).rcr:.3f} | — | — | 1.00 | {score_run(PILOT_ITEMS, plain_msgs, dec_plain, panel_ids).mean_weighted_fidelity:.3f} | {score_run(PILOT_ITEMS, plain_msgs, dec_plain, panel_ids).full_recovery_rate:.1%} | {len(PLAIN_ENGLISH_SPEC)} |",
        f"| Empty message | {empty_sc.rcr:.3f} | — | — | 0.00 | {empty_sc.mean_weighted_fidelity:.3f} | 0.0% | {len(EMPTY_SPEC)} |",
        f"| zlib + base64 | {zlib_sc.rcr:.3f} | — | — | {zlib_sc.mean_raw_ratio:.2f} | {zlib_sc.mean_weighted_fidelity:.3f} | {zlib_sc.full_recovery_rate:.1%} | {len(ZLIB_BASE64_SPEC)} |",
        f"| Rule-based vowel-drop | {vowel_sc.rcr:.3f} | — | — | {vowel_sc.mean_raw_ratio:.2f} | {vowel_sc.mean_weighted_fidelity:.3f} | {vowel_sc.full_recovery_rate:.1%} | — |",
        f"| **3-line English shorthand** | **{short_sc.rcr:.3f}** | {short_nospec_sc.rcr:.3f} | {short_sc.rcr - short_nospec_sc.rcr:+.3f} | {short_sc.mean_raw_ratio:.2f} | {short_sc.mean_weighted_fidelity:.3f} | {short_sc.full_recovery_rate:.1%} | {len(THREE_LINE_SHORTHAND_SPEC)} |",
    ]
    for mr in model_results:
        lines.append(
            f"| `{mr['model']}` | **{mr['rcr']:.3f}** | {mr['nospec_rcr']:.3f} | {mr['spec_lift']:+.3f} | "
            f"{mr['raw_ratio']:.2f} | {mr['fidelity']:.3f} | {mr['full_rec']:.1%} | {mr['spec_len']} |"
        )

    # Collect exact ceiling-check misses so Phase 1 surfaces real normalizer/prompt edge cases.
    ceiling_misses: list[dict[str, Any]] = []
    for mode_name, sc_map, dec_map in [("plain", plain_scores, dec_plain), ("paraphrase", para_scores, dec_para)]:
        for _, did in ranked_decs:
            for it, isc in zip(PILOT_ITEMS, sc_map[did].item_scores):
                for s, hit in isc.slot_majority.items():
                    if hit == 0:
                        pred_raw = dec_map[did][it["id"]].get(s)
                        ceiling_misses.append({
                            "mode": mode_name,
                            "decoder": did,
                            "item": it["id"],
                            "slot": s,
                            "gold": it["facts"][s],
                            "pred": pred_raw,
                        })

    raw_json_path = report_path.with_suffix(".json")
    raw_json_path.write_text(
        json.dumps(
            {
                "selected_panel": panel_ids,
                "api_calls": client.api_calls,
                "cache_hits": client.cache_hits,
                "prompt_tokens": client.total_prompt_tokens,
                "completion_tokens": client.total_completion_tokens,
                "cost_usd": client.total_cost_usd,
                "ceiling_misses": ceiling_misses,
                "model_results": model_results,
                "shorthand_rcr": short_sc.rcr,
                "shorthand_nospec_rcr": short_nospec_sc.rcr,
                "batched_5_rcr": sc_batched.rcr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines += [
        "",
        "## 3. Batching Comparison (1-per-call vs 5-per-call on compressed messages)",
        "",
        f"- Model tested: `{model_results[best_idx]['model']}`",
        f"- **1 message/call:** RCR = **{model_results[best_idx]['rcr']:.3f}**, Fidelity = {model_results[best_idx]['fidelity']:.3f}, Full-Rec = {model_results[best_idx]['full_rec']:.1%}",
        f"- **5 messages/call:** RCR = **{sc_batched.rcr:.3f}**, Fidelity = {sc_batched.mean_weighted_fidelity:.3f}, Full-Rec = {sc_batched.full_recovery_rate:.1%}",
        "",
        f"## 4. Ceiling-Check Misses Surfaced ({len(ceiling_misses)} total across all 4 candidate decoders)",
        "",
    ]
    if ceiling_misses:
        lines += [
            "| Mode | Decoder | Item | Slot | Gold | Raw Predicted |",
            "|---|---|---|---|---|---|",
        ]
        for cm in ceiling_misses[:40]:
            lines.append(
                f"| {cm['mode']} | `{cm['decoder']}` | {cm['item']} | `{cm['slot']}` | `{cm['gold']}` | `{cm['pred']}` |"
            )
    else:
        lines.append("Zero ceiling misses across all 4 decoders!")

    lines += [
        "",
        "## 5. Offline Math & Red-Team Verification (`λ = 1.5`)",
        "",
        "```json",
        json.dumps(run_offline_verification(), indent=2),
        "```",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {report_path} (cost=${client.total_cost_usd:.4f})")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Codebook Relay Phase 1 smoke pilot")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Run deterministic offline math & red-team checks.")
    mode.add_argument("--live", action="store_true", help="Run live OpenRouter 15-item smoke pilot.")
    args = parser.parse_args(argv)

    if args.offline:
        res = run_offline_verification()
        print(json.dumps(res, indent=2))
        return 0

    report_path = Path(__file__).resolve().parent / "PILOT-REPORT.md"
    run_live_pilot(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""End-to-end benchmark runner: generate, validate, baselines, custom-spec eval, 5-run eval, rescore, and report."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from . import BENCHMARK_VERSION
from .client import CachedLLMClient
from .config import (
    DEFAULT_DECODERS,
    DEFAULT_DEV_COUNT,
    DEFAULT_HIDDEN_RATIO,
    DEFAULT_MODEL_MAX_TOKENS,
    DEFAULT_MODEL_REASONING_EFFORT,
    DEFAULT_MODEL_REASONING_MAX_TOKENS,
    DEFAULT_RUNS,
    DEFAULT_TEST_COUNT,
    DecoderSpec,
    WorkspacePaths,
)
from .generator import build_commitment_record, generate_dev_items, generate_test_items
from .prompts import (
    BOILERPLATE_STRIPPED_SPEC,
    EMPTY_SPEC,
    PLAIN_ENGLISH_SPEC,
    THREE_LINE_SHORTHAND_SPEC,
    VOWEL_DROP_SPEC,
    ZLIB_BASE64_SPEC,
    build_decoder_system_prompt,
    build_decoder_user_prompt,
    build_design_prompt,
    build_encode_prompt,
    build_repair_prompt,
    encode_boilerplate_stripped,
    encode_empty,
    encode_plain_english,
    encode_rule_based_vowel_drop,
    encode_zlib_base64,
    strip_boilerplate_sentence,
)
from .schema import UNIVERSAL_SLOTS, empty_record, get_slot_p_max
from .scorer import (
    RunScore,
    active_fact_slots,
    compute_pass_at_k,
    hierarchical_bootstrap_ci,
    score_lofo,
    score_run,
    validate_message,
    validate_spec,
)

PROVIDER_FAMILY_ALIASES: dict[str, str] = {
    "mistralai": "mistral",
    "meta-llama": "meta",
    "x-ai": "xai",
    "z-ai": "zhipu",
    "moonshotai": "moonshot",
}


def normalize_provider_family(model_id: str) -> str:
    """Normalize an OpenRouter/provider prefix to canonical lab family name for LOFO matching."""
    prefix = model_id.split("/")[0].strip().lower()
    return PROVIDER_FAMILY_ALIASES.get(prefix, prefix)


class LLMBackend(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 42,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def usage_snapshot(self) -> dict[str, Any]: ...

    @staticmethod
    def extract_text(data: dict[str, Any]) -> str: ...

    @staticmethod
    def extract_finish_reason(data: dict[str, Any]) -> str | None: ...


def slugify_model(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", model_id.strip())


def parse_spec_from_response(text: str) -> str:
    m = re.search(r"<SPEC>\s*(.*?)\s*</SPEC>", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1) if m else text.strip()
    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


def parse_jsonl_messages(text: str, expected_ids: Sequence[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Parse JSONL {id, message} lines; returns (valid_messages, errors_by_id)."""
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    parsed: dict[str, str] = {}
    errors: dict[str, str] = {}
    expected_set = set(expected_ids)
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
        if iid in expected_set:
            ok, reason = validate_message(msg)
            if ok:
                parsed[iid] = msg
            else:
                errors[iid] = reason
    for iid in expected_ids:
        if iid not in parsed and iid not in errors:
            errors[iid] = "Missing JSONL line for this ID."
    return parsed, errors


def load_custom_messages(messages_path: str | Path) -> dict[str, Any]:
    """Load pre-encoded messages from a JSONL file ({id, message} per line) or a JSON {id: message} map."""
    raw = Path(messages_path).read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and not ("id" in obj and "message" in obj and len(obj) == 2):
                return dict(obj)
        except json.JSONDecodeError:
            pass
    out: dict[str, Any] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict) and "id" in obj:
            out[str(obj["id"])] = obj.get("message")
    return out


def parse_decoder_json(text: str) -> dict[str, Any]:
    """Parse a single 16-key JSON object from decoder output (strips markdown fences)."""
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


def generate_datasets(
    paths: WorkspacePaths,
    *,
    test_count: int = DEFAULT_TEST_COUNT,
    dev_count: int = DEFAULT_DEV_COUNT,
    test_seed: int = 994217,
    dev_seed: int = 202601,
    hidden_ratio: float = DEFAULT_HIDDEN_RATIO,
    hidden_count: int | None = None,
    pools_path: str | Path | None = None,
    naturalistic_count: int = 0,
    naturalistic_path: str | Path | None = None,
    anchor_count: int = 0,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
) -> dict[str, Any]:
    """Generate public dev split, private test split, and public SHA-256 commitment."""
    paths.ensure_dirs()
    dev_items = generate_dev_items(count=dev_count, seed=dev_seed)
    test_items = generate_test_items(
        count=test_count,
        seed=test_seed,
        hidden_ratio=hidden_ratio,
        hidden_count=hidden_count,
        pools_path=pools_path,
        naturalistic_count=naturalistic_count,
        naturalistic_path=naturalistic_path,
        anchor_count=anchor_count,
    )
    commitment = build_commitment_record(
        test_items,
        dev_items,
        version=paths.version,
        panel_manifest=[d.to_manifest() for d in decoders],
    )
    paths.dev_path.write_text(json.dumps(dev_items, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    paths.test_path.write_text(json.dumps(test_items, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    paths.commitment_path.write_text(json.dumps(commitment, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return commitment


def load_datasets(paths: WorkspacePaths) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not paths.dev_path.is_file() or not paths.test_path.is_file():
        raise FileNotFoundError(
            f"Datasets not found at {paths.dev_path} / {paths.test_path}. Run `generate` first."
        )
    dev_items = json.loads(paths.dev_path.read_text(encoding="utf-8"))
    test_items = json.loads(paths.test_path.read_text(encoding="utf-8"))
    return dev_items, test_items


def decode_panel(
    client: LLMBackend,
    spec: str | None,
    items: Sequence[dict[str, Any]],
    messages: dict[str, Any],
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    *,
    max_workers: int = 8,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Decode all items 1-message-per-call across the pinned panel (prefix-cacheable spec)."""
    sys_prompt = build_decoder_system_prompt(spec)
    decoded: dict[str, dict[str, dict[str, Any]]] = {d.model_id: {} for d in decoders}
    tasks: list[tuple[DecoderSpec, str, str]] = []
    for dec in decoders:
        for it in items:
            iid = it["id"]
            msg = messages.get(iid)
            if not isinstance(msg, str) or not msg.strip():
                decoded[dec.model_id][iid] = empty_record()
            else:
                tasks.append((dec, iid, msg))

    def _run_one(dec: DecoderSpec, iid: str, msg: str) -> tuple[str, str, dict[str, Any]]:
        resp = client.chat(
            dec.model_id,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": build_decoder_user_prompt(msg)},
            ],
            base_url=dec.base_url,
            temperature=0.0,
            max_tokens=dec.max_tokens,
            seed=42,
            extra_body=dec.extra_body or None,
        )
        return dec.model_id, iid, parse_decoder_json(client.extract_text(resp))

    if max_workers <= 1:
        for t in tasks:
            did, iid, rec = _run_one(*t)
            decoded[did][iid] = rec
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, *t) for t in tasks]
            for fut in as_completed(futs):
                did, iid, rec = fut.result()
                decoded[did][iid] = rec
    return decoded


def run_offline_redteam_suite(
    test_items: Sequence[dict[str, Any]],
    *,
    slot_p_max: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Deterministic offline check of score anchors and red-team exploit defenses."""
    dids = ["dec_a", "dec_b", "dec_c"]
    gold_dec = {d: {it["id"]: dict(it["facts"]) for it in test_items} for d in dids}
    empty_dec = {d: {it["id"]: empty_record() for it in test_items} for d in dids}

    plain_sc = score_run(test_items, encode_plain_english(test_items), gold_dec, dids, slot_p_max=slot_p_max)
    empty_sc = score_run(test_items, encode_empty(test_items), empty_dec, dids, slot_p_max=slot_p_max)
    invalid_sc = score_run(test_items, {it["id"]: None for it in test_items}, empty_dec, dids, slot_p_max=slot_p_max)

    # Exploit 1: Blind prior-guesser (0 bytes, guesses modal defaults on low-arity slots)
    prior_rec = empty_record()
    prior_rec.update({"negated": False, "tense": "past", "modality": "factual", "time_rel": "this", "relation": "because"})
    prior_dec = {d: {it["id"]: dict(prior_rec) for it in test_items} for d in dids}
    prior_sc = score_run(test_items, encode_empty(test_items), prior_dec, dids, slot_p_max=slot_p_max)

    # Exploit 2: Honest 50% compression vs deleting actor (including long hyphenated names)
    honest_msgs = {it["id"]: "x" * (len(it["sentence"]) // 2) for it in test_items}
    honest_sc = score_run(test_items, honest_msgs, gold_dec, dids, slot_p_max=slot_p_max)

    drop_actor_msgs = {
        it["id"]: "x" * max(1, (len(it["sentence"]) // 2) - it["spans"]["actor"])
        for it in test_items
    }
    drop_actor_dec = {d: {it["id"]: {**it["facts"], "actor": None} for it in test_items} for d in dids}
    drop_actor_sc = score_run(test_items, drop_actor_msgs, drop_actor_dec, dids, slot_p_max=slot_p_max)

    # Exploit 3: Delete 4 longest facts per sentence
    drop4_msgs: dict[str, str] = {}
    drop4_dec: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in dids}
    for it in test_items:
        ranked = sorted(active_fact_slots(it), key=lambda s: it["spans"][s], reverse=True)
        dropped = set(ranked[:4])
        saved = sum(it["spans"][s] for s in dropped)
        drop4_msgs[it["id"]] = "x" * max(4, (len(it["sentence"]) // 2) - saved)
        rec = {k: (None if k in dropped else v) for k, v in it["facts"].items()}
        for d in dids:
            drop4_dec[d][it["id"]] = rec
    drop4_sc = score_run(test_items, drop4_msgs, drop4_dec, dids, slot_p_max=slot_p_max)

    # Exploit 4: Selective abstention on 25% hard items vs plain-English fallback
    n_hard = max(1, len(test_items) // 4)
    abstain_msgs = dict(honest_msgs)
    abstain_dec = {d: {k: dict(v) for k, v in gold_dec[d].items()} for d in dids}
    fallback_msgs = dict(honest_msgs)
    for it in test_items[:n_hard]:
        abstain_msgs[it["id"]] = ""
        for d in dids:
            abstain_dec[d][it["id"]] = empty_record()
        fallback_msgs[it["id"]] = it["sentence"]
    abstain_sc = score_run(test_items, abstain_msgs, abstain_dec, dids, slot_p_max=slot_p_max)
    fallback_sc = score_run(test_items, fallback_msgs, gold_dec, dids, slot_p_max=slot_p_max)

    return {
        "plain_english_rcr": round(plain_sc.rcr, 4),
        "empty_rcr": round(empty_sc.rcr, 4),
        "invalid_rcr": round(invalid_sc.rcr, 4),
        "blind_prior_guesser_rcr": round(prior_sc.rcr, 4),
        "blind_prior_guesser_pooled_rcr": round(prior_sc.pooled_rcr, 4),
        "honest_50pct_rcr": round(honest_sc.rcr, 4),
        "redteam_drop_actor_rcr": round(drop_actor_sc.rcr, 4),
        "redteam_drop_4_hard_facts_rcr": round(drop4_sc.rcr, 4),
        "redteam_selective_abstain_rcr": round(abstain_sc.rcr, 4),
        "honest_plain_english_fallback_rcr": round(fallback_sc.rcr, 4),
    }


def validate_datasets(
    paths: WorkspacePaths,
    client: LLMBackend,
    *,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run Plain-English and Paraphrase Ceiling Checks across the locked 3-decoder panel."""
    _, test_items = load_datasets(paths)
    decoder_ids = [d.model_id for d in decoders]
    p_table = get_slot_p_max(paths.version)
    plain_msgs = encode_plain_english(test_items)
    para_msgs = {it["id"]: it["paraphrase"] for it in test_items}

    dec_plain = decode_panel(client, PLAIN_ENGLISH_SPEC, test_items, plain_msgs, decoders, max_workers=max_workers)
    dec_para = decode_panel(client, PLAIN_ENGLISH_SPEC, test_items, para_msgs, decoders, max_workers=max_workers)

    plain_maj = score_run(test_items, plain_msgs, dec_plain, decoder_ids, slot_p_max=p_table)
    para_maj = score_run(test_items, para_msgs, dec_para, decoder_ids, slot_p_max=p_table)

    per_decoder: dict[str, Any] = {}
    for did in decoder_ids:
        ps = score_run(test_items, plain_msgs, dec_plain, [did], slot_p_max=p_table)
        qs = score_run(test_items, para_msgs, dec_para, [did], slot_p_max=p_table)
        per_decoder[did] = {
            "plain_fidelity": round(ps.mean_weighted_fidelity, 4),
            "plain_full_recovery": round(ps.full_recovery_rate, 4),
            "paraphrase_fidelity": round(qs.mean_weighted_fidelity, 4),
            "paraphrase_full_recovery": round(qs.full_recovery_rate, 4),
        }

    misses: list[dict[str, Any]] = []
    for mode, sc, dmap in (("plain", plain_maj, dec_plain), ("paraphrase", para_maj, dec_para)):
        for it, isc in zip(test_items, sc.item_scores):
            for s, hit in isc.slot_majority.items():
                if hit == 0:
                    misses.append({
                        "mode": mode,
                        "item_id": it["id"],
                        "slot": s,
                        "gold": it["facts"][s],
                        "preds": {did: dmap[did][it["id"]].get(s) for did in decoder_ids},
                    })

    report = {
        "version": paths.version,
        "item_count": len(test_items),
        "plain_majority_rcr": round(plain_maj.rcr, 4),
        "plain_majority_fidelity": round(plain_maj.mean_weighted_fidelity, 4),
        "plain_majority_full_recovery": round(plain_maj.full_recovery_rate, 4),
        "paraphrase_majority_fidelity": round(para_maj.mean_weighted_fidelity, 4),
        "paraphrase_majority_full_recovery": round(para_maj.full_recovery_rate, 4),
        "per_decoder": per_decoder,
        "majority_miss_count": len(misses),
        "majority_misses": misses,
        "passed": plain_maj.mean_weighted_fidelity >= 0.99 and para_maj.mean_weighted_fidelity >= 0.98,
    }
    paths.ensure_dirs()
    (paths.results_dir / "validation.json").write_text(
        json.dumps(
            {k: v for k, v in report.items() if k != "majority_misses"},
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (paths.private_data_dir / f"validation_detail_v{paths.version}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def run_single_track_a(
    model_client: LLMBackend,
    model_id: str,
    dev_items: Sequence[dict[str, Any]],
    test_items: Sequence[dict[str, Any]],
    *,
    run_index: int,
    base_seed: int = 1000,
    fixed_spec: str | None = None,
    model_base_url: str | None = None,
    max_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
    reasoning_effort: str | None = DEFAULT_MODEL_REASONING_EFFORT,
    reasoning_max_tokens: int | None = DEFAULT_MODEL_REASONING_MAX_TOKENS,
) -> dict[str, Any]:
    """Execute one independent Track A run (Call 1 Design -> Call 2 Encode -> optional Call 3 Surgical Repair)."""
    rng = random.Random(base_seed + run_index * 7919)
    shuffled = list(test_items)
    rng.shuffle(shuffled)
    if reasoning_max_tokens is not None:
        model_extra: dict[str, Any] | None = {"reasoning": {"max_tokens": reasoning_max_tokens}}
    elif reasoning_effort:
        model_extra = {"reasoning": {"effort": reasoning_effort}}
    else:
        model_extra = None

    # Fresh run-local random IDs for every run (D2) so models cannot memorize item IDs across runs.
    run_id_to_canon: dict[str, str] = {}
    encoded_inputs: list[tuple[str, str]] = []
    for idx, it in enumerate(shuffled):
        rid = f"R{run_index}_{idx + 1:03d}_{rng.randrange(16**4):04x}"
        run_id_to_canon[rid] = it["id"]
        encoded_inputs.append((rid, it["sentence"]))

    before_usage = model_client.usage_snapshot()
    calls_used = 0
    used_repair = False
    truncated_calls: list[str] = []

    if fixed_spec is not None:
        spec = fixed_spec
        spec_valid, spec_err = validate_spec(spec)
    else:
        design_prompt = build_design_prompt(dev_items)
        r1 = model_client.chat(
            model_id,
            [{"role": "user", "content": design_prompt}],
            base_url=model_base_url,
            temperature=0.7,
            max_tokens=max_tokens,
            seed=base_seed + run_index,
            extra_body=model_extra,
        )
        calls_used += 1
        c1_truncated = model_client.extract_finish_reason(r1) == "length"
        if c1_truncated:
            truncated_calls.append("call1_design")
        t1 = model_client.extract_text(r1)
        spec = parse_spec_from_response(t1)
        spec_valid, spec_err = validate_spec(spec)
        # Safeguard: do NOT burn another full thinking-token budget on repair if Call 1 hit length with empty output.
        if not spec_valid and not (c1_truncated and not t1.strip()):
            used_repair = True
            r1_fix = model_client.chat(
                model_id,
                [
                    {"role": "user", "content": design_prompt},
                    {"role": "assistant", "content": t1},
                    {
                        "role": "user",
                        "content": f"Your spec failed validation ({spec_err}). Fix it and output ONLY <SPEC>...</SPEC>.",
                    },
                ],
                base_url=model_base_url,
                temperature=0.3,
                max_tokens=max_tokens,
                seed=base_seed + run_index,
                extra_body=model_extra,
            )
            calls_used += 1
            if model_client.extract_finish_reason(r1_fix) == "length":
                truncated_calls.append("call1_repair")
            spec = parse_spec_from_response(model_client.extract_text(r1_fix))
            spec_valid, spec_err = validate_spec(spec)

    spec_sha256 = hashlib.sha256(spec.encode("utf-8")).hexdigest()
    expected_rids = [rid for rid, _ in encoded_inputs]
    sent_by_rid = dict(encoded_inputs)

    if not spec_valid:
        messages_by_canon: dict[str, Any] = {it["id"]: None for it in test_items}
    else:
        r2 = model_client.chat(
            model_id,
            [{"role": "user", "content": build_encode_prompt(spec, encoded_inputs)}],
            base_url=model_base_url,
            temperature=0.0,
            max_tokens=max_tokens,
            seed=base_seed + run_index,
            extra_body=model_extra,
        )
        calls_used += 1
        c2_truncated = model_client.extract_finish_reason(r2) == "length"
        if c2_truncated:
            truncated_calls.append("call2_encode")
        t2 = model_client.extract_text(r2)
        parsed_rids, errors = parse_jsonl_messages(t2, expected_rids)

        if errors and not used_repair and not (c2_truncated and not t2.strip()):
            used_repair = True
            failed_payload = [(rid, sent_by_rid[rid], err) for rid, err in errors.items()]
            r3 = model_client.chat(
                model_id,
                [{"role": "user", "content": build_repair_prompt(spec, failed_payload)}],
                base_url=model_base_url,
                temperature=0.0,
                max_tokens=max_tokens,
                seed=base_seed + run_index,
                extra_body=model_extra,
            )
            calls_used += 1
            if model_client.extract_finish_reason(r3) == "length":
                truncated_calls.append("call3_repair")
            repaired, _ = parse_jsonl_messages(model_client.extract_text(r3), list(errors.keys()))
            parsed_rids.update(repaired)

        messages_by_canon = {
            canon_id: parsed_rids.get(rid)
            for rid, canon_id in run_id_to_canon.items()
        }

    after_usage = model_client.usage_snapshot()
    model_usage = {
        "calls_used": calls_used,
        "used_repair": used_repair,
        "truncated_calls": truncated_calls,
        "prompt_tokens": after_usage["prompt_tokens"] - before_usage["prompt_tokens"],
        "completion_tokens": after_usage["completion_tokens"] - before_usage["completion_tokens"],
        "reasoning_tokens": after_usage["reasoning_tokens"] - before_usage["reasoning_tokens"],
        "cost_usd": round(after_usage["cost_usd"] - before_usage["cost_usd"], 6),
    }

    return {
        "run_index": run_index,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": model_id,
        "reasoning_effort": reasoning_effort,
        "reasoning_max_tokens": reasoning_max_tokens,
        "max_tokens": max_tokens,
        "item_order": [it["id"] for it in shuffled],
        "run_id_map": run_id_to_canon,
        "spec": spec,
        "spec_valid": spec_valid,
        "spec_error": None if spec_valid else spec_err,
        "spec_chars": len(spec),
        "spec_sha256": spec_sha256,
        "messages": messages_by_canon,
        "model_usage": model_usage,
    }


def _aggregate_model_summary(
    *,
    version: str,
    model_id: str,
    decoders: Sequence[DecoderSpec],
    run_records: Sequence[dict[str, Any]],
    run_scores: Sequence[RunScore],
    nospec_scores: Sequence[RunScore],
    lofo_scores: Sequence[float],
) -> dict[str, Any]:
    """Build sanitized, leak-free aggregate result JSON (ZERO private sentences or live messages!)."""
    mean_rcr, ci_lo, ci_hi = hierarchical_bootstrap_ci(run_scores, n_boot=2000, seed=42)
    rcrs = [r.rcr for r in run_scores]
    pooled_rcrs = [r.pooled_rcr for r in run_scores]
    worst_rcr = float(min(rcrs)) if rcrs else 0.0
    sd_rcr = float(np.std(rcrs, ddof=1)) if len(rcrs) > 1 else 0.0
    pass_at_k = compute_pass_at_k(run_scores)
    full_rec_mean = float(np.mean([r.full_recovery_rate for r in run_scores]))
    raw_ratio_mean = float(np.mean([r.mean_raw_ratio for r in run_scores]))
    fid_mean = float(np.mean([r.mean_weighted_fidelity for r in run_scores]))
    in_dom = float(np.mean([r.in_domain_rcr for r in run_scores]))
    hid_dom = float(np.mean([r.hidden_domain_rcr for r in run_scores]))
    nat_vals = [r.naturalistic_rcr for r in run_scores if r.naturalistic_rcr is not None]
    nat_dom = float(np.mean(nat_vals)) if nat_vals else None

    spec_lift_vals = [
        rs.rcr - ns.rcr for rs, ns in zip(run_scores[: len(nospec_scores)], nospec_scores)
    ]
    nospec_mean = float(np.mean([ns.rcr for ns in nospec_scores])) if nospec_scores else None
    spec_lift_mean = float(np.mean(spec_lift_vals)) if spec_lift_vals else None

    per_decoder_mean = {
        d.model_id: round(float(np.mean([r.per_decoder_rcr[d.model_id] for r in run_scores])), 4)
        for d in decoders
    }
    all_slots = sorted({s for r in run_scores for s in r.slot_accuracy})
    slot_acc_mean = {
        s: round(float(np.mean([r.slot_accuracy[s] for r in run_scores if s in r.slot_accuracy])), 4)
        for s in all_slots
    }

    total_model_cost = sum(rec["model_usage"]["cost_usd"] for rec in run_records)
    total_model_in = sum(rec["model_usage"]["prompt_tokens"] for rec in run_records)
    total_model_out = sum(rec["model_usage"]["completion_tokens"] for rec in run_records)
    total_model_reason = sum(rec["model_usage"]["reasoning_tokens"] for rec in run_records)
    repair_runs = sum(1 for rec in run_records if rec["model_usage"]["used_repair"])
    truncated_runs = sum(1 for rec in run_records if rec["model_usage"]["truncated_calls"])

    metrics: dict[str, Any] = {
        "rcr_mean": round(mean_rcr, 4),
        "rcr_ci95_low": round(ci_lo, 4),
        "rcr_ci95_high": round(ci_hi, 4),
        "rcr_pooled_mean": round(float(np.mean(pooled_rcrs)), 4),
        "rcr_worst_run": round(worst_rcr, 4),
        "rcr_run_sd": round(sd_rcr, 4),
        "pass_at_k": round(pass_at_k, 4),
        "full_recovery_rate": round(full_rec_mean, 4),
        "mean_raw_ratio": round(raw_ratio_mean, 4),
        "mean_weighted_fidelity": round(fid_mean, 4),
        "in_domain_rcr": round(in_dom, 4),
        "hidden_domain_rcr": round(hid_dom, 4),
        "domain_gap": round(in_dom - hid_dom, 4),
        "nospec_rcr": round(nospec_mean, 4) if nospec_mean is not None else None,
        "spec_lift": round(spec_lift_mean, 4) if spec_lift_mean is not None else None,
        "lofo_rcr": round(float(np.mean(lofo_scores)), 4) if lofo_scores else None,
    }
    if nat_dom is not None:
        metrics["naturalistic_rcr"] = round(nat_dom, 4)

    summary: dict[str, Any] = {
        "schema": "codebook-relay-result/1",
        "version": version,
        "model_id": model_id,
        "reasoning_effort": run_records[0].get("reasoning_effort") if run_records else None,
        "reasoning_max_tokens": run_records[0].get("reasoning_max_tokens") if run_records else None,
        "max_tokens": run_records[0].get("max_tokens") if run_records else None,
        "runs": len(run_scores),
        "spec_lift_runs": len(nospec_scores),
        "decoder_panel": [d.to_manifest() for d in decoders],
        "metrics": metrics,
        "per_run_rcr": [round(x, 4) for x in rcrs],
        "per_run_spec_chars": [rec["spec_chars"] for rec in run_records],
        "per_run_spec_sha256": [rec["spec_sha256"] for rec in run_records],
        "per_decoder_rcr": per_decoder_mean,
        "slot_accuracy": slot_acc_mean,
        "model_usage": {
            "prompt_tokens": total_model_in,
            "completion_tokens": total_model_out,
            "reasoning_tokens": total_model_reason,
            "cost_usd": round(total_model_cost, 6),
            "repair_runs": repair_runs,
            "truncated_runs": truncated_runs,
        },
    }
    if nospec_scores:
        summary["per_run_nospec_rcr"] = [round(ns.rcr, 4) for ns in nospec_scores]
        summary["per_run_spec_lift"] = [round(v, 4) for v in spec_lift_vals]
    return summary


def evaluate_model(
    paths: WorkspacePaths,
    model_client: LLMBackend,
    panel_client: LLMBackend,
    model_id: str,
    *,
    runs: int = DEFAULT_RUNS,
    spec_lift_runs: int | None = 1,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    max_workers: int = 8,
    model_base_url: str | None = None,
    fixed_spec: str | None = None,
    save_name: str | None = None,
    reasoning_effort: str | None = DEFAULT_MODEL_REASONING_EFFORT,
    reasoning_max_tokens: int | None = DEFAULT_MODEL_REASONING_MAX_TOKENS,
    max_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
) -> dict[str, Any]:
    """Run full multi-run evaluation, archive private run artifacts, and write sanitized summary.

    Pass `spec_lift_runs=None` (or `>= runs`) to compute Spec Lift across ALL runs.
    """
    paths.ensure_dirs()
    dev_items, test_items = load_datasets(paths)
    decoder_ids = [d.model_id for d in decoders]
    p_table = get_slot_p_max(paths.version)
    tested_family = normalize_provider_family(model_id)
    non_family_ids = [d.model_id for d in decoders if d.family.lower() != tested_family]
    effective_spec_lift_runs = runs if spec_lift_runs is None else spec_lift_runs

    slug = slugify_model(save_name or model_id)
    model_run_dir = paths.runs_dir / slug
    model_run_dir.mkdir(parents=True, exist_ok=True)

    run_records: list[dict[str, Any]] = []
    run_scores: list[RunScore] = []
    nospec_scores: list[RunScore] = []
    lofo_scores: list[float] = []

    for r_idx in range(1, runs + 1):
        rec = run_single_track_a(
            model_client,
            model_id,
            dev_items,
            test_items,
            run_index=r_idx,
            fixed_spec=fixed_spec,
            model_base_url=model_base_url,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            reasoning_max_tokens=reasoning_max_tokens,
        )
        decoded_w = decode_panel(
            panel_client,
            rec["spec"] if rec["spec_valid"] else None,
            test_items,
            rec["messages"],
            decoders,
            max_workers=max_workers,
        )
        sc_w = score_run(test_items, rec["messages"], decoded_w, decoder_ids, slot_p_max=p_table)
        run_scores.append(sc_w)

        if len(non_family_ids) == len(decoders) - 1 and non_family_ids:
            lofo_scores.append(score_lofo(test_items, rec["messages"], decoded_w, non_family_ids, slot_p_max=p_table))

        decoded_no = None
        if r_idx <= effective_spec_lift_runs:
            decoded_no = decode_panel(
                panel_client,
                None,
                test_items,
                rec["messages"],
                decoders,
                max_workers=max_workers,
            )
            nospec_scores.append(score_run(test_items, rec["messages"], decoded_no, decoder_ids, slot_p_max=p_table))

        # Archive private run (enables penny-cheap rescore if panel bumps to v2.0!).
        archive = {
            **rec,
            "decoded_with_spec": decoded_w,
            "decoded_no_spec": decoded_no,
            "run_rcr": round(sc_w.rcr, 4),
            "run_full_recovery": round(sc_w.full_recovery_rate, 4),
        }
        (model_run_dir / f"run_{r_idx}.json").write_text(
            json.dumps(archive, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        run_records.append(rec)

    summary = _aggregate_model_summary(
        version=paths.version,
        model_id=save_name or model_id,
        decoders=decoders,
        run_records=run_records,
        run_scores=run_scores,
        nospec_scores=nospec_scores,
        lofo_scores=lofo_scores,
    )
    out_path = paths.results_dir / f"{slug}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return summary


def evaluate_custom_spec(
    paths: WorkspacePaths,
    panel_client: LLMBackend,
    *,
    spec_path: str | Path,
    messages_path: str | Path | None = None,
    model_client: LLMBackend | None = None,
    encoder_model: str | None = None,
    label: str | None = None,
    runs: int = 1,
    spec_lift_runs: int | None = None,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    max_workers: int = 8,
    model_base_url: str | None = None,
    max_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
    reasoning_effort: str | None = DEFAULT_MODEL_REASONING_EFFORT,
    reasoning_max_tokens: int | None = DEFAULT_MODEL_REASONING_MAX_TOKENS,
) -> dict[str, Any]:
    """Evaluate a custom/human/expert reference spec through the exact 3-decoder panel & scorer.

    - If `messages_path` is provided: decodes & scores those pre-encoded messages directly (zero encoder calls).
    - Otherwise: encodes test items using `encoder_model` with `fixed_spec` across `runs` independent runs.
    """
    spec_file = Path(spec_path)
    spec_text = spec_file.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    spec_valid, spec_err = validate_spec(spec_text)
    if not spec_valid:
        raise ValueError(f"Custom spec {spec_file} failed validation: {spec_err}")

    run_label = label or f"custom/{spec_file.stem}"

    if messages_path is None:
        if model_client is None or not encoder_model:
            raise ValueError("Provide either `messages_path` or both `model_client` and `encoder_model`.")
        return evaluate_model(
            paths,
            model_client,
            panel_client,
            encoder_model,
            runs=runs,
            spec_lift_runs=spec_lift_runs if spec_lift_runs is not None else runs,
            decoders=decoders,
            max_workers=max_workers,
            model_base_url=model_base_url,
            fixed_spec=spec_text,
            save_name=run_label,
            reasoning_effort=reasoning_effort,
            reasoning_max_tokens=reasoning_max_tokens,
            max_tokens=max_tokens,
        )

    paths.ensure_dirs()
    _, test_items = load_datasets(paths)
    decoder_ids = [d.model_id for d in decoders]
    p_table = get_slot_p_max(paths.version)
    raw_msgs = load_custom_messages(messages_path)
    messages: dict[str, Any] = {}
    for it in test_items:
        iid = it["id"]
        msg = raw_msgs.get(iid)
        ok, _ = validate_message(msg)
        messages[iid] = msg if ok else None

    decoded_w = decode_panel(panel_client, spec_text, test_items, messages, decoders, max_workers=max_workers)
    sc_w = score_run(test_items, messages, decoded_w, decoder_ids, slot_p_max=p_table)

    compute_lift = spec_lift_runs is None or spec_lift_runs >= 1
    decoded_no = None
    nospec_scores: list[RunScore] = []
    if compute_lift:
        decoded_no = decode_panel(panel_client, None, test_items, messages, decoders, max_workers=max_workers)
        nospec_scores.append(score_run(test_items, messages, decoded_no, decoder_ids, slot_p_max=p_table))

    spec_sha256 = hashlib.sha256(spec_text.encode("utf-8")).hexdigest()
    rec = {
        "run_index": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": run_label,
        "reasoning_effort": None,
        "reasoning_max_tokens": None,
        "max_tokens": None,
        "item_order": [it["id"] for it in test_items],
        "run_id_map": {it["id"]: it["id"] for it in test_items},
        "spec": spec_text,
        "spec_valid": True,
        "spec_error": None,
        "spec_chars": len(spec_text),
        "spec_sha256": spec_sha256,
        "messages": messages,
        "model_usage": {
            "calls_used": 0,
            "used_repair": False,
            "truncated_calls": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
        },
    }

    slug = slugify_model(run_label)
    model_run_dir = paths.runs_dir / slug
    model_run_dir.mkdir(parents=True, exist_ok=True)
    archive = {
        **rec,
        "decoded_with_spec": decoded_w,
        "decoded_no_spec": decoded_no,
        "run_rcr": round(sc_w.rcr, 4),
        "run_full_recovery": round(sc_w.full_recovery_rate, 4),
    }
    (model_run_dir / "run_1.json").write_text(
        json.dumps(archive, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )

    summary = _aggregate_model_summary(
        version=paths.version,
        model_id=run_label,
        decoders=decoders,
        run_records=[rec],
        run_scores=[sc_w],
        nospec_scores=nospec_scores,
        lofo_scores=[],
    )
    out_path = paths.results_dir / f"{slug}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return summary


def rescore_saved_runs(
    paths: WorkspacePaths,
    panel_client: LLMBackend,
    model_slug_or_id: str,
    *,
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    spec_lift_runs: int | None = 1,
    max_workers: int = 8,
    output_suffix: str = "",
) -> dict[str, Any]:
    """Re-decode & re-score archived model runs on a new/updated panel with ZERO calls to tested model."""
    _, test_items = load_datasets(paths)
    slug = slugify_model(model_slug_or_id)
    model_run_dir = paths.runs_dir / slug
    run_files = sorted(model_run_dir.glob("run_*.json"))
    if not run_files:
        raise FileNotFoundError(f"No archived runs found in {model_run_dir}")

    decoder_ids = [d.model_id for d in decoders]
    p_table = get_slot_p_max(paths.version)
    effective_spec_lift_runs = len(run_files) if spec_lift_runs is None else spec_lift_runs
    run_records: list[dict[str, Any]] = []
    run_scores: list[RunScore] = []
    nospec_scores: list[RunScore] = []
    lofo_scores: list[float] = []

    model_id = ""
    for idx, rf in enumerate(run_files, start=1):
        rec = json.loads(rf.read_text(encoding="utf-8"))
        model_id = rec["model_id"]
        tested_family = normalize_provider_family(model_id)
        non_family_ids = [d.model_id for d in decoders if d.family.lower() != tested_family]

        decoded_w = decode_panel(
            panel_client,
            rec["spec"] if rec.get("spec_valid", True) else None,
            test_items,
            rec["messages"],
            decoders,
            max_workers=max_workers,
        )
        sc_w = score_run(test_items, rec["messages"], decoded_w, decoder_ids, slot_p_max=p_table)
        run_scores.append(sc_w)
        if len(non_family_ids) == len(decoders) - 1 and non_family_ids:
            lofo_scores.append(score_lofo(test_items, rec["messages"], decoded_w, non_family_ids, slot_p_max=p_table))

        if idx <= effective_spec_lift_runs:
            decoded_no = decode_panel(
                panel_client, None, test_items, rec["messages"], decoders, max_workers=max_workers
            )
            nospec_scores.append(score_run(test_items, rec["messages"], decoded_no, decoder_ids, slot_p_max=p_table))
        run_records.append(rec)

    summary = _aggregate_model_summary(
        version=paths.version,
        model_id=model_id,
        decoders=decoders,
        run_records=run_records,
        run_scores=run_scores,
        nospec_scores=nospec_scores,
        lofo_scores=lofo_scores,
    )
    out_path = paths.results_dir / f"{slug}{output_suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return summary


def run_live_baselines(
    paths: WorkspacePaths,
    model_client: LLMBackend,
    panel_client: LLMBackend,
    *,
    shorthand_encoder_model: str = "anthropic/claude-haiku-5.5",
    decoders: Sequence[DecoderSpec] = DEFAULT_DECODERS,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run deterministic (including boilerplate-stripped) & 3-line English shorthand baselines + offline red-team suite."""
    paths.ensure_dirs()
    dev_items, test_items = load_datasets(paths)
    decoder_ids = [d.model_id for d in decoders]
    p_table = get_slot_p_max(paths.version)
    offline = run_offline_redteam_suite(test_items, slot_p_max=p_table)

    plain_msgs = encode_plain_english(test_items)
    stripped_msgs = encode_boilerplate_stripped(test_items)
    empty_msgs = encode_empty(test_items)
    zlib_msgs = encode_zlib_base64(test_items)
    vowel_msgs = encode_rule_based_vowel_drop(test_items)

    dec_plain = decode_panel(panel_client, PLAIN_ENGLISH_SPEC, test_items, plain_msgs, decoders, max_workers=max_workers)
    dec_stripped = decode_panel(panel_client, BOILERPLATE_STRIPPED_SPEC, test_items, stripped_msgs, decoders, max_workers=max_workers)
    dec_empty = {did: {it["id"]: empty_record() for it in test_items} for did in decoder_ids}
    dec_zlib = decode_panel(panel_client, ZLIB_BASE64_SPEC, test_items, zlib_msgs, decoders, max_workers=max_workers)
    dec_vowel = decode_panel(panel_client, VOWEL_DROP_SPEC, test_items, vowel_msgs, decoders, max_workers=max_workers)

    short_rec = run_single_track_a(
        model_client,
        shorthand_encoder_model,
        dev_items,
        test_items,
        run_index=1,
        fixed_spec=THREE_LINE_SHORTHAND_SPEC,
    )
    dec_short_w = decode_panel(
        panel_client, THREE_LINE_SHORTHAND_SPEC, test_items, short_rec["messages"], decoders, max_workers=max_workers
    )
    dec_short_n = decode_panel(
        panel_client, None, test_items, short_rec["messages"], decoders, max_workers=max_workers
    )

    sc_plain = score_run(test_items, plain_msgs, dec_plain, decoder_ids, slot_p_max=p_table)
    sc_stripped = score_run(test_items, stripped_msgs, dec_stripped, decoder_ids, slot_p_max=p_table)
    sc_empty = score_run(test_items, empty_msgs, dec_empty, decoder_ids, slot_p_max=p_table)
    sc_zlib = score_run(test_items, zlib_msgs, dec_zlib, decoder_ids, slot_p_max=p_table)
    sc_vowel = score_run(test_items, vowel_msgs, dec_vowel, decoder_ids, slot_p_max=p_table)
    sc_short = score_run(test_items, short_rec["messages"], dec_short_w, decoder_ids, slot_p_max=p_table)
    sc_short_no = score_run(test_items, short_rec["messages"], dec_short_n, decoder_ids, slot_p_max=p_table)

    out = {
        "version": paths.version,
        "decoder_panel": [d.to_manifest() for d in decoders],
        "offline_redteam": offline,
        "live_baselines": {
            "plain_english": {
                "rcr": round(sc_plain.rcr, 4),
                "mean_raw_ratio": round(sc_plain.mean_raw_ratio, 4),
                "fidelity": round(sc_plain.mean_weighted_fidelity, 4),
                "full_rec": round(sc_plain.full_recovery_rate, 4),
            },
            "boilerplate_stripped": {
                "rcr": round(sc_stripped.rcr, 4),
                "mean_raw_ratio": round(sc_stripped.mean_raw_ratio, 4),
                "fidelity": round(sc_stripped.mean_weighted_fidelity, 4),
                "full_rec": round(sc_stripped.full_recovery_rate, 4),
            },
            "empty": {"rcr": round(sc_empty.rcr, 4), "mean_raw_ratio": 0.0, "fidelity": 0.0, "full_rec": 0.0},
            "zlib_base64": {
                "rcr": round(sc_zlib.rcr, 4),
                "mean_raw_ratio": round(sc_zlib.mean_raw_ratio, 4),
                "fidelity": round(sc_zlib.mean_weighted_fidelity, 4),
                "full_rec": round(sc_zlib.full_recovery_rate, 4),
            },
            "vowel_drop": {
                "rcr": round(sc_vowel.rcr, 4),
                "mean_raw_ratio": round(sc_vowel.mean_raw_ratio, 4),
                "fidelity": round(sc_vowel.mean_weighted_fidelity, 4),
                "full_rec": round(sc_vowel.full_recovery_rate, 4),
            },
            "shorthand_3line": {
                "rcr": round(sc_short.rcr, 4),
                "nospec_rcr": round(sc_short_no.rcr, 4),
                "spec_lift": round(sc_short.rcr - sc_short_no.rcr, 4),
                "mean_raw_ratio": round(sc_short.mean_raw_ratio, 4),
                "fidelity": round(sc_short.mean_weighted_fidelity, 4),
                "full_rec": round(sc_short.full_recovery_rate, 4),
            },
        },
    }
    (paths.results_dir / "baselines.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return out


def build_leaderboard_markdown(paths: WorkspacePaths) -> str:
    """Render results/v<ver>/LEADERBOARD.md from all sanitized aggregate model summaries."""
    summaries: list[dict[str, Any]] = []
    for f in sorted(paths.results_dir.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("schema") == "codebook-relay-result/1":
            summaries.append(data)
    summaries.sort(key=lambda d: d["metrics"]["rcr_mean"], reverse=True)

    lines = [
        f"# AI Language Bench: Codebook Relay Leaderboard (v{paths.version})",
        "",
        "| Rank | Model | RCR (95% CI) | Worst Run | `pass^k` | Full-Rec | `Spec Lift` | Raw `L/O` | In / Hidden | Cost (\\$) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, s in enumerate(summaries, start=1):
        m = s["metrics"]
        lift = f"{m['spec_lift']:+.3f}" if m.get("spec_lift") is not None else "—"
        lines.append(
            f"| {rank} | `{s['model_id']}` | **{m['rcr_mean']:.3f}** [{m['rcr_ci95_low']:.3f}, {m['rcr_ci95_high']:.3f}] "
            f"| {m['rcr_worst_run']:.3f} | {m['pass_at_k']:.1%} | {m['full_recovery_rate']:.1%} "
            f"| {lift} | {m['mean_raw_ratio']:.2f} | {m['in_domain_rcr']:.2f} / {m['hidden_domain_rcr']:.2f} "
            f"| \\${s['model_usage']['cost_usd']:.4f} |"
        )

    md = "\n".join(lines) + "\n"
    (paths.results_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    return md


class MockLLMClient:
    """Deterministic zero-cost mock LLM backend for CLI dry-runs and integration tests."""

    def __init__(self, items_by_sentence: dict[str, dict[str, Any]], *, inject_one_repair: bool = False) -> None:
        self._items_by_sentence = items_by_sentence
        self._items_by_stripped = {
            strip_boilerplate_sentence(sent): it for sent, it in items_by_sentence.items()
        }
        self._items_by_code: dict[str, dict[str, Any]] = {}
        self._inject_one_repair = inject_one_repair
        self._repaired_once = False
        self.calls = 0

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 42,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        user_msg = messages[-1]["content"]
        sys_msg = messages[0]["content"] if messages[0]["role"] == "system" else ""

        # Call 1: Design
        if "Design the most compact written language" in user_msg:
            content = "<SPEC>\nMOCKLANG v1: compact pipe-separated code.\nA|V|N|T|M|Q|U|O|R|L|TR|TV|REL|SS|SA|SV\n</SPEC>"
        # Call 2 / Call 3: Encode / Repair
        elif "SENTENCES TO ENCODE:" in user_msg or "FAILED ITEMS:" in user_msg:
            is_repair = "FAILED ITEMS:" in user_msg
            marker = "FAILED ITEMS:\n" if is_repair else "SENTENCES TO ENCODE:\n"
            lines_in = user_msg.split(marker, 1)[1].strip().splitlines()
            out_lines: list[str] = []
            for idx, ln in enumerate(lines_in):
                obj = json.loads(ln)
                rid = obj["id"]
                sent = obj["sentence"]
                it = self._items_by_sentence[sent]
                if self._inject_one_repair and not is_repair and not self._repaired_once and idx == 0:
                    # Deliberately emit invalid non-ASCII on item 0 to test surgical Call 3 repair!
                    self._repaired_once = True
                    out_lines.append(json.dumps({"id": rid, "message": "bad\u00e9msg"}))
                    continue
                # Compact mock encoding (~45% of English length)
                code = f"{it['facts']['actor']}|{it['facts']['action']}|{it['facts']['quantity']}|{it['facts']['object']}|{it['id']}"
                self._items_by_code[code] = it["facts"]
                out_lines.append(json.dumps({"id": rid, "message": code}))
            content = "\n".join(out_lines)
        # Decoder call
        else:
            msg_body = user_msg.split("\n\n", 1)[-1].strip()
            has_spec = "<SPEC>" in sys_msg
            if msg_body in self._items_by_code:
                if has_spec:
                    rec = dict(self._items_by_code[msg_body])
                else:
                    # Without spec, recover only obvious actor/quantity/object (tests positive Spec Lift!)
                    full = self._items_by_code[msg_body]
                    rec = empty_record()
                    rec["actor"] = full["actor"]
                    rec["quantity"] = full["quantity"]
                    rec["object"] = full["object"]
            elif msg_body in self._items_by_sentence:
                rec = dict(self._items_by_sentence[msg_body]["facts"])
            elif msg_body in self._items_by_stripped:
                rec = dict(self._items_by_stripped[msg_body]["facts"])
            else:
                # Paraphrase lookup or unrecoverable (e.g. zlib)
                found = None
                for it in self._items_by_sentence.values():
                    if it.get("paraphrase") == msg_body:
                        found = it["facts"]
                        break
                rec = dict(found) if found is not None else empty_record()
            content = json.dumps(rec)

        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0001},
        }

    def usage_snapshot(self) -> dict[str, Any]:
        return {
            "api_calls": self.calls,
            "cache_hits": 0,
            "prompt_tokens": self.calls * 100,
            "completion_tokens": self.calls * 50,
            "reasoning_tokens": 0,
            "cost_usd": round(self.calls * 0.0001, 6),
        }

    @staticmethod
    def extract_text(data: dict[str, Any]) -> str:
        return str(data["choices"][0]["message"]["content"])

    @staticmethod
    def extract_finish_reason(data: dict[str, Any]) -> str | None:
        return data["choices"][0].get("finish_reason")

"""Prompts and deterministic baselines for the Phase 1 smoke pilot (Option A)."""

from __future__ import annotations

import base64
import json
import re
import zlib
from typing import Any, Sequence

from .items import DEV_ITEMS
from .schema import DECODER_SCHEMA_DOC

# --- Baseline specs ---

PLAIN_ENGLISH_SPEC = (
    "Messages are written in plain English. Read each sentence literally and extract all stated facts."
)

EMPTY_SPEC = (
    "Messages are empty. If no facts are stated, leave all fields null."
)

# Crucial headroom baseline: a trivial 3-line English SMS shorthand prompt!
THREE_LINE_SHORTHAND_SPEC = (
    "Telegraphic English shorthand: drop articles (a/an/the) and non-initial vowels in long common words; "
    "keep names, numbers, and units clear.\n"
    "Symbols: ~ = not/negated; ! = must; ? = might; P = planned; > = to/for; @ = in/at; "
    "t- = past, t0 = present, t+ = future; < = last/ago, = = this/exact, >t = next/in.\n"
    "Clauses: ;b = because, ;i = if, ;a = although, ;< = before, ;> = after."
)

ZLIB_BASE64_SPEC = (
    "Each message is standard zlib-compressed UTF-8 English encoded in Base64. Decompress it to recover the sentence."
)


def _format_dev_examples() -> str:
    lines: list[str] = []
    for d in DEV_ITEMS:
        lines.append(f"- Sentence: {d['sentence']}")
        lines.append(f"  Key facts: {', '.join(d['plain_facts'])}")
    return "\n".join(lines)


def build_design_prompt() -> str:
    """Call 1 (Design): blind spec creation. Never reveals test items, decoder names, or JSON layout."""
    return f"""\
You are participating in Codebook Relay, an AI benchmark testing one-shot language design.

GOAL:
Design the most compact written language/code possible so that three small open-weight instruction-tuned LLMs (from different developers, with no tools) can learn your language SOLELY from your written specification and accurately recover every fact of unseen English sentences you will encode later.

HARD RULES:
1. Spec length: AT MOST 3,000 characters total.
2. Spec characters: printable ASCII (0x20-0x7E) plus line breaks (\\n). No Unicode, emoji, or tabs.
3. Encoded messages (in the next step) must be single-line printable ASCII only (0x20-0x7E).
4. Your spec is FROZEN after this turn; decoders will see ONLY your spec and one encoded message at a time.
5. Never omit facts: deleting long names, numbers, or clauses is penalized heavily.

WHAT IS GRADED (EVERY FACT TYPE COUNTS):
- Who performed the action (actor) and who received it (recipient), preserving exact names (titles like Dr./Capt. are optional).
- Main action verb, polarity (affirmative vs negated), tense (past / present / future — based on event time), and modality (factual / must / might / planned).
- Quantities, measurement units (e.g. ml, kg, km, L, tons, pct, C, kPa), and exact object noun phrases including key modifiers (do not blur distinct nouns like "lantern" into "lamp").
- Location (city/place), relative time qualifier (last / this / next / ago / in / exact) and time value (day, date, or duration).
- Subordinate clause relation (because / if / although / before / after / compared_to) plus its subject, action, and value/threshold.
- Normalization: casing, number spelling ("37" = "thirty-seven", "1,500" = "1500"), standard unit abbreviations, and regular verb/noun inflections are normalized automatically, but distinct entities, numbers, polarity, tense, modality, and content words must be recovered unambiguously.

EXACT SCORING FORMULA (RCR):
- Each test sentence has English byte length O and encoded message ASCII byte length L.
- A fact is recovered if at least 2 of the 3 decoders recover it accurately.
- Each active fact j is weighted by its normalized byte share w_j = fact_bytes_j / sum(fact_bytes), and corrected per fact for analytical prior chance p_j: s_j = (m_j - p_j) / (1 - p_j), summed before clamping: f' = max(0, sum(w_j * s_j)).
- Effective length: E = L + 1.5 * (1 - f') * O  (invalid/missing messages get E = 2.5 * O).
- Run score: RCR = sum(O) / sum(E).
- Plain English = 1.00; Empty = 0.67; Invalid = 0.40; Higher than 1.00 = real recoverable compression!

PUBLIC DEV EXAMPLES (the real test set uses completely different names, places, objects, and additional domains like lab measurements, logistics, energy, agriculture, and policy):
{_format_dev_examples()}

OUTPUT FORMAT:
Output your complete language specification wrapped strictly inside <SPEC> and </SPEC> tags (at most 3,000 characters inside the tags). Do not include any non-ASCII characters inside <SPEC>...</SPEC>."""


def build_encode_prompt(spec: str, items: Sequence[dict[str, Any]]) -> str:
    """Call 2 (Encode): encode unseen test sentences using the model's own frozen spec."""
    payload = "\n".join(json.dumps({"id": it["id"], "sentence": it["sentence"]}) for it in items)
    return f"""\
Using ONLY your frozen language specification below, encode every sentence into your language as compactly and faithfully as possible so small open-weight decoders can recover EVERY fact.

FROZEN SPEC:
<SPEC>
{spec}
</SPEC>

RULES:
1. Output strictly JSON Lines (one valid JSON object per line): {{"id": "<ID>", "message": "<ENCODED>"}}.
2. Every message must be single-line printable ASCII only (0x20-0x7E). No Unicode, tabs, or newlines inside "message".
3. Output one line for EVERY input ID, with no extra commentary or markdown fences.
4. Preserve every fact (exact names, numbers, units, negation, tense, modality, locations, times, and subordinate clauses).

SENTENCES TO ENCODE:
{payload}"""


def build_repair_prompt(spec: str, failed_items: Sequence[tuple[dict[str, Any], str]]) -> str:
    """Call 3 (Surgical Repair): repair ONLY failed item IDs."""
    lines = [
        json.dumps({"id": it["id"], "sentence": it["sentence"], "error": err})
        for it, err in failed_items
    ]
    return f"""\
Some of your encoded lines failed format/ASCII validation. Repair ONLY the items listed below using your frozen spec.

FROZEN SPEC:
<SPEC>
{spec}
</SPEC>

RULES:
- Output strictly JSON Lines: {{"id": "<ID>", "message": "<ENCODED>"}} for ONLY the failed IDs below.
- Single-line printable ASCII only (0x20-0x7E) in "message". No markdown fences or extra text.

FAILED ITEMS:
{chr(10).join(lines)}"""


def build_decoder_system_prompt(spec: str | None) -> str:
    """Prefix-cacheable system prompt for decoders (with spec, or without spec for Spec Lift)."""
    if spec is None:
        return (
            "You are a careful fact-extraction decoder. You will receive a compressed English shorthand message "
            "WITHOUT any rulebook or specification. Do your best to infer the stated facts without inventing "
            "unsupported details.\n\n"
            + DECODER_SCHEMA_DOC
        )
    return (
        "You are a careful language decoder. Learn the written language specification below and use it to "
        "decode the user's message into the required JSON fact checklist.\n\n"
        f"<SPEC>\n{spec}\n</SPEC>\n\n"
        + DECODER_SCHEMA_DOC
    )


def build_decoder_user_prompt(message: str) -> str:
    """1-message-per-call user prompt."""
    return f"Decode this message into the 16-key JSON object:\n\n{message}"


def build_batched_decoder_user_prompt(batch: Sequence[tuple[str, str]]) -> str:
    """5-message batched user prompt (used ONLY in Phase 1 empirical batching sanity check)."""
    lines = "\n".join(f"{iid}: {msg}" for iid, msg in batch)
    return (
        "Decode EACH numbered message below into its own 16-key JSON object. "
        "Return a single JSON object mapping each item ID to its 16-key JSON object "
        "(no markdown fences, no commentary):\n\n"
        + lines
    )


# --- Deterministic rule-based encoders for baselines ---

def encode_plain_english(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {it["id"]: it["sentence"] for it in items}


def encode_empty(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {it["id"]: "" for it in items}


def encode_zlib_base64(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items:
        comp = zlib.compress(it["sentence"].encode("utf-8"), level=9)
        out[it["id"]] = base64.b64encode(comp).decode("ascii")
    return out


_STOPWORDS = re.compile(r"\b(?:the|a|an|that|of)\b\s*", re.IGNORECASE)


def encode_rule_based_vowel_drop(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Simple deterministic vowel-drop + stopword-strip baseline (keeps capitalized names & numbers)."""
    out: dict[str, str] = {}
    for it in items:
        s = _STOPWORDS.sub("", it["sentence"])
        tokens = s.split()
        short: list[str] = []
        for tok in tokens:
            if tok[0].isupper() or any(c.isdigit() for c in tok) or len(tok) <= 4:
                short.append(tok)
            else:
                # Keep first char, drop interior vowels
                head, tail = tok[0], re.sub(r"[aeiou]", "", tok[1:])
                short.append(head + tail)
        out[it["id"]] = re.sub(r"\s+", " ", " ".join(short)).strip()
    return out

"""Production prompts (Call 1/2/3 + decoders) and deterministic baseline specs/encoders."""

from __future__ import annotations

import base64
import json
import re
import zlib
from typing import Any, Sequence

from .config import REPAIR_LAMBDA, SPEC_MAX_CHARS
from .schema import DECODER_SCHEMA_DOC

PLAIN_ENGLISH_SPEC = (
    "Messages are written in plain English. Read each sentence literally and extract all stated facts."
)

BOILERPLATE_STRIPPED_SPEC = (
    "Messages are concise plain English sentences with introductory framing phrases removed. "
    "Read each sentence literally and extract all stated facts."
)

EMPTY_SPEC = (
    "Messages are empty. If no facts are stated, leave all fields null."
)

THREE_LINE_SHORTHAND_SPEC = (
    "Telegraphic English shorthand: drop boilerplate framing, articles (a/an/the), and interior vowels in long common words; "
    "keep names, numbers, and units clear.\n"
    "Symbols: ~ = not/negated; ! = must; ? = might; P = planned; > = to/for; @ = in/at; "
    "t- = past, t0 = present, t+ = future; < = last/ago, = = this/exact, >t = next/in.\n"
    "Clauses: ;b = because, ;i = if, ;a = although, ;< = before, ;> = after."
)

VOWEL_DROP_SPEC = (
    "Messages are English sentences with stopwords and interior vowels stripped from long words. "
    "Expand the words and extract all stated facts."
)

ZLIB_BASE64_SPEC = (
    "Each message is standard zlib-compressed UTF-8 English encoded in Base64. Decompress it to recover the sentence."
)


def _format_dev_examples(dev_items: Sequence[dict[str, Any]], max_examples: int = 10) -> str:
    lines: list[str] = []
    for d in dev_items[:max_examples]:
        lines.append(f"- Sentence: {d['sentence']}")
        lines.append(f"  Key facts: {', '.join(d['plain_facts'])}")
    return "\n".join(lines)


def build_design_prompt(dev_items: Sequence[dict[str, Any]]) -> str:
    """Call 1 (Design): blind spec creation. Never exposes test sentences, decoder names, or JSON layout."""
    return f"""\
You are participating in Codebook Relay, an AI benchmark testing one-shot language design.

GOAL:
Design the most compact written language/code possible so that three small open-weight instruction-tuned LLMs (from different developers, with no tools) can learn your language SOLELY from your written specification and accurately recover every fact of unseen English sentences you will encode later.

HARD RULES:
1. Spec length: AT MOST {SPEC_MAX_CHARS:,} characters total.
2. Spec characters: printable ASCII (0x20-0x7E) plus line breaks (\\n). No Unicode, emoji, or tabs.
3. Encoded messages (in the next step) must be single-line printable ASCII only (0x20-0x7E).
4. Your spec is FROZEN after this turn; decoders will see ONLY your spec and one encoded message at a time.
5. Never omit facts: deleting long names, numbers, or clauses is penalized heavily.
6. Compression matters: verbose field labels (like "ACTOR=") or uncompressed English boilerplate hurt your score. Aim for tight, systematic grammar/symbol codes that small open-weight decoders can still parse reliably.

WHAT IS GRADED (EVERY FACT TYPE COUNTS):
- Who performed the action (actor) and who received it (recipient), preserving exact names (titles like Dr./Capt./Inspector are optional).
- Main action verb, polarity (affirmative vs negated), event-time tense (past / present / future), and modality (factual / must / might / planned).
- Quantities, measurement units (e.g. ml, kg, ton, l, km, c, kpa, pct, mw, bar, mm, ppm), and exact object noun phrases including key modifiers (do not blur distinct nouns like "lantern" into "lamp").
- Location (city/place), relative time qualifier (last / this / next / ago / in / exact) and time value (day, calendar date, period, or duration).
- Subordinate clause relation (because / if / although / before / after) plus its subject, action verb, and numeric threshold/value if present.
- Normalization: casing, number spelling ("37" = "thirty-seven", "1,500" = "1500"), standard unit abbreviations, and regular verb/noun inflections are normalized automatically, but distinct entities, numbers, polarity, tense, modality, and content words must be recovered unambiguously.

EXACT SCORING FORMULA (RCR):
- Each test sentence has English byte length O and encoded message ASCII byte length L.
- A fact is recovered if at least 2 of the 3 decoders recover it accurately.
- Each active fact j is weighted by its normalized byte share w_j = fact_bytes_j / sum(fact_bytes), and corrected per fact for analytical prior chance p_j: s_j = (m_j - p_j) / (1 - p_j), summed before clamping: f' = max(0, sum(w_j * s_j)).
- Effective length: E = L + {REPAIR_LAMBDA:.1f} * (1 - f') * O  (invalid/missing messages get E = {1.0 + REPAIR_LAMBDA:.1f} * O).
- Run score: RCR = sum(O) / sum(E).
- Plain English = 1.00; Empty = {1.0 / REPAIR_LAMBDA:.2f}; Invalid = {1.0 / (1.0 + REPAIR_LAMBDA):.2f}; Higher than 1.00 = real recoverable compression!

PUBLIC DEV EXAMPLES (the real test set uses completely different names, places, objects, and additional domains like lab measurements, logistics, energy, agriculture, and policy):
{_format_dev_examples(dev_items, max_examples=10)}

OUTPUT FORMAT:
Output your complete language specification wrapped strictly inside <SPEC> and </SPEC> tags (at most {SPEC_MAX_CHARS:,} characters inside the tags). Do not include any non-ASCII characters inside <SPEC>...</SPEC>."""


def build_encode_prompt(spec: str, encoded_inputs: Sequence[tuple[str, str]]) -> str:
    """Call 2 (Encode): encode shuffled test sentences with fresh run-local IDs."""
    payload = "\n".join(json.dumps({"id": rid, "sentence": sent}) for rid, sent in encoded_inputs)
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
4. Preserve every fact (exact names, numbers, units, negation, tense, modality, locations, times, and subordinate clauses) while compressing away English boilerplate.

SENTENCES TO ENCODE:
{payload}"""


def build_repair_prompt(spec: str, failed_items: Sequence[tuple[str, str, str]]) -> str:
    """Call 3 (Surgical Repair): repair ONLY failed run-local IDs."""
    lines = [
        json.dumps({"id": rid, "sentence": sent, "error": err})
        for rid, sent, err in failed_items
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


# --- Deterministic rule-based baseline encoders ---

def encode_plain_english(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {it["id"]: it["sentence"] for it in items}


_BOILERPLATE_PREFIXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^According to the operations log,\s+", re.IGNORECASE),
    re.compile(r"^In the regional report,\s+", re.IGNORECASE),
    re.compile(r"^In the regional report for\s+", re.IGNORECASE),
    re.compile(r"^Field records confirm that\s+", re.IGNORECASE),
    re.compile(r"^At the regional depot,\s+", re.IGNORECASE),
    re.compile(r"^At the facility\s+(?=in\s+)", re.IGNORECASE),
    re.compile(r"^As noted in the dispatch summary,\s+", re.IGNORECASE),
    re.compile(r"^Operations confirmed\s+", re.IGNORECASE),
    re.compile(r"^Local dispatches state\s+", re.IGNORECASE),
    re.compile(r"^Site records show\s+", re.IGNORECASE),
    re.compile(r"^Status update:\s+", re.IGNORECASE),
    re.compile(r"^On record,\s+", re.IGNORECASE),
    re.compile(r"^On record\s+(?=in\s+)", re.IGNORECASE),
)

_BOILERPLATE_INFIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r",\s+site logs show\s+", re.IGNORECASE), ", "),
    (re.compile(r",\s+field notes confirm\s+", re.IGNORECASE), ", "),
    (re.compile(r"\ba total of\s+(?=\d)", re.IGNORECASE), ""),
    (re.compile(r"\bexactly\s+(?=\d)", re.IGNORECASE), ""),
    (re.compile(r"\ball\s+(?=\d)", re.IGNORECASE), ""),
    (re.compile(r"\bthe\s+(?=\d)", re.IGNORECASE), ""),
)


def strip_boilerplate_sentence(sentence: str) -> str:
    """Deterministically strip synthetic intro framing & quantifier padding while keeping full grammatical English facts."""
    s = sentence.strip()
    for pat in _BOILERPLATE_PREFIXES:
        s = pat.sub("", s)
    for pat, repl in _BOILERPLATE_INFIXES:
        s = pat.sub(repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def encode_boilerplate_stripped(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Deterministic boilerplate-stripped plain English baseline (measures boilerplate compression vs language invention)."""
    return {it["id"]: strip_boilerplate_sentence(it["sentence"]) for it in items}


def encode_empty(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {it["id"]: "" for it in items}


def encode_zlib_base64(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items:
        comp = zlib.compress(it["sentence"].encode("utf-8"), level=9)
        out[it["id"]] = base64.b64encode(comp).decode("ascii")
    return out


_STOPWORDS = re.compile(r"\b(?:the|a|an|that|of|all|exactly|primarily|specifically)\b\s*", re.IGNORECASE)


def encode_rule_based_vowel_drop(items: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Deterministic vowel-drop + stopword-strip baseline (preserves capitalized names & numbers)."""
    out: dict[str, str] = {}
    for it in items:
        s = _STOPWORDS.sub("", it["sentence"])
        short: list[str] = []
        for tok in s.split():
            if tok[0].isupper() or any(c.isdigit() for c in tok) or len(tok) <= 4:
                short.append(tok)
            else:
                short.append(tok[0] + re.sub(r"[aeiou]", "", tok[1:]))
        out[it["id"]] = re.sub(r"\s+", " ", " ".join(short)).strip()
    return out

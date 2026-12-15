"""Universal generic JSON fact checklist schema (16 slots) and analytical prior table."""

from __future__ import annotations

from typing import Any

# All 16 universal slots (identical for every item; unused slots are null).
# Phase 1 pilot finding: merged attribute+object into a single `object` phrase
# (eliminated ~60% of ceiling misses on compound nouns like "lithium cell", "solar pump"),
# and removed "refused" from modality (eliminated overlap with `negated: true`).
UNIVERSAL_SLOTS: tuple[str, ...] = (
    "actor",
    "action",
    "negated",
    "tense",
    "modality",
    "quantity",
    "unit",
    "object",
    "recipient",
    "location",
    "time_rel",
    "time_val",
    "relation",
    "sub_subject",
    "sub_action",
    "sub_value",
)

# Analytical majority-class prior probability p_max per slot under balanced generator priors.
SLOT_P_MAX: dict[str, float] = {
    "actor": 0.005,
    "action": 0.02,
    "negated": 0.50,
    "tense": 1.0 / 3.0,
    "modality": 0.25,
    "quantity": 0.005,
    "unit": 0.05,
    "object": 0.005,
    "recipient": 0.005,
    "location": 0.005,
    "time_rel": 0.20,
    "time_val": 0.05,
    "relation": 0.20,
    "sub_subject": 0.02,
    "sub_action": 0.02,
    "sub_value": 0.01,
}

# Enumerated slot vocabularies (used by decoder instructions & normalizer).
ENUM_VALUES: dict[str, tuple[str, ...]] = {
    "tense": ("past", "present", "future"),
    "modality": ("factual", "must", "might", "planned"),
    "time_rel": ("last", "this", "next", "ago", "in", "exact"),
    "relation": ("because", "if", "although", "before", "after", "compared_to"),
}

# JSON schema description shown ONLY to decoders (never to the language designer in Call 1).
DECODER_SCHEMA_DOC: str = """\
Return a single JSON object with EXACTLY these 16 keys (use null for any slot not stated in the sentence):
{
  "actor": "string or null (who performs the main action; omit titles like Dr./Capt./Inspector)",
  "action": "string or null (base verb of the main action, e.g. sell, inspect, approve, ship)",
  "negated": "boolean or null (true if the main action did NOT / does not / will not happen; false if affirmative)",
  "tense": "past | present | future | null (event time: past=already happened, present=happening now/today, future=upcoming/scheduled later)",
  "modality": "factual | must | might | planned | null (factual=plain statement/negation with no modal; must=obligation; might=possibility; planned=plans/intends)",
  "quantity": "number or null (numeric count or measurement amount, e.g. 37 or 240)",
  "unit": "string or null (measurement unit if present, e.g. ml, kg, ton, l, km, c, kpa, pct)",
  "object": "string or null (singular object noun phrase including its key modifier, e.g. blue lantern, solar pump, lithium cell, grey water)",
  "recipient": "string or null (person, company, or destination receiving the action, if stated)",
  "location": "string or null (city or place where the main event happens, if stated)",
  "time_rel": "last | this | next | ago | in | exact | null (use exact for calendar dates like June 14 or May 9; use this for today/this morning/this week)",
  "time_val": "string or null (day, date, period, or duration without relative prefix, e.g. tuesday, june 14, 3 day, morning, today)",
  "relation": "because | if | although | before | after | compared_to | null",
  "sub_subject": "string or null (subject of the subordinate clause, e.g. price, chamber temperature, wind speed)",
  "sub_action": "string or null (base verb of the subordinate clause, e.g. double, exceed, drop, fail)",
  "sub_value": "string or null (numeric threshold or value in the subordinate clause without prepositions like above/below, e.g. 42 c, 18 pct)"
}
Rules:
- Output ONLY valid JSON (no markdown fences, no extra text).
- Never hedge or list alternatives (e.g. "Lisbon or Lisburn"). Pick one value or null.
- Use lowercase canonical singular/base forms."""


def empty_record() -> dict[str, Any]:
    """Return an all-null universal checklist record."""
    return {k: None for k in UNIVERSAL_SLOTS}

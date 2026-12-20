"""Universal 16-slot generic JSON fact checklist schema and versioned analytical prior tables."""

from __future__ import annotations

from typing import Any

# All 16 universal slots (identical for every item; unused slots are null).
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

# Legacy v0.1.0 analytical majority-class prior table (preserved for exact v0.1.0 rescoring/analytics).
SLOT_P_MAX_V01: dict[str, float] = {
    "actor": 0.005,
    "action": 0.02,
    "negated": 0.50,
    "tense": 1.0 / 3.0,
    "modality": 2.0 / 3.0,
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

# v1.0.0 analytical majority-class prior table matching the decoupled generator priors.
# Every p_max is >= the true generator majority-class probability so blind prior guessing has E[s_ij] <= 0.
SLOT_P_MAX_V1: dict[str, float] = {
    "actor": 0.04,          # 24 short (0.8/24 = 0.0333) / 6 long (0.2/6 = 0.0333)
    "action": 0.12,         # Max verb share across core + 5 hidden domains
    "negated": 0.50,        # Exact 50/50 polarity balance
    "tense": 1.0 / 3.0,     # Exact 1/3 past, 1/3 present, 1/3 future
    "modality": 0.25,       # Exact 1/4 factual, 1/4 must, 1/4 might, 1/4 planned (decoupled from tense)
    "quantity": 0.005,      # Wide integer range
    "unit": 0.25,           # Max unit share among unit-bearing hidden items (4/16 = 0.25)
    "object": 0.05,         # Max core object share (2/3 * 1/3 * 1/5 = 0.0444)
    "recipient": 0.09,      # 12 recipients (1/12 = 0.0833)
    "location": 0.07,       # 16 locations (1/16 = 0.0625)
    "time_rel": 1.0 / 3.0,  # Present tense always uses "this" (1/3); "exact" is 2/9
    "time_val": 0.05,       # 10 present periods (1/30 = 0.0333); weekdays/dates/durations smaller
    "relation": 0.20,       # Exact 1/5 each of because, if, although, before, after
    "sub_subject": 0.07,    # Max core subordinate subject share (2/3 * 1/10 = 0.0667)
    "sub_action": 0.20,     # Accounts for hidden-domain threshold verbs {exceed, drop, spike}
    "sub_value": 0.03,      # Numeric threshold + unit space across hidden domains
}

# Active analytical prior table (v1.0.0).
SLOT_P_MAX: dict[str, float] = dict(SLOT_P_MAX_V1)


def get_slot_p_max(version: str | None = None) -> dict[str, float]:
    """Return the version-appropriate analytical majority-class prior table.

    Uses `SLOT_P_MAX_V01` for `0.*` versions (exact backward compatibility with v0.1.0),
    and `SLOT_P_MAX_V1` for v1.0+ or unspecified versions.
    """
    if version is not None and str(version).lstrip("v").startswith("0."):
        return dict(SLOT_P_MAX_V01)
    return dict(SLOT_P_MAX_V1)


# Active v1.0.0 enum values. Note: `compared_to` was unused in v0.1.0 and removed from the
# active enum list so decoders are not distracted; `normalizer.RELATION_CANON` still accepts
# `compared_to` for backward compatibility with legacy v0.1.0 records.
ENUM_VALUES: dict[str, tuple[str, ...]] = {
    "tense": ("past", "present", "future"),
    "modality": ("factual", "must", "might", "planned"),
    "time_rel": ("last", "this", "next", "ago", "in", "exact"),
    "relation": ("because", "if", "although", "before", "after"),
}

LEGACY_ENUM_VALUES: dict[str, tuple[str, ...]] = {
    "relation": ("because", "if", "although", "before", "after", "compared_to"),
}

# Shown ONLY to decoders (strictly hidden from Call 1 language design prompt).
DECODER_SCHEMA_DOC: str = """\
Return a single JSON object with EXACTLY these 16 keys (use null for any slot not stated in the sentence):
{
  "actor": "string or null (who performs the main action; omit titles like Dr./Capt./Inspector)",
  "action": "string or null (base verb of the main action, e.g. sell, inspect, approve, ship)",
  "negated": "boolean or null (true if the main action did NOT / does not / will not happen; false if affirmative)",
  "tense": "past | present | future | null (event time: past=already happened/had to/planned to/might have, present=happening now/today/this period, future=upcoming/scheduled later/in N days/within N days)",
  "modality": "factual | must | might | planned | null (factual=plain statement/negation including will/will not; must=obligation/had to/required; might=possibility/may; planned=explicitly plans/intends/scheduled)",
  "quantity": "number or null (numeric count or measurement amount, e.g. 37 or 240)",
  "unit": "string or null (measurement unit if present, e.g. ml, kg, ton, l, km, c, kpa, pct, mw, bar, mm, usd, hr)",
  "object": "string or null (singular object noun phrase including its key modifier, e.g. blue lantern, solar pump, lithium cell, grey water)",
  "recipient": "string or null (person, company, or destination receiving the action, if stated)",
  "location": "string or null (city or place where the main event happens, if stated)",
  "time_rel": "last | this | next | ago | in | exact | null (use exact for calendar dates like June 14 or May 9; use this for today/this morning/this week)",
  "time_val": "string or null (day, date, period, or duration without relative prefix, e.g. tuesday, june 14, 3 day, morning, today)",
  "relation": "because | if | although | before | after | null",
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

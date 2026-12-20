"""Pure-Python deterministic value normalizer for the universal 16-slot JSON checklist."""

from __future__ import annotations

import math
import re
from typing import Any

from .schema import ENUM_VALUES, LEGACY_ENUM_VALUES

# Compound rate/ratio units that legitimately contain a slash (NOT hedging).
COMPOUND_UNIT_SLASH = re.compile(
    r"\b(?:km|m|mm|cm|l|ml|g|mg|kg|mw|kw|w|usd|eur|c|bar|kpa|ppm|ton|tons)"
    r"\s*/\s*"
    r"(?:h|hr|hrs|s|sec|min|d|day|wk|l|kg|m|m2|m3|ton|tons)\b",
    re.IGNORECASE,
)

HEDGING_PATTERNS = (
    re.compile(r"\bor\b", re.IGNORECASE),
    re.compile(r"\beither\b", re.IGNORECASE),
    re.compile(r"\bmaybe\b", re.IGNORECASE),
    re.compile(r"\bperhaps\b", re.IGNORECASE),
    re.compile(r"\bpossibly\b", re.IGNORECASE),
    re.compile(r"\bunsure\b", re.IGNORECASE),
    re.compile(r"\bunknown\b", re.IGNORECASE),
    # Slash between words (e.g. "Brugge/Aarhus") is hedging; numeric calendar dates like "11/27"
    # and compound rate units like "km/h" or "l/min" are NOT.
    re.compile(r"[a-z]\s*/\s*[a-z]", re.IGNORECASE),
)

HONORIFICS = re.compile(
    r"^(?:dr|prof|professor|mr|mrs|ms|mx|capt|captain|eng|engineer|inspector|chief|director|analyst|officer)\.?\s+",
    re.IGNORECASE,
)

LEADING_ARTICLES = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)

SMALL_NUMS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS_NUMS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

# Published, auditable verb & predicate canonicalizer.
VERB_CANON: dict[str, str] = {
    "sell": "sell", "sold": "sell", "selling": "sell", "sells": "sell", "vended": "sell", "vend": "sell",
    "buy": "buy", "bought": "buy", "buying": "buy", "buys": "buy", "purchased": "buy", "purchase": "buy", "purchasing": "buy", "purchases": "buy",
    "ship": "ship", "shipped": "ship", "shipping": "ship", "ships": "ship", "dispatched": "ship", "dispatch": "ship", "dispatching": "ship", "dispatches": "ship", "sent": "ship", "send": "ship", "sending": "ship", "sends": "ship",
    "inspect": "inspect", "inspected": "inspect", "inspecting": "inspect", "inspects": "inspect", "checked": "inspect", "check": "inspect", "checking": "inspect", "checks": "inspect", "examined": "inspect", "examine": "inspect", "examining": "inspect", "examines": "inspect",
    "approve": "approve", "approved": "approve", "approving": "approve", "approves": "approve", "authorized": "approve", "authorize": "approve", "authorizing": "approve", "authorizes": "approve",
    "cancel": "cancel", "canceled": "cancel", "cancelled": "cancel", "canceling": "cancel", "cancelling": "cancel", "cancels": "cancel",
    "repair": "repair", "repaired": "repair", "repairing": "repair", "repairs": "repair", "fixed": "repair", "fix": "repair", "fixing": "repair", "fixes": "repair",
    "record": "record", "recorded": "record", "recording": "record", "records": "record", "logged": "record", "log": "record", "logging": "record", "logs": "record", "measured": "record", "measure": "record", "measuring": "record", "measures": "record",
    "transfer": "transfer", "transferred": "transfer", "transferring": "transfer", "transfers": "transfer", "moved": "transfer", "move": "transfer", "moving": "transfer", "moves": "transfer",
    "calibrate": "calibrate", "calibrated": "calibrate", "calibrating": "calibrate", "calibrates": "calibrate",
    "replace": "replace", "replaced": "replace", "replacing": "replace", "replaces": "replace", "swapped": "replace", "swap": "replace", "swapping": "replace", "swaps": "replace",
    "revoke": "revoke", "revoked": "revoke", "revoking": "revoke", "revokes": "revoke", "suspended": "revoke", "suspend": "revoke", "suspending": "revoke", "suspends": "revoke",
    "sign": "sign", "signed": "sign", "signing": "sign", "signs": "sign",
    "rent": "rent", "rented": "rent", "renting": "rent", "rents": "rent", "leased": "rent", "lease": "rent", "leasing": "rent", "leases": "rent",
    "deliver": "deliver", "delivered": "deliver", "delivering": "deliver", "delivers": "deliver",
    "archive": "archive", "archived": "archive", "archiving": "archive", "archives": "archive", "stored": "archive", "store": "archive", "storing": "archive", "stores": "archive",
    "pump": "pump", "pumps": "pump", "pumped": "pump", "pumping": "pump",
    "test": "test", "tested": "test", "testing": "test", "tests": "test", "assayed": "test", "assay": "test", "assaying": "test", "assays": "test",
    "filter": "filter", "filtered": "filter", "filtering": "filter", "filters": "filter",
    "audit": "audit", "audited": "audit", "auditing": "audit", "audits": "audit", "reviewed": "audit", "review": "audit", "reviewing": "audit", "reviews": "audit",
    "reroute": "reroute", "rerouted": "reroute", "rerouting": "reroute", "reroutes": "reroute", "diverted": "reroute", "divert": "reroute", "diverting": "reroute", "diverts": "reroute",
    # Additional naturalistic domain verbs
    "release": "release", "released": "release", "releasing": "release", "releases": "release",
    "install": "install", "installed": "install", "installing": "install", "installs": "install",
    "issue": "issue", "issued": "issue", "issuing": "issue", "issues": "issue",
    "order": "order", "ordered": "order", "ordering": "order", "orders": "order",
    "collect": "collect", "collected": "collect", "collecting": "collect", "collects": "collect",
    "unload": "unload", "unloaded": "unload", "unloading": "unload", "unloads": "unload",
    "allocate": "allocate", "allocated": "allocate", "allocating": "allocate", "allocates": "allocate",
    "upgrade": "upgrade", "upgraded": "upgrade", "upgrading": "upgrade", "upgrades": "upgrade",
    "withdraw": "withdraw", "withdrew": "withdraw", "withdrawn": "withdraw", "withdrawing": "withdraw", "withdraws": "withdraw",
    "quarantine": "quarantine", "quarantined": "quarantine", "quarantining": "quarantine", "quarantines": "quarantine",
    "seal": "seal", "sealed": "seal", "sealing": "seal", "seals": "seal",
    "drain": "drain", "drained": "drain", "draining": "drain", "drains": "drain",
    "deploy": "deploy", "deployed": "deploy", "deploying": "deploy", "deploys": "deploy",
    "recall": "recall", "recalled": "recall", "recalling": "recall", "recalls": "recall",
    "file": "file", "filed": "file", "filing": "file", "files": "file",
    # Subordinate clause predicates
    "double": "double", "doubled": "double", "doubling": "double", "doubles": "double", "2x": "double", "twice": "double",
    "triple": "triple", "tripled": "triple", "tripling": "triple", "triples": "triple", "3x": "triple",
    "halve": "halve", "halved": "halve", "halving": "halve", "halves": "halve",
    "exceed": "exceed", "exceeded": "exceed", "exceeding": "exceed", "exceeds": "exceed", "surpassed": "exceed", "surpass": "exceed", "surpassing": "exceed", "surpasses": "exceed", "rose above": "exceed", "went above": "exceed", "goes above": "exceed", "go above": "exceed", "above": "exceed", "exceeds above": "exceed", "went over": "exceed",
    "drop": "drop", "dropped": "drop", "dropping": "drop", "drops": "drop", "fell": "drop", "fall": "drop", "falls": "drop", "falling": "drop", "decreased": "drop", "decrease": "drop", "decreases": "drop", "decreasing": "drop", "drop below": "drop", "drops below": "drop", "dropped below": "drop", "dropping below": "drop", "fell below": "drop", "fall below": "drop", "falls below": "drop", "falling below": "drop",
    "fail": "fail", "failed": "fail", "failing": "fail", "fails": "fail", "broke": "fail", "broken": "fail", "break": "fail", "breaks": "fail", "breaking": "fail", "malfunctioned": "fail", "malfunction": "fail", "malfunctions": "fail",
    "delay": "delay", "delayed": "delay", "delaying": "delay", "delays": "delay", "postponed": "delay", "postpone": "delay", "postpones": "delay", "postponing": "delay",
    "arrive": "arrive", "arrived": "arrive", "arriving": "arrive", "arrives": "arrive", "reached": "arrive", "reach": "arrive", "reaches": "arrive",
    "expire": "expire", "expired": "expire", "expiring": "expire", "expires": "expire", "lapsed": "expire", "lapse": "expire", "lapses": "expire", "lapsing": "expire",
    "flood": "flood", "flooded": "flood", "flooding": "flood", "floods": "flood",
    "freeze": "freeze", "froze": "freeze", "frozen": "freeze", "freezing": "freeze", "freezes": "freeze",
    "jam": "jam", "jammed": "jam", "jamming": "jam", "jams": "jam", "blocked": "jam", "block": "jam", "blocks": "jam", "blocking": "jam", "stuck": "jam",
    "miss": "miss", "missed": "miss", "missing": "miss", "misses": "miss",
    "pass": "pass", "passed": "pass", "passing": "pass", "passes": "pass", "cleared": "pass", "clear": "pass", "clears": "pass",
    "rise": "rise", "rose": "rise", "risen": "rise", "rising": "rise", "rises": "rise", "increased": "rise", "increase": "rise", "increases": "rise", "increasing": "rise",
    "spike": "spike", "spiked": "spike", "spiking": "spike", "spikes": "spike", "spike above": "spike", "spikes above": "spike", "spiked above": "spike",
    "leak": "leak", "leaked": "leak", "leaking": "leak", "leaks": "leak",
    "shift": "shift", "shifted": "shift", "shifting": "shift", "shifts": "shift",
    "start": "start", "starts": "start", "started": "start", "starting": "start", "begin": "start", "begins": "start", "began": "start", "begun": "start", "beginning": "start",
    "close": "close", "closed": "close", "closing": "close", "closes": "close", "shut": "close", "shuts": "close", "shutting": "close",
    "stall": "stall", "stalled": "stall", "stalling": "stall", "stalls": "stall",
    "drift": "drift", "drifted": "drift", "drifting": "drift", "drifts": "drift",
    "overheat": "overheat", "overheated": "overheat", "overheating": "overheat", "overheats": "overheat",
    "crack": "crack", "cracked": "crack", "cracking": "crack", "cracks": "crack",
    "collapse": "collapse", "collapsed": "collapse", "collapsing": "collapse", "collapses": "collapse",
    "surge": "surge", "surged": "surge", "surging": "surge", "surges": "surge",
    "dip": "drop", "dipped": "drop", "dips": "drop",
}

UNIT_CANON: dict[str, str] = {
    "c": "c", "°c": "c", "deg c": "c", "degrees c": "c", "celsius": "c", "degrees celsius": "c",
    "kpa": "kpa", "kilopascals": "kpa", "kilopascal": "kpa",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "km/h": "km/h", "kph": "km/h", "km per hour": "km/h",
    "m/s": "m/s", "meters per second": "m/s", "metres per second": "m/s",
    "l/min": "l/min", "liters per minute": "l/min", "litres per minute": "l/min",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "g": "g", "gram": "g", "grams": "g",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "hr": "hr", "hrs": "hr", "hour": "hr", "hours": "hr", "h": "hr",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "pct": "pct", "%": "pct", "percent": "pct", "percentage": "pct",
    "usd": "usd", "$": "usd", "dollar": "usd", "dollars": "usd",
    "eur": "eur", "€": "eur", "euro": "eur", "euros": "eur",
    "mw": "mw", "megawatt": "mw", "megawatts": "mw",
    "kw": "kw", "kilowatt": "kw", "kilowatts": "kw",
    "bar": "bar", "bars": "bar",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "ppm": "ppm", "parts per million": "ppm",
    "tons": "ton", "ton": "ton", "tonnes": "ton", "tonne": "ton", "metric tons": "ton", "metric ton": "ton",
}

TIME_REL_CANON: dict[str, str] = {
    "last": "last", "previous": "last", "past": "last", "prior": "last",
    "this": "this", "current": "this",
    "next": "next", "following": "next", "upcoming": "next",
    "ago": "ago", "earlier": "ago", "before": "ago",
    "in": "in", "within": "in", "after": "in",
    "exact": "exact", "on": "exact", "at": "exact",
}

MODALITY_CANON: dict[str, str] = {
    "factual": "factual", "certain": "factual", "indicative": "factual", "confirmed": "factual",
    "must": "must", "required": "must", "obligated": "must", "obliged": "must",
    "has to": "must", "have to": "must", "had to": "must", "need to": "must", "needs to": "must", "needed to": "must",
    "might": "might", "may": "might", "could": "might", "possible": "might", "might have": "might", "may have": "might",
    "planned": "planned", "plan": "planned", "plans": "planned", "plans to": "planned", "planned to": "planned",
    "scheduled": "planned", "scheduled to": "planned", "intended": "planned", "intends": "planned", "intended to": "planned", "intends to": "planned",
}

RELATION_CANON: dict[str, str] = {
    "because": "because", "since": "because", "due to": "because", "as": "because", "cause": "because",
    "if": "if", "provided": "if", "provided that": "if", "when": "if", "unless": "if", "condition": "if", "assuming": "if",
    "although": "although", "though": "although", "even though": "although", "despite": "although", "while": "although",
    "before": "before", "prior to": "before", "prior to when": "before", "before when": "before",
    "after": "after", "following": "after", "once": "after", "right after": "after", "following when": "after", "as soon as": "after",
    # Preserved for backward compatibility with legacy v0.1.0 records.
    "compared_to": "compared_to", "compared to": "compared_to", "than": "compared_to", "versus": "compared_to", "vs": "compared_to",
}

WEEKDAY_CANON: dict[str, str] = {
    "mon": "monday", "monday": "monday",
    "tue": "tuesday", "tues": "tuesday", "tuesday": "tuesday",
    "wed": "wednesday", "weds": "wednesday", "wednesday": "wednesday",
    "thu": "thursday", "thur": "thursday", "thurs": "thursday", "thursday": "thursday",
    "fri": "friday", "friday": "friday",
    "sat": "saturday", "saturday": "saturday",
    "sun": "sunday", "sunday": "sunday",
}

MONTH_CANON: dict[str, str] = {
    "jan": "january", "january": "january",
    "feb": "february", "february": "february",
    "mar": "march", "march": "march",
    "apr": "april", "april": "april",
    "may": "may",
    "jun": "june", "june": "june",
    "jul": "july", "july": "july",
    "aug": "august", "august": "august",
    "sep": "september", "sept": "september", "september": "september",
    "oct": "october", "october": "october",
    "nov": "november", "november": "november",
    "dec": "december", "december": "december",
}

IRREGULAR_PLURALS: dict[str, str] = {
    "batteries": "battery",
    "valves": "valve",
    "crates": "crate",
    "lanterns": "lantern",
    "turbines": "turbine",
    "permits": "permit",
    "filters": "filter",
    "sensors": "sensor",
    "samples": "sample",
    "vials": "vial",
    "invoices": "invoice",
    "licenses": "license",
    "pipes": "pipe",
    "cells": "cell",
    "containers": "container",
    "pumps": "pump",
    "cables": "cable",
    "beacons": "beacon",
    "modules": "module",
    "nozzles": "nozzle",
    "blades": "blade",
    "gauges": "gauge",
    "cartridges": "cartridge",
    "capsules": "capsule",
    "certificates": "certificate",
    "batches": "batch",
    "boxes": "box",
    "lens": "lens",
    "lenses": "lens",
    "gas": "gas",
    "gases": "gas",
    "bus": "bus",
    "buses": "bus",
    "canvas": "canvas",
    "trays": "tray",
    "assays": "assay",
    "chassis": "chassis",
    "series": "series",
    "days": "day",
    "weeks": "week",
    "months": "month",
    "hours": "hour",
    "minutes": "minute",
}


def is_hedged(text: str) -> bool:
    """Return True if a string hedges between multiple alternatives."""
    if not text:
        return False
    # Strip legitimate compound rate/ratio units (e.g. "km/h", "m/s", "l/min") before slash check.
    cleaned = COMPOUND_UNIT_SLASH.sub(" ", text)
    return any(pat.search(cleaned) for pat in HEDGING_PATTERNS)


def _clean_text(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"[\u2018\u2019]", "'", s)
    s = re.sub(r"[\u2013\u2014]", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:!?\"'")


def parse_number(val: Any) -> float | None:
    """Parse numeric literals or English number words into a finite float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    s = _clean_text(str(val))
    if not s or is_hedged(s):
        return None
    s_num = s.replace(",", "").lstrip("$€+")
    try:
        fval = float(s_num)
        return fval if math.isfinite(fval) else None
    except ValueError:
        pass
    m = re.match(r"^(-?\d+(?:\.\d+)?)\b", s_num)
    if m and len(s_num.split()) <= 2:
        rest = s_num[m.end():].strip()
        if not rest or rest in UNIT_CANON or not re.search(r"\d", rest):
            fval = float(m.group(1))
            return fval if math.isfinite(fval) else None
    tokens = [t for t in re.sub(r"[-]", " ", s).split() if t != "and"]
    if not tokens:
        return None
    total = 0
    current = 0
    matched = False
    for tok in tokens:
        if tok in SMALL_NUMS:
            current += SMALL_NUMS[tok]
            matched = True
        elif tok in TENS_NUMS:
            current += TENS_NUMS[tok]
            matched = True
        elif tok == "hundred":
            current = max(1, current) * 100
            matched = True
        elif tok == "thousand":
            total += max(1, current) * 1000
            current = 0
            matched = True
        else:
            return None
    return float(total + current) if matched else None


def _singularize_word(word: str) -> str:
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _normalize_phrase_nouns(s: str, *, strip_leading_qty: bool = False) -> str:
    s = LEADING_ARTICLES.sub("", s)
    if strip_leading_qty:
        s = re.sub(r"^(?:batch|total|set|lot)\s+of\s+", "", s)
        parts = s.split()
        while len(parts) >= 2 and (
            re.fullmatch(r"[\d,]+(?:\.\d+)?", parts[0])
            or parts[0] in SMALL_NUMS
            or parts[0] in TENS_NUMS
            or parts[0] in ("hundred", "thousand")
            or ("-" in parts[0] and parse_number(parts[0]) is not None)
        ):
            parts = parts[1:]
        # Also strip accidental leading unit+of (e.g., "ml of agar broth" -> "agar broth")
        if len(parts) >= 3 and parts[0] in UNIT_CANON and parts[1] == "of":
            parts = parts[2:]
        s = LEADING_ARTICLES.sub("", " ".join(parts))
    parts = s.split()
    if not parts:
        return ""
    parts[-1] = _singularize_word(parts[-1])
    return " ".join(parts)


_MONTH_BY_NUM: dict[int, str] = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december",
}
_TIME_UNIT_CANON: dict[str, str] = {
    "h": "hour", "hr": "hour", "hrs": "hour", "hour": "hour", "hours": "hour",
    "d": "day", "day": "day", "days": "day",
    "wk": "week", "wks": "week", "week": "week", "weeks": "week",
    "mo": "month", "mos": "month", "month": "month", "months": "month",
    "min": "minute", "mins": "minute", "minute": "minute", "minutes": "minute",
}


def _normalize_time_val(s: str) -> str:
    s = LEADING_ARTICLES.sub("", s)
    s = re.sub(r"^(?:last|this|next|previous|following|on|in|within)\s+", "", s)
    s = re.sub(r"\s+ago$", "", s)
    # Handle numeric M/D or MM-DD calendar dates (e.g. "11/27" -> "november 27", "4/3" -> "april 3")
    m_date = re.fullmatch(r"(\d{1,2})\s*[/\-]\s*(\d{1,2})", s)
    if m_date:
        mon_n, day_n = int(m_date.group(1)), int(m_date.group(2))
        if 1 <= mon_n <= 12 and 1 <= day_n <= 31:
            return f"{_MONTH_BY_NUM[mon_n]} {day_n}"
    # Strip English ordinals ("14th" -> "14") before splitting concatenated digit+unit ("6h" -> "6 h")
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    # Separate concatenated month+day ("apr7" -> "apr 7") and digit+timeunit ("6h" -> "6 h", "3d" -> "3 d")
    s = re.sub(r"\b([a-z]{3,9})(\d{1,2})\b", r"\1 \2", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)([a-z]+)\b", r"\1 \2", s)
    out: list[str] = []
    for tok in s.split():
        tok = tok.strip(",")
        if tok in WEEKDAY_CANON:
            out.append(WEEKDAY_CANON[tok])
        elif tok in MONTH_CANON:
            out.append(MONTH_CANON[tok])
        elif tok in _TIME_UNIT_CANON:
            out.append(_TIME_UNIT_CANON[tok])
        else:
            num = parse_number(tok)
            if num is not None and num.is_integer():
                out.append(str(int(num)))
            else:
                out.append(_singularize_word(tok))
    # Normalize day-first calendar dates ("14 june" -> "june 14") for naturalistic items.
    if len(out) == 2 and out[0].isdigit() and out[1] in set(MONTH_CANON.values()):
        day_n = int(out[0])
        if 1 <= day_n <= 31:
            return f"{out[1]} {day_n}"
    return " ".join(out)


def _normalize_sub_value(s: str) -> str:
    s = LEADING_ARTICLES.sub("", s)
    s = re.sub(r"^(?:above|below|over|under|at least|at most|more than|less than|greater than)\s+", "", s)
    # Match numeric value + optional concatenated or spaced unit (e.g. "66c", "25pct", "410ppm", "42 °C", "90 km/h")
    m = re.match(r"^(-?[\d,]+(?:\.\d+)?)\s*([%°a-z/]+(?:\s+[a-z/]+)*)?$", s)
    if m:
        num = parse_number(m.group(1))
        unit_raw = (m.group(2) or "").strip()
        if num is not None:
            num_str = str(int(num)) if num.is_integer() else f"{num:g}"
            if unit_raw and unit_raw in UNIT_CANON:
                return f"{num_str} {UNIT_CANON[unit_raw]}"
            if not unit_raw:
                return num_str
    parts = s.split()
    if len(parts) >= 2:
        num = parse_number(parts[0])
        rest = " ".join(parts[1:])
        if num is not None and rest in UNIT_CANON:
            num_str = str(int(num)) if num.is_integer() else f"{num:g}"
            return f"{num_str} {UNIT_CANON[rest]}"
    return _normalize_phrase_nouns(s)


def normalize_slot(slot: str, val: Any) -> Any:
    """Normalize a single checklist slot into canonical form, or None / '__HEDGED__'."""
    if val is None:
        return None
    if isinstance(val, str):
        raw = val.strip()
        if not raw or raw.lower() in ("null", "none", "n/a", "na", ""):
            return None
        if is_hedged(raw):
            return "__HEDGED__"

    if slot == "negated":
        if isinstance(val, bool):
            return val
        s = _clean_text(str(val))
        if s in ("true", "yes", "1", "negated", "negative"):
            return True
        if s in ("false", "no", "0", "affirmative", "positive"):
            return False
        return None

    if slot == "quantity":
        num = parse_number(val)
        if num is None:
            return None
        return int(num) if num.is_integer() else round(num, 4)

    s = _clean_text(str(val))
    if not s:
        return None

    if slot == "tense":
        return s if s in ENUM_VALUES["tense"] else None
    if slot == "modality":
        return MODALITY_CANON.get(s, s if s in ENUM_VALUES["modality"] else None)
    if slot == "time_rel":
        return TIME_REL_CANON.get(s, s if s in ENUM_VALUES["time_rel"] else None)
    if slot == "relation":
        allowed = LEGACY_ENUM_VALUES["relation"]
        return RELATION_CANON.get(s, s if s in allowed else None)
    if slot == "unit":
        return UNIT_CANON.get(s, s)
    if slot in ("actor", "recipient", "location"):
        s = HONORIFICS.sub("", s)
        s = LEADING_ARTICLES.sub("", s)
        return re.sub(r"\s*-\s*", "-", s).strip()
    if slot in ("action", "sub_action"):
        return VERB_CANON.get(s, s)
    if slot == "object":
        return _normalize_phrase_nouns(s, strip_leading_qty=True)
    if slot == "sub_subject":
        return _normalize_phrase_nouns(s)
    if slot == "time_val":
        return _normalize_time_val(s)
    if slot == "sub_value":
        return _normalize_sub_value(s)
    return s


def slot_matches(slot: str, gold_val: Any, pred_val: Any) -> bool:
    """Deterministic exact comparison after canonical normalization."""
    g = normalize_slot(slot, gold_val)
    p = normalize_slot(slot, pred_val)
    if g is None or p is None or p == "__HEDGED__":
        return False
    if slot == "quantity":
        return abs(float(g) - float(p)) <= 1e-6
    return g == p

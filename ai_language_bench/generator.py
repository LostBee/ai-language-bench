"""Seeded synthetic fact-bundle generator with balanced priors, 18-template syntax, passive voice, and naturalistic holdout."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence

from . import BENCHMARK_VERSION
from .config import DEFAULT_DEV_COUNT, DEFAULT_HIDDEN_RATIO, DEFAULT_TEST_COUNT
from .schema import UNIVERSAL_SLOTS


# --- Disjoint PUBLIC DEV value pools (used ONLY for dev split shown in Call 1) ---

DEV_ACTORS: tuple[str, ...] = (
    "Hannah", "Mateo", "Priya", "Tomas", "Lina", "Kenji", "David", "Clara",
    "Jonas", "Mei", "Samir", "Elena", "Owen", "Nora", "Felix", "Hana",
)
DEV_RECIPIENTS: tuple[str, ...] = (
    "Marco", "Sofia", "Liam", "Aisha", "Hugo", "Maya", "Leo", "Kira",
    "Northstar Co", "Harbor Desk",
)
DEV_LOCATIONS: tuple[str, ...] = (
    "Porto", "Leeds", "Oslo", "Lyon", "Baku", "Lima", "Bern", "Cork",
    "Graz", "Ghent",
)
DEV_SEMANTIC_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "verbs": [
            ("buy", "bought", "buying", "purchase", "purchased", "purchasing", "from"),
            ("ship", "shipped", "shipping", "dispatch", "dispatched", "dispatching", "to"),
            ("deliver", "delivered", "delivering", "deliver", "delivered", "delivering", "to"),
            ("inspect", "inspected", "inspecting", "check", "checked", "checking", "for"),
        ],
        "objects": [
            ("ceramic bowl", "ceramic bowls"),
            ("wooden crate", "wooden crates"),
            ("silver coin", "silver coins"),
            ("glass jar", "glass jars"),
            ("linen banner", "linen banners"),
            ("canvas tent", "canvas tents"),
        ],
    },
    {
        "verbs": [
            ("rent", "rented", "renting", "lease", "leased", "leasing", "from"),
            ("inspect", "inspected", "inspecting", "check", "checked", "checking", "for"),
        ],
        "objects": [
            ("electric bike", "electric bikes"),
            ("rubber hose", "rubber hoses"),
            ("plastic tray", "plastic trays"),
        ],
    },
    {
        "verbs": [
            ("archive", "archived", "archiving", "store", "stored", "storing", "for"),
            ("inspect", "inspected", "inspecting", "check", "checked", "checking", "for"),
        ],
        "objects": [
            ("paper invoice", "paper invoices"),
            ("vendor receipt", "vendor receipts"),
        ],
    },
)

# (sub_subject, sub_action_base, past_surface, present_surface, para_past, para_present)
DEV_SUB_CLAUSES: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("local market", "close", "the local market closed early", "the local market closes early", "the local market shut early", "the local market shuts early"),
    ("coastal ferry", "delay", "the coastal ferry delayed departure", "the coastal ferry delays departure", "the coastal ferry postponed departure", "the coastal ferry postpones departure"),
    ("vault light", "fail", "the vault light failed", "the vault light fails", "the vault light broke", "the vault light breaks"),
    ("main battery", "leak", "the main battery leaked", "the main battery leaks", "the main battery leaked", "the main battery leaks"),
    ("summer festival", "start", "the summer festival started", "the summer festival starts", "the summer festival began", "the summer festival begins"),
    ("annual audit", "pass", "the annual audit passed", "the annual audit passes", "the annual audit cleared", "the annual audit clears"),
)

# --- Public SYNTHETIC DEMO test pools (disjoint from DEV and from live private pools) ---
# Active-version private value pools live strictly in gitignored `data/private/private_pools_v<ver>.json`
# and are passed via `--pools` (never committed to public git).

DEMO_TEST_POOLS: dict[str, Any] = {
    "short_actors": [
        "Dr. Mensah", "Aline", "Bastian", "Dalia", "Ewan", "Fara", "Gideon", "Hilda",
        "Ivor", "Juna", "Kaspar", "Leila", "Maren", "Nolan", "Orla", "Pavel",
        "Quentin", "Rina", "Silas", "Thalia", "Ulrik", "Vera", "Willem", "Xena",
    ],
    "long_actors": [
        "Dr. Papadopoulos-Alvarez",
        "Prof. Christodoulou-Bhattacharya",
        "Eng. Alexandrescu-Fernandez",
        "Capt. Konstantinidis-Mendoza",
        "Inspector Balasubramanian-Keller",
        "Dr. Montemayor-Kowalski",
    ],
    "recipients": [
        "Caleb", "Dina", "Elias", "Farah", "Gael", "Helga", "Vanguard Rail",
        "Aurora Dock", "Summit Works", "Cobalt Transit", "Helios Grid", "Prism Labs",
    ],
    "locations": [
        "Gothenburg", "Strasbourg", "Thessaloniki", "Montpellier", "Antwerp", "Coimbra",
        "Trondheim", "Trieste", "Innsbruck", "Salamanca", "Toulouse", "Tampere",
        "Groningen", "Bologna", "Zaragoza", "Vilnius",
    ],
    "core_groups": [
        {
            "verbs": [
                ["sell", "sold", "selling", "sell", "sold", "selling", "to"],
                ["buy", "bought", "buying", "purchase", "purchased", "purchasing", "from"],
                ["ship", "shipped", "shipping", "dispatch", "dispatched", "dispatching", "to"],
                ["transfer", "transferred", "transferring", "move", "moved", "moving", "to"],
                ["reroute", "rerouted", "rerouting", "divert", "diverted", "diverting", "to"],
            ],
            "objects": [
                ["amber beacon", "amber beacons"],
                ["insulated wire", "insulated wires"],
                ["bronze latch", "bronze latches"],
                ["seamless tube", "seamless tubes"],
                ["reinforced box", "reinforced boxes"],
                ["manual winch", "manual winches"],
                ["wire mesh screen", "wire mesh screens"],
                ["quartz lens", "quartz lenses"],
            ],
        },
        {
            "verbs": [
                ["repair", "repaired", "repairing", "fix", "fixed", "fixing", "for"],
                ["replace", "replaced", "replacing", "swap", "swapped", "swapping", "for"],
                ["calibrate", "calibrated", "calibrating", "calibrate", "calibrated", "calibrating", "for"],
                ["inspect", "inspected", "inspecting", "check", "checked", "checking", "for"],
            ],
            "objects": [
                ["damaged gear", "damaged gears"],
                ["radio antenna", "radio antennas"],
                ["laser caliper", "laser calipers"],
                ["thermal probe", "thermal probes"],
                ["drive coupling", "drive couplings"],
                ["control board", "control boards"],
                ["timing switch", "timing switches"],
            ],
        },
        {
            "verbs": [
                ["approve", "approved", "approving", "authorize", "authorized", "authorizing", "for"],
                ["sign", "signed", "signing", "sign", "signed", "signing", "for"],
                ["audit", "audited", "auditing", "review", "reviewed", "reviewing", "for"],
                ["revoke", "revoked", "revoking", "suspend", "suspended", "suspending", "for"],
            ],
            "objects": [
                ["docking pass", "docking passes"],
                ["cargo ledger", "cargo ledgers"],
                ["transit voucher", "transit vouchers"],
                ["trade charter", "trade charters"],
                ["berth warrant", "berth warrants"],
            ],
        },
    ],
    "core_sub_clauses": [
        ["spot rate", "double", "the spot rate doubled", "the spot rate doubles", "spot rates doubled", "spot rates double"],
        ["harbor pass", "pass", "the harbor pass passed", "the harbor pass passes", "the harbor pass cleared", "the harbor pass clears"],
        ["rubber gasket", "leak", "the rubber gasket leaked", "the rubber gasket leaks", "the rubber gasket leaked", "the rubber gasket leaks"],
        ["winter storm", "start", "the winter storm started", "the winter storm starts", "the winter storm began", "the winter storm begins"],
        ["freight fee", "rise", "the freight fee rose", "the freight fee rises", "the freight fee increased", "the freight fee increases"],
        ["north canal", "freeze", "the north canal froze", "the north canal freezes", "the north canal froze", "the north canal freezes"],
        ["backup fuse", "fail", "the backup fuse failed", "the backup fuse fails", "the backup fuse broke", "the backup fuse breaks"],
        ["east basin", "flood", "the east basin flooded", "the east basin floods", "the east basin flooded", "the east basin floods"],
        ["line current", "drop", "the line current dropped", "the line current drops", "the line current decreased", "the line current decreases"],
        ["site charter", "expire", "the site charter expired", "the site charter expires", "the site charter lapsed", "the site charter lapses"],
    ],
    "hidden_domains": {
        "hidden_lab": {
            "verbs": [
                ["record", "recorded", "recording", "log", "logged", "logging", "for"],
                ["test", "tested", "testing", "assay", "assayed", "assaying", "for"],
                ["filter", "filtered", "filtering", "filter", "filtered", "filtering", "for"],
            ],
            "objects": [
                ["agar broth", "agar broth", "ml", "milliliters", [60, 850]],
                ["assay fluid", "assay fluid", "ml", "milliliters", [40, 700]],
                ["silica powder", "silica powder", "g", "grams", [20, 550]],
                ["glass ampule", "glass ampules", "ml", "milliliters", [15, 300]],
            ],
            "subs": [
                ["oven heat", "exceed", "c", "degrees celsius", [35, 70]],
                ["bath heat", "spike", "c", "degrees celsius", [40, 80]],
                ["acid purity", "drop", "pct", "percent", [80, 96]],
                ["gas trace", "exceed", "ppm", "parts per million", [110, 450]],
            ],
        },
        "hidden_logistics": {
            "verbs": [
                ["deliver", "delivered", "delivering", "deliver", "delivered", "delivering", "to"],
                ["ship", "shipped", "shipping", "dispatch", "dispatched", "dispatching", "to"],
                ["reroute", "rerouted", "rerouting", "divert", "diverted", "diverting", "to"],
            ],
            "objects": [
                ["cured herring", "cured herring", "ton", "metric tons", [25, 180]],
                ["cast tin", "cast tin", "ton", "metric tons", [15, 220]],
                ["pine lumber", "pine lumber", "kg", "kilograms", [350, 3200]],
                ["iron slag", "iron slag", "ton", "metric tons", [30, 290]],
            ],
            "subs": [
                ["gust speed", "exceed", "km", "kilometers", [45, 90]],
                ["deck load", "spike", "bar", "bars", [12, 32]],
                ["bunker fuel", "drop", "pct", "percent", [12, 26]],
                ["fog range", "drop", "m", "meters", [140, 600]],
            ],
        },
        "hidden_policy": {
            "verbs": [
                ["revoke", "revoked", "revoking", "suspend", "suspended", "suspending", "for"],
                ["approve", "approved", "approving", "authorize", "authorized", "authorizing", "for"],
                ["audit", "audited", "auditing", "review", "reviewed", "reviewing", "for"],
            ],
            "objects": [
                ["import quota", "import quotas", None, None, [4, 45]],
                ["field charter", "field charters", None, None, [6, 60]],
                ["mining grant", "mining grants", None, None, [3, 32]],
                ["port exemption", "port exemptions", None, None, [5, 48]],
            ],
            "subs": [
                ["soot share", "exceed", "pct", "percent", [11, 32]],
                ["ash trace", "exceed", "ppm", "parts per million", [60, 280]],
                ["duty share", "drop", "pct", "percent", [8, 24]],
                ["sound blast", "exceed", "bar", "bars", [10, 26]],
            ],
        },
        "hidden_agri": {
            "verbs": [
                ["pump", "pumped", "pumping", "pump", "pumped", "pumping", "for"],
                ["filter", "filtered", "filtering", "filter", "filtered", "filtering", "for"],
                ["deliver", "delivered", "delivering", "deliver", "delivered", "delivering", "to"],
            ],
            "objects": [
                ["well water", "well water", "l", "liters", [250, 2600]],
                ["peat mulch", "peat mulch", "l", "liters", [120, 1300]],
                ["lime dust", "lime dust", "kg", "kilograms", [80, 900]],
                ["mist spray", "mist spray", "l", "liters", [90, 820]],
            ],
            "subs": [
                ["loam moisture", "drop", "pct", "percent", [10, 26]],
                ["storm rain", "exceed", "mm", "millimeters", [35, 115]],
                ["ditch flow", "drop", "l", "liters", [150, 580]],
                ["salt trace", "spike", "ppm", "parts per million", [45, 185]],
            ],
        },
        "hidden_energy": {
            "verbs": [
                ["archive", "archived", "archiving", "store", "stored", "storing", "for"],
                ["transfer", "transferred", "transferring", "move", "moved", "moving", "to"],
                ["deliver", "delivered", "delivering", "deliver", "delivered", "delivering", "to"],
            ],
            "objects": [
                ["sodium cell", "sodium cells", "kg", "kilograms", [60, 750]],
                ["surge load", "surge load", "mw", "megawatts", [12, 155]],
                ["gear oil", "gear oil", "l", "liters", [140, 1200]],
                ["nickel pack", "nickel packs", "kg", "kilograms", [45, 600]],
            ],
            "subs": [
                ["duct pressure", "spike", "kpa", "kilopascals", [85, 235]],
                ["coil heat", "exceed", "c", "degrees celsius", [55, 110]],
                ["peak draw", "exceed", "mw", "megawatts", [120, 440]],
                ["cell charge", "drop", "pct", "percent", [6, 22]],
            ],
        },
    },
}


def _compute_spans_from_facts(facts: dict[str, Any], *, actor_surface: str | None = None) -> dict[str, int]:
    """Compute UTF-8 byte spans for every active slot in a fact record."""
    spans: dict[str, int] = {}
    for s in UNIVERSAL_SLOTS:
        val = facts.get(s)
        if val is None:
            continue
        if s == "actor":
            surf = actor_surface or str(val)
            spans[s] = max(2, len(surf.encode("utf-8")))
        elif s == "negated":
            spans[s] = 7 if val else 2
        elif s == "tense":
            spans[s] = 9 if val == "present" else 4
        elif s == "modality":
            spans[s] = max(2, len(str(val).encode("utf-8"))) if val != "factual" else 2
        else:
            spans[s] = max(2, len(str(val).encode("utf-8")))
    return spans


def _build_plain_facts(facts: dict[str, Any]) -> list[str]:
    plain_facts: list[str] = [
        f"who: {facts['actor']}",
        f"action: {facts['action']}",
        f"negated: {str(facts['negated']).lower()}",
        f"tense: {facts['tense']}",
        f"modality: {facts['modality']}",
        f"quantity: {facts['quantity']}" + (f" {facts['unit']}" if facts.get("unit") else ""),
        f"object: {facts['object']}",
    ]
    if facts.get("recipient"):
        plain_facts.append(f"recipient: {facts['recipient']}")
    if facts.get("location"):
        plain_facts.append(f"location: {facts['location']}")
    if facts.get("time_rel") and facts.get("time_val"):
        plain_facts.append(f"time: {facts['time_rel']} {facts['time_val']}")
    if facts.get("relation") and facts.get("sub_subject") and facts.get("sub_action"):
        clause_str = f"{facts['relation']} {facts['sub_subject']} {facts['sub_action']}"
        if facts.get("sub_value"):
            clause_str += f" {facts['sub_value']}"
        plain_facts.append(f"clause: {clause_str}")
    return plain_facts


# --- Public DEMO naturalistic non-template holdout items (20 items, strictly disjoint from DEV & DEMO_TEST_POOLS) ---
# Active-version private naturalistic items live in gitignored data/private/ and are passed via `--naturalistic`.

_RAW_DEMO_NATURALISTIC: tuple[dict[str, Any], ...] = (
    {
        "sentence": "Coast guard records show Capt. Osei unloaded 140 metric tons of rock salt for Meridian Port in Bergen on March 18 after the harbor crane stalled.",
        "paraphrase": "Following the harbor crane stall, 140 tons of rock salt were unloaded for Meridian Port by Osei in Bergen on March 18.",
        "facts": {
            "actor": "Osei", "action": "unload", "negated": False, "tense": "past", "modality": "factual",
            "quantity": 140, "unit": "ton", "object": "rock salt", "recipient": "Meridian Port", "location": "Bergen",
            "time_rel": "exact", "time_val": "march 18", "relation": "after", "sub_subject": "harbor crane", "sub_action": "stall", "sub_value": None,
        },
    },
    {
        "sentence": "Unless runway visibility drops below 400 meters, chief engineer Novak will not recall 18 radar transponders for Skyway Air in Krakow next Thursday.",
        "paraphrase": "In Krakow next Thursday, Novak won't recall eighteen radar transponders for Skyway Air if runway visibility falls below 400 m.",
        "facts": {
            "actor": "Novak", "action": "recall", "negated": True, "tense": "future", "modality": "factual",
            "quantity": 18, "unit": None, "object": "radar transponder", "recipient": "Skyway Air", "location": "Krakow",
            "time_rel": "next", "time_val": "thursday", "relation": "if", "sub_subject": "runway visibility", "sub_action": "drop", "sub_value": "400 m",
        },
    },
    {
        "sentence": "Three days ago in Rotterdam, Mira Sato had to quarantine 320 liters of raw plasma for Civic Clinic because storage cooling failed.",
        "paraphrase": "Since storage cooling broke, 320 l of raw plasma had to be quarantined by Mira Sato for Civic Clinic in Rotterdam 3 days ago.",
        "facts": {
            "actor": "Mira Sato", "action": "quarantine", "negated": False, "tense": "past", "modality": "must",
            "quantity": 320, "unit": "l", "object": "raw plasma", "recipient": "Civic Clinic", "location": "Rotterdam",
            "time_rel": "ago", "time_val": "3 day", "relation": "because", "sub_subject": "storage cooling", "sub_action": "fail", "sub_value": None,
        },
    },
    {
        "sentence": "Even though river silt exceeded 210 ppm, municipal staff led by Tariq Haddad are not currently draining 950 liters of storm runoff in Malaga this afternoon.",
        "paraphrase": "Tariq Haddad isn't currently draining 950 l of storm runoff in Malaga this afternoon, although river silt surpassed 210 parts per million.",
        "facts": {
            "actor": "Tariq Haddad", "action": "drain", "negated": True, "tense": "present", "modality": "factual",
            "quantity": 950, "unit": "l", "object": "storm runoff", "recipient": None, "location": "Malaga",
            "time_rel": "this", "time_val": "afternoon", "relation": "although", "sub_subject": "river silt", "sub_action": "exceed", "sub_value": "210 ppm",
        },
    },
    {
        "sentence": "In Zurich within 6 days, Ingrid Lindholm plans to allocate 45 megawatts of reserve power to Alpine Rail before winter demand surges.",
        "paraphrase": "Prior to when winter demand surges, Ingrid Lindholm intends to allocate forty-five mw of reserve power to Alpine Rail in Zurich in 6 days.",
        "facts": {
            "actor": "Ingrid Lindholm", "action": "allocate", "negated": False, "tense": "future", "modality": "planned",
            "quantity": 45, "unit": "mw", "object": "reserve power", "recipient": "Alpine Rail", "location": "Zurich",
            "time_rel": "in", "time_val": "6 day", "relation": "before", "sub_subject": "winter demand", "sub_action": "surge", "sub_value": None,
        },
    },
    {
        "sentence": "Dr. Kenzo Watanabe might have sealed 65 glass vials for Pacific Biotech in Kobe last Friday although chamber humidity drifted.",
        "paraphrase": "Even though chamber humidity drifted, sixty-five glass vials may have been sealed by Kenzo Watanabe for Pacific Biotech in Kobe the previous Friday.",
        "facts": {
            "actor": "Kenzo Watanabe", "action": "seal", "negated": False, "tense": "past", "modality": "might",
            "quantity": 65, "unit": None, "object": "glass vial", "recipient": "Pacific Biotech", "location": "Kobe",
            "time_rel": "last", "time_val": "friday", "relation": "although", "sub_subject": "chamber humidity", "sub_action": "drift", "sub_value": None,
        },
    },
    {
        "sentence": "Sixty-two optical relays must not be installed by Lucia Rossi for Metro Grid in Turin on October 9 if substation heat exceeds 58 degrees Celsius.",
        "paraphrase": "Provided that substation heat surpasses 58 c, Lucia Rossi must not install 62 optical relays for Metro Grid in Turin on October 9.",
        "facts": {
            "actor": "Lucia Rossi", "action": "install", "negated": True, "tense": "future", "modality": "must",
            "quantity": 62, "unit": None, "object": "optical relay", "recipient": "Metro Grid", "location": "Turin",
            "time_rel": "exact", "time_val": "october 9", "relation": "if", "sub_subject": "substation heat", "sub_action": "exceed", "sub_value": "58 c",
        },
    },
    {
        "sentence": "This morning in Reykjavik, Sigrid Jonsdottir is currently required to release 840 kilograms of basalt grit after coastal frost started.",
        "paraphrase": "Right after coastal frost began, 840 kg of basalt grit is presently obligated to be released by Sigrid Jonsdottir in Reykjavik this morning.",
        "facts": {
            "actor": "Sigrid Jonsdottir", "action": "release", "negated": False, "tense": "present", "modality": "must",
            "quantity": 840, "unit": "kg", "object": "basalt grit", "recipient": None, "location": "Reykjavik",
            "time_rel": "this", "time_val": "morning", "relation": "after", "sub_subject": "coastal frost", "sub_action": "start", "sub_value": None,
        },
    },
    {
        "sentence": "Five hours ago in Gdansk, Pawel Nowak planned not to issue 29 harbor permits to Baltic Freight because dock wages doubled.",
        "paraphrase": "Since dock wages doubled, Pawel Nowak intended not to issue twenty-nine harbor permits to Baltic Freight in Gdansk 5 hours ago.",
        "facts": {
            "actor": "Pawel Nowak", "action": "issue", "negated": True, "tense": "past", "modality": "planned",
            "quantity": 29, "unit": None, "object": "harbor permit", "recipient": "Baltic Freight", "location": "Gdansk",
            "time_rel": "ago", "time_val": "5 hour", "relation": "because", "sub_subject": "dock wage", "sub_action": "double", "sub_value": None,
        },
    },
    {
        "sentence": "In Marseille this week, Remy Laurent might currently be deploying 14 acoustic buoys for Gulf Survey before tide swells rise.",
        "paraphrase": "Prior to when tide swells increase, Remy Laurent may presently be deploying fourteen acoustic buoys for Gulf Survey in Marseille this week.",
        "facts": {
            "actor": "Remy Laurent", "action": "deploy", "negated": False, "tense": "present", "modality": "might",
            "quantity": 14, "unit": None, "object": "acoustic buoy", "recipient": "Gulf Survey", "location": "Marseille",
            "time_rel": "this", "time_val": "week", "relation": "before", "sub_subject": "tide swell", "sub_action": "rise", "sub_value": None,
        },
    },
    {
        "sentence": "Because brake pressure spiked above 24 bar, Inspector Fatima Diallo had to withdraw 12 commuter coaches from Dakar Rail in Dakar on April 4.",
        "paraphrase": "Twelve commuter coaches had to be withdrawn from Dakar Rail by Fatima Diallo in Dakar on April 4, since brake pressure spiked above 24 bars.",
        "facts": {
            "actor": "Fatima Diallo", "action": "withdraw", "negated": False, "tense": "past", "modality": "must",
            "quantity": 12, "unit": None, "object": "commuter coach", "recipient": "Dakar Rail", "location": "Dakar",
            "time_rel": "exact", "time_val": "april 4", "relation": "because", "sub_subject": "brake pressure", "sub_action": "spike", "sub_value": "24 bar",
        },
    },
    {
        "sentence": "In Brisbane next Monday, Callum Reid might not order 520 grams of cobalt dust from Coral Mining if ore grade drops below 16 percent.",
        "paraphrase": "Provided that ore grade falls below 16 pct, 520 g of cobalt dust may not be ordered from Coral Mining by Callum Reid in Brisbane the following Monday.",
        "facts": {
            "actor": "Callum Reid", "action": "order", "negated": True, "tense": "future", "modality": "might",
            "quantity": 520, "unit": "g", "object": "cobalt dust", "recipient": "Coral Mining", "location": "Brisbane",
            "time_rel": "next", "time_val": "monday", "relation": "if", "sub_subject": "ore grade", "sub_action": "drop", "sub_value": "16 pct",
        },
    },
    {
        "sentence": "In Taipei this quarter, Mei-Ling Chen currently plans to upgrade 34 wafer scanners for Formosa Fab after cleanroom airflow passed.",
        "paraphrase": "Right after cleanroom airflow cleared, Mei-Ling Chen presently intends to upgrade thirty-four wafer scanners for Formosa Fab in Taipei this quarter.",
        "facts": {
            "actor": "Mei-Ling Chen", "action": "upgrade", "negated": False, "tense": "present", "modality": "planned",
            "quantity": 34, "unit": None, "object": "wafer scanner", "recipient": "Formosa Fab", "location": "Taipei",
            "time_rel": "this", "time_val": "quarter", "relation": "after", "sub_subject": "cleanroom airflow", "sub_action": "pass", "sub_value": None,
        },
    },
    {
        "sentence": "Four hundred milliliters of vaccine buffer were not collected by Dr. Sofia Morales for Andes Lab in Quito last Wednesday before the cold truck arrived.",
        "paraphrase": "Prior to when the cold truck reached Quito, Sofia Morales didn't collect 400 ml of vaccine buffer for Andes Lab the previous Wednesday.",
        "facts": {
            "actor": "Sofia Morales", "action": "collect", "negated": True, "tense": "past", "modality": "factual",
            "quantity": 400, "unit": "ml", "object": "vaccine buffer", "recipient": "Andes Lab", "location": "Quito",
            "time_rel": "last", "time_val": "wednesday", "relation": "before", "sub_subject": "cold truck", "sub_action": "arrive", "sub_value": None,
        },
    },
    {
        "sentence": "In Halifax within 9 days, Owen MacLeod must file 23 customs manifests for Atlantic Line although terminal fees rose.",
        "paraphrase": "Even though terminal fees increased, twenty-three customs manifests have to be filed for Atlantic Line by Owen MacLeod in Halifax in 9 days.",
        "facts": {
            "actor": "Owen MacLeod", "action": "file", "negated": False, "tense": "future", "modality": "must",
            "quantity": 23, "unit": None, "object": "customs manifest", "recipient": "Atlantic Line", "location": "Halifax",
            "time_rel": "in", "time_val": "9 day", "relation": "although", "sub_subject": "terminal fee", "sub_action": "rise", "sub_value": None,
        },
    },
    {
        "sentence": "This shift in Nairobi, Grace Wanjiku is currently required not to pump 1,400 liters of bore water because aquifer pressure dropped below 95 kPa.",
        "paraphrase": "Since aquifer pressure fell below 95 kilopascals, 1400 l of bore water is presently obligated not to be pumped by Grace Wanjiku in Nairobi this shift.",
        "facts": {
            "actor": "Grace Wanjiku", "action": "pump", "negated": True, "tense": "present", "modality": "must",
            "quantity": 1400, "unit": "l", "object": "bore water", "recipient": None, "location": "Nairobi",
            "time_rel": "this", "time_val": "shift", "relation": "because", "sub_subject": "aquifer pressure", "sub_action": "drop", "sub_value": "95 kpa",
        },
    },
    {
        "sentence": "Last Tuesday in Sapporo, Daiki Mori might not have repaired 19 snow blowers for Hokkaido Works after main bearings cracked.",
        "paraphrase": "Right after main bearings cracked, nineteen snow blowers may not have been fixed for Hokkaido Works by Daiki Mori in Sapporo the previous Tuesday.",
        "facts": {
            "actor": "Daiki Mori", "action": "repair", "negated": True, "tense": "past", "modality": "might",
            "quantity": 19, "unit": None, "object": "snow blower", "recipient": "Hokkaido Works", "location": "Sapporo",
            "time_rel": "last", "time_val": "tuesday", "relation": "after", "sub_subject": "main bearing", "sub_action": "crack", "sub_value": None,
        },
    },
    {
        "sentence": "On December 12 in Bilbao, Iker Etxebarria will ship 75 metric tons of zinc ore to Cantabria Steel provided that port gusts drop below 55 km.",
        "paraphrase": "If port gusts fall below 55 kilometers, seventy-five tons of zinc ore will be dispatched to Cantabria Steel by Iker Etxebarria in Bilbao on December 12.",
        "facts": {
            "actor": "Iker Etxebarria", "action": "ship", "negated": False, "tense": "future", "modality": "factual",
            "quantity": 75, "unit": "ton", "object": "zinc ore", "recipient": "Cantabria Steel", "location": "Bilbao",
            "time_rel": "exact", "time_val": "december 12", "relation": "if", "sub_subject": "port gust", "sub_action": "drop", "sub_value": "55 km",
        },
    },
    {
        "sentence": "This month in Adelaide, Tessa Byrne might not currently be testing 280 ml of yeast culture for Southern Brew because kiln heat exceeded 48 c.",
        "paraphrase": "Since kiln heat surpassed 48 degrees Celsius, Tessa Byrne may not presently be assaying 280 milliliters of yeast culture for Southern Brew in Adelaide this month.",
        "facts": {
            "actor": "Tessa Byrne", "action": "test", "negated": True, "tense": "present", "modality": "might",
            "quantity": 280, "unit": "ml", "object": "yeast culture", "recipient": "Southern Brew", "location": "Adelaide",
            "time_rel": "this", "time_val": "month", "relation": "because", "sub_subject": "kiln heat", "sub_action": "exceed", "sub_value": "48 c",
        },
    },
    {
        "sentence": "In Brno on November 21, Vaclav Dvorak plans not to approve 11 quarry leases for Moravia Stone before the drainage levy expires.",
        "paraphrase": "Prior to when the drainage levy lapses, Vaclav Dvorak does not intend to authorize eleven quarry leases for Moravia Stone in Brno on November 21.",
        "facts": {
            "actor": "Vaclav Dvorak", "action": "approve", "negated": True, "tense": "future", "modality": "planned",
            "quantity": 11, "unit": None, "object": "quarry lease", "recipient": "Moravia Stone", "location": "Brno",
            "time_rel": "exact", "time_val": "november 21", "relation": "before", "sub_subject": "drainage levy", "sub_action": "expire", "sub_value": None,
        },
    },
)


def _normalize_naturalistic_record(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    """Validate and fill spans/plain_facts on a naturalistic holdout item."""
    sent = str(raw["sentence"]).strip()
    para = str(raw.get("paraphrase") or sent).strip()
    for label, text in (("sentence", sent), ("paraphrase", para)):
        for ch in text:
            if not (0x20 <= ord(ch) <= 0x7E):
                raise ValueError(f"Naturalistic item {idx} {label} contains non-ASCII char U+{ord(ch):04X}")
    facts_in = raw["facts"]
    facts = {k: facts_in.get(k) for k in UNIVERSAL_SLOTS}
    spans = dict(raw.get("spans") or _compute_spans_from_facts(facts))
    plain_facts = list(raw.get("plain_facts") or _build_plain_facts(facts))
    return {
        "id": str(raw.get("id") or f"N{idx + 1:03d}"),
        "stratum": "naturalistic",
        "sentence": sent,
        "paraphrase": para,
        "facts": facts,
        "spans": spans,
        "plain_facts": plain_facts,
    }


DEMO_NATURALISTIC_ITEMS: tuple[dict[str, Any], ...] = tuple(
    _normalize_naturalistic_record(raw, i) for i, raw in enumerate(_RAW_DEMO_NATURALISTIC)
)


def load_test_pools(pools_path: str | Path | None = None) -> dict[str, Any]:
    """Load external private test value pools from JSON, or return the public synthetic demo pools."""
    if pools_path is None:
        return DEMO_TEST_POOLS
    p = Path(pools_path)
    return json.loads(p.read_text(encoding="utf-8"))


def load_naturalistic_items(naturalistic_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load external private naturalistic holdout items from JSON, or return the 20 demo naturalistic items."""
    if naturalistic_path is None:
        return [copy.deepcopy(it) for it in DEMO_NATURALISTIC_ITEMS]
    p = Path(naturalistic_path)
    raw_items = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected a JSON list of naturalistic items in {p}")
    return [_normalize_naturalistic_record(r, i) for i, r in enumerate(raw_items)]


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
PRESENT_PERIODS = (
    "morning", "afternoon", "evening", "week", "month",
    "quarter", "shift", "session", "cycle", "day",
)

_NUM_WORDS_0_19 = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_NUM_WORDS_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_IRREGULAR_PAST_PARTICIPLES: dict[str, str] = {
    "write": "written", "take": "taken", "give": "given", "break": "broken",
    "drive": "driven", "fly": "flown", "freeze": "frozen", "choose": "chosen",
    "draw": "drawn", "show": "shown", "throw": "thrown", "grow": "grown",
    "know": "known", "blow": "blown", "see": "seen", "do": "done", "go": "gone",
    "run": "run", "come": "come", "become": "become", "begin": "begun",
    "drink": "drunk", "ring": "rung", "sing": "sung", "sink": "sunk",
    "shrink": "shrunk", "swim": "swum", "wear": "worn", "tear": "torn",
    "swear": "sworn", "bear": "borne", "speak": "spoken", "steal": "stolen",
    "wake": "woken", "weave": "woven", "ride": "ridden", "rise": "risen",
    "fall": "fallen", "eat": "eaten", "beat": "beaten", "bite": "bitten",
    "hide": "hidden", "forbid": "forbidden", "forgive": "forgiven", "forget": "forgotten",
    "shake": "shaken", "withdraw": "withdrawn", "undertake": "undertaken",
    "overtake": "overtaken", "prove": "proven", "sew": "sewn", "sow": "sown",
}


def _past_participle(v_base: str, v_past: str) -> str:
    return _IRREGULAR_PAST_PARTICIPLES.get(v_base.lower(), v_past)


def _cap_first(s: str) -> str:
    """Capitalize only the first character, preserving internal proper nouns (e.g. 'on January 13' -> 'On January 13')."""
    return s[:1].upper() + s[1:] if s else s


def _number_to_words(n: int) -> str:
    if 0 <= n < 20:
        return _NUM_WORDS_0_19[n]
    if 20 <= n < 100:
        t, r = divmod(n, 10)
        return _NUM_WORDS_TENS[t] if r == 0 else f"{_NUM_WORDS_TENS[t]}-{_NUM_WORDS_0_19[r]}"
    return f"{n:,}"


def _strip_title(name: str) -> str:
    for prefix in ("Dr. ", "Prof. ", "Eng. ", "Capt. ", "Inspector ", "Chief ", "Director "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _format_time_phrase(time_rel: str, time_val_surface: str, paraphrase: bool = False) -> str:
    if time_rel == "last":
        return f"the previous {time_val_surface}" if paraphrase else f"last {time_val_surface}"
    if time_rel == "this":
        return f"this {time_val_surface}"
    if time_rel == "next":
        return f"the following {time_val_surface}" if paraphrase else f"next {time_val_surface}"
    if time_rel == "ago":
        if paraphrase:
            parts = time_val_surface.split()
            if parts and parts[0].isdigit():
                return f"{_number_to_words(int(parts[0]))} {' '.join(parts[1:])} ago"
        return f"{time_val_surface} ago"
    if time_rel == "in":
        if paraphrase:
            parts = time_val_surface.split()
            if parts and parts[0].isdigit():
                return f"within {_number_to_words(int(parts[0]))} {' '.join(parts[1:])}"
        return f"in {time_val_surface}"
    return f"on {time_val_surface}"


def _format_verb_phrase(
    tense: str,
    modality: str,
    negated: bool,
    v_base: str,
    v_past: str,
    v_ing: str,
    paraphrase: bool = False,
) -> str:
    """Render grammatically natural active verb phrases across all (tense, modality, negated) combinations."""
    v_pp = _past_participle(v_base, v_past)

    if tense == "past":
        if modality == "factual":
            if negated:
                return f"didn't {v_base}" if paraphrase else f"did not {v_base}"
            return v_past
        if modality == "must":
            if negated:
                return f"was obliged not to {v_base}" if paraphrase else f"was required not to {v_base}"
            return f"was obliged to {v_base}" if paraphrase else f"had to {v_base}"
        if modality == "might":
            if negated:
                return f"may not have {v_pp}" if paraphrase else f"might not have {v_pp}"
            return f"may have {v_pp}" if paraphrase else f"might have {v_pp}"
        # planned
        if negated:
            return f"intended not to {v_base}" if paraphrase else f"planned not to {v_base}"
        return f"intended to {v_base}" if paraphrase else f"planned to {v_base}"

    if tense == "present":
        if modality == "factual":
            if negated:
                return f"isn't currently {v_ing}" if paraphrase else f"is not currently {v_ing}"
            return f"is presently {v_ing}" if paraphrase else f"is currently {v_ing}"
        if modality == "must":
            if negated:
                return f"is presently obligated not to {v_base}" if paraphrase else f"is currently required not to {v_base}"
            return f"is presently obligated to {v_base}" if paraphrase else f"is currently required to {v_base}"
        if modality == "might":
            if negated:
                return f"may not presently be {v_ing}" if paraphrase else f"might not currently be {v_ing}"
            return f"may presently be {v_ing}" if paraphrase else f"might currently be {v_ing}"
        # planned
        if negated:
            return f"presently intends not to {v_base}" if paraphrase else f"currently plans not to {v_base}"
        return f"presently intends to {v_base}" if paraphrase else f"currently plans to {v_base}"

    # future
    if modality == "factual":
        if negated:
            return f"won't {v_base}" if paraphrase else f"will not {v_base}"
        return f"will {v_base}"
    if modality == "must":
        if negated:
            return f"must not {v_base}"
        return f"has to {v_base}" if paraphrase else f"must {v_base}"
    if modality == "might":
        if negated:
            return f"may not {v_base}" if paraphrase else f"might not {v_base}"
        return f"may {v_base}" if paraphrase else f"might {v_base}"
    if negated:
        return f"does not intend to {v_base}" if paraphrase else f"plans not to {v_base}"
    return f"intends to {v_base}" if paraphrase else f"plans to {v_base}"


def _format_passive_verb_phrase(
    tense: str,
    modality: str,
    negated: bool,
    v_base: str,
    v_past: str,
    *,
    is_singular_subject: bool,
    paraphrase: bool = False,
) -> str | None:
    """Render natural passive verb phrases when unambiguous; return None to fall back to active voice."""
    if modality == "planned":
        return None
    if tense == "present" and modality == "might":
        return None

    v_pp = _past_participle(v_base, v_past)
    be_past = "was" if is_singular_subject else "were"
    be_pres = "is" if is_singular_subject else "are"
    have_pres = "has" if is_singular_subject else "have"

    if tense == "past":
        if modality == "factual":
            return f"{be_past} not {v_pp}" if negated else f"{be_past} {v_pp}"
        if modality == "must":
            if negated:
                return f"{be_past} obliged not to be {v_pp}" if paraphrase else f"{be_past} required not to be {v_pp}"
            return f"{be_past} obliged to be {v_pp}" if paraphrase else f"had to be {v_pp}"
        # might
        if negated:
            return f"may not have been {v_pp}" if paraphrase else f"might not have been {v_pp}"
        return f"may have been {v_pp}" if paraphrase else f"might have been {v_pp}"

    if tense == "present":
        if modality == "factual":
            adv = "presently" if paraphrase else "currently"
            return f"{be_pres} not {adv} being {v_pp}" if negated else f"{be_pres} {adv} being {v_pp}"
        # must
        if negated:
            return f"{be_pres} presently obligated not to be {v_pp}" if paraphrase else f"{be_pres} currently required not to be {v_pp}"
        return f"{be_pres} presently obligated to be {v_pp}" if paraphrase else f"{be_pres} currently required to be {v_pp}"

    # future
    if modality == "factual":
        if negated:
            return f"won't be {v_pp}" if paraphrase else f"will not be {v_pp}"
        return f"will be {v_pp}"
    if modality == "must":
        if negated:
            return f"must not be {v_pp}"
        return f"{have_pres} to be {v_pp}" if paraphrase else f"must be {v_pp}"
    # might
    if negated:
        return f"may not be {v_pp}" if paraphrase else f"might not be {v_pp}"
    return f"may be {v_pp}" if paraphrase else f"might be {v_pp}"


def _format_relation(relation: str, paraphrase: bool = False) -> str:
    if not paraphrase:
        return relation
    return {
        "because": "since",
        "if": "provided that",
        "although": "even though",
        "before": "prior to when",
        "after": "right after",
    }.get(relation, relation)


def _use_present_sub_clause(tense: str, relation: str) -> bool:
    """Choose grammatically natural subordinate-clause tense (past vs present)."""
    if tense == "future" and relation in ("if", "before", "after"):
        return True
    if tense == "present" and relation == "before":
        return True
    return False


NUM_SENTENCE_TEMPLATES = 18


def _render_rich_sentence(
    *,
    actor_surface: str,
    vp: str,
    qty_surface: str,
    obj_surface: str,
    recip_surface: str | None,
    recip_prep: str,
    loc_surface: str | None,
    time_surface: str,
    rel_surface: str,
    sub_surface: str,
    template_idx: int,
    passive_vp: str | None = None,
) -> str:
    """Render natural English sentences across 18 diverse templates:
    (a) zero-boilerplate direct active, (b) low-boilerplate journalistic/technical,
    (c) unambiguous passive-voice constructions, and (d) clause-initial vs clause-final framing.

    Every template keeps `{time_surface}` as a standalone temporal adverbial (never preceded by
    a preposition like 'for'/'on'/'at') so all 6 `time_rel` forms are 100% grammatical.
    """
    recip_clause = f" {recip_prep} {recip_surface}" if recip_surface else ""
    loc_clause = f" in {loc_surface}" if loc_surface else ""
    obj_part = f"{qty_surface} {obj_surface}"
    obj_part_cap = _cap_first(obj_part)
    time_cap = _cap_first(time_surface)
    rel_cap = _cap_first(rel_surface)

    # Passive fallbacks (when passive_vp is None, e.g. planned modality or present+might)
    # use clean zero-boilerplate active templates so every index stays natural and distinct.
    p0 = (
        f"{obj_part_cap} {passive_vp} by {actor_surface}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}."
        if passive_vp
        else f"{actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}."
    )
    p1 = (
        f"{rel_cap} {sub_surface}, {obj_part} {passive_vp} by {actor_surface}{recip_clause}{loc_clause} {time_surface}."
        if passive_vp
        else f"{rel_cap} {sub_surface}, {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}."
    )
    p2 = (
        f"{time_cap}, {obj_part} {passive_vp} by {actor_surface}{recip_clause}{loc_clause}, {rel_surface} {sub_surface}."
        if passive_vp
        else f"{time_cap}, {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause}, {rel_surface} {sub_surface}."
    )
    p3 = (
        f"Site records show {obj_part} {passive_vp} by {actor_surface}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}."
        if passive_vp
        else f"Site records show {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}."
    )

    templates = [
        # (a) Zero-boilerplate direct sentences (4)
        f"{actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"{time_cap}, {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause}, {rel_surface} {sub_surface}.",
        f"{rel_cap} {sub_surface}, {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}.",
        (
            f"In {loc_surface}, {actor_surface} {vp} {obj_part}{recip_clause} {time_surface}, {rel_surface} {sub_surface}."
            if loc_surface
            else f"{time_cap}, {actor_surface} {vp} the {obj_part}{recip_clause}, {rel_surface} {sub_surface}."
        ),
        # (b) Low-boilerplate journalistic / technical sentences (6)
        f"Operations confirmed {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        (
            f"On record in {loc_surface}, {actor_surface} {vp} {obj_part}{recip_clause} {time_surface}, {rel_surface} {sub_surface}."
            if loc_surface
            else f"On record, {actor_surface} {vp} {obj_part}{recip_clause} {time_surface}, {rel_surface} {sub_surface}."
        ),
        f"Local dispatches state {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"{rel_cap} {sub_surface}, site logs show {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}.",
        f"{time_cap}{loc_clause}, {actor_surface} {vp} a total of {obj_part}{recip_clause}, {rel_surface} {sub_surface}.",
        f"Status update: {actor_surface} {vp} {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        # (c) Passive-voice constructions with unambiguous `by {actor}` (4)
        p0,
        p1,
        p2,
        p3,
        # (d) Classic framing + clause-initial / clause-final subordinate variety (4)
        f"According to the operations log, {actor_surface} {vp} the {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"In the regional report, {actor_surface} {vp} a total of {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"Field records confirm that {actor_surface} {vp} exactly {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"As noted in the dispatch summary, {actor_surface} {vp} all {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
    ]
    return " ".join(templates[template_idx % len(templates)].split())


def _build_item(
    rng: random.Random,
    *,
    item_id: str,
    stratum: str,
    tense: str,
    negated: bool,
    modality: str,
    relation: str,
    use_long_actor: bool,
    is_dev: bool,
    template_idx: int,
    test_pools: dict[str, Any] | None = None,
) -> dict[str, Any]:
    use_pres_sub = _use_present_sub_clause(tense, relation)
    pools = test_pools if test_pools is not None else DEMO_TEST_POOLS

    if is_dev:
        actor_surface = rng.choice(DEV_ACTORS)
        recipient = rng.choice(DEV_RECIPIENTS) if rng.random() < 0.70 else None
        location = rng.choice(DEV_LOCATIONS)
        grp = rng.choice(DEV_SEMANTIC_GROUPS)
        v_base, v_past, v_ing, v_pbase, v_ppast, v_ping, recip_prep = rng.choice(grp["verbs"])
        obj_sing, obj_plur = rng.choice(grp["objects"])
        qty = rng.randint(4, 280)
        unit_canon = unit_surface = unit_para = None
        sub_subj, sub_act, s_past, s_pres, p_past, p_pres = rng.choice(DEV_SUB_CLAUSES)
        sub_surf = s_pres if use_pres_sub else s_past
        sub_para_surf = p_pres if use_pres_sub else p_past
        sub_val_canon = None
        sub_val_bytes = 0
    elif stratum == "core":
        actor_surface = rng.choice(pools["long_actors"] if use_long_actor else pools["short_actors"])
        recipient = rng.choice(pools["recipients"]) if rng.random() < 0.70 else None
        location = rng.choice(pools["locations"])
        grp = rng.choice(pools["core_groups"])
        v_base, v_past, v_ing, v_pbase, v_ppast, v_ping, recip_prep = rng.choice(grp["verbs"])
        obj_sing, obj_plur = rng.choice(grp["objects"])
        qty = rng.randint(4, 480)
        unit_canon = unit_surface = unit_para = None
        sub_subj, sub_act, s_past, s_pres, p_past, p_pres = rng.choice(pools["core_sub_clauses"])
        sub_surf = s_pres if use_pres_sub else s_past
        sub_para_surf = p_pres if use_pres_sub else p_past
        sub_val_canon = None
        sub_val_bytes = 0
    else:
        dom = pools["hidden_domains"][stratum]
        actor_surface = rng.choice(pools["long_actors"] if use_long_actor else pools["short_actors"])
        recipient = rng.choice(pools["recipients"]) if rng.random() < 0.60 else None
        location = rng.choice(pools["locations"]) if (recipient is None or rng.random() < 0.80) else None
        v_base, v_past, v_ing, v_pbase, v_ppast, v_ping, recip_prep = rng.choice(dom["verbs"])
        obj_sing, obj_plur, unit_canon, unit_para, (qmin, qmax) = rng.choice(dom["objects"])
        qty = rng.randint(qmin, qmax)
        unit_surface = unit_canon if unit_canon != "ton" else "tons"
        sub_subj, sub_act, sub_u, sub_u_para, (smin, smax) = rng.choice(dom["subs"])
        sval = rng.randint(smin, smax)
        sub_val_canon = f"{sval} {sub_u}"
        sub_val_bytes = len(sub_val_canon.encode("utf-8"))
        if sub_act == "exceed":
            sub_surf = f"the {sub_subj} exceeds {sval} {sub_u}" if use_pres_sub else f"the {sub_subj} exceeded {sval} {sub_u}"
            sub_para_surf = f"the {sub_subj} surpasses {sval} {sub_u_para}" if use_pres_sub else f"the {sub_subj} surpassed {sval} {sub_u_para}"
        elif sub_act == "spike":
            sub_surf = f"the {sub_subj} spikes above {sval} {sub_u}" if use_pres_sub else f"the {sub_subj} spiked above {sval} {sub_u}"
            sub_para_surf = f"the {sub_subj} spikes above {sval} {sub_u_para}" if use_pres_sub else f"the {sub_subj} spiked above {sval} {sub_u_para}"
        else:
            sub_surf = f"the {sub_subj} drops below {sval} {sub_u}" if use_pres_sub else f"the {sub_subj} dropped below {sval} {sub_u}"
            sub_para_surf = f"the {sub_subj} falls below {sval} {sub_u_para}" if use_pres_sub else f"the {sub_subj} fell below {sval} {sub_u_para}"

    if tense == "past":
        time_rel = rng.choice(["last", "ago", "exact"])
        if time_rel == "last":
            day = rng.choice(WEEKDAYS)
            time_val_canon, time_val_surf = day.lower(), day
        elif time_rel == "ago":
            n_units = rng.randint(2, 9)
            u_word = rng.choice(["days", "hours"])
            time_val_canon, time_val_surf = f"{n_units} {u_word[:-1]}", f"{n_units} {u_word}"
        else:
            mon = rng.choice(MONTHS[:6])
            dom_day = rng.randint(2, 27)
            time_val_canon, time_val_surf = f"{mon.lower()} {dom_day}", f"{mon} {dom_day}"
    elif tense == "present":
        time_rel = "this"
        period = rng.choice(PRESENT_PERIODS)
        time_val_canon = time_val_surf = period
    else:
        time_rel = rng.choice(["next", "in", "exact"])
        if time_rel == "next":
            day = rng.choice(WEEKDAYS)
            time_val_canon, time_val_surf = day.lower(), day
        elif time_rel == "in":
            n_units = rng.randint(2, 12)
            time_val_canon, time_val_surf = f"{n_units} day", f"{n_units} days"
        else:
            mon = rng.choice(MONTHS[6:])
            dom_day = rng.randint(2, 27)
            time_val_canon, time_val_surf = f"{mon.lower()} {dom_day}", f"{mon} {dom_day}"

    qty_surf = f"{qty:,}" if qty >= 1000 else str(qty)
    qty_para = _number_to_words(qty) if qty < 100 else str(qty)
    obj_surf = f"{unit_surface} of {obj_plur}" if unit_canon else obj_plur
    obj_para = f"{unit_para} of {obj_plur}" if unit_canon else obj_plur
    is_singular_passive_subj = unit_canon is not None

    vp = _format_verb_phrase(tense, modality, negated, v_base, v_past, v_ing, paraphrase=False)
    vp_para = _format_verb_phrase(tense, modality, negated, v_pbase, v_ppast, v_ping, paraphrase=True)
    passive_vp = _format_passive_verb_phrase(
        tense, modality, negated, v_base, v_past, is_singular_subject=is_singular_passive_subj, paraphrase=False
    )
    passive_vp_para = _format_passive_verb_phrase(
        tense, modality, negated, v_pbase, v_ppast, is_singular_subject=is_singular_passive_subj, paraphrase=True
    )
    time_surf = _format_time_phrase(time_rel, time_val_surf, paraphrase=False)
    time_para = _format_time_phrase(time_rel, time_val_surf, paraphrase=True)
    rel_para = _format_relation(relation, paraphrase=True)

    sentence = _render_rich_sentence(
        actor_surface=actor_surface,
        vp=vp,
        qty_surface=qty_surf,
        obj_surface=obj_surf,
        recip_surface=recipient,
        recip_prep=recip_prep,
        loc_surface=location,
        time_surface=time_surf,
        rel_surface=relation,
        sub_surface=sub_surf,
        template_idx=template_idx,
        passive_vp=passive_vp,
    )
    paraphrase = _render_rich_sentence(
        actor_surface=_strip_title(actor_surface),
        vp=vp_para,
        qty_surface=qty_para,
        obj_surface=obj_para,
        recip_surface=recipient,
        recip_prep=recip_prep,
        loc_surface=location,
        time_surface=time_para,
        rel_surface=rel_para,
        sub_surface=sub_para_surf,
        template_idx=template_idx + 5,
        passive_vp=passive_vp_para,
    )

    facts: dict[str, Any] = {
        "actor": _strip_title(actor_surface),
        "action": v_base,
        "negated": negated,
        "tense": tense,
        "modality": modality,
        "quantity": qty,
        "unit": unit_canon,
        "object": obj_sing,
        "recipient": recipient,
        "location": location,
        "time_rel": time_rel,
        "time_val": time_val_canon,
        "relation": relation,
        "sub_subject": sub_subj,
        "sub_action": sub_act,
        "sub_value": sub_val_canon,
    }

    spans: dict[str, int] = {
        "actor": len(actor_surface.encode("utf-8")),
        "action": max(2, len(v_base.encode("utf-8"))),
        "negated": 7 if negated else 2,
        "tense": 4 if tense != "present" else 9,
        "modality": max(2, len(modality.encode("utf-8"))) if modality != "factual" else 2,
        "quantity": max(2, len(qty_surf.encode("utf-8"))),
        "object": len(obj_plur.encode("utf-8")),
        "time_rel": max(2, len(time_rel.encode("utf-8"))),
        "time_val": len(time_val_surf.encode("utf-8")),
        "relation": len(relation.encode("utf-8")),
        "sub_subject": len(sub_subj.encode("utf-8")),
        "sub_action": max(2, len(sub_act.encode("utf-8"))),
    }
    if unit_canon is not None:
        spans["unit"] = max(2, len((unit_surface or unit_canon).encode("utf-8")))
    if recipient is not None:
        spans["recipient"] = len(recipient.encode("utf-8"))
    if location is not None:
        spans["location"] = len(location.encode("utf-8"))
    if sub_val_canon is not None:
        spans["sub_value"] = max(2, sub_val_bytes)

    plain_facts = _build_plain_facts(facts)

    return {
        "id": item_id,
        "stratum": stratum,
        "sentence": sentence,
        "paraphrase": paraphrase,
        "facts": facts,
        "spans": spans,
        "plain_facts": plain_facts,
    }


def _balanced_schedule(n: int, rng: random.Random) -> list[tuple[str, bool, str, str]]:
    """Create balanced (tense, negated, modality, relation) tuples with decoupled tense & modality.

    - `tense`: balanced 1/3 each of (past, present, future)
    - `negated`: balanced 1/2 each of (True, False)
    - `modality`: balanced 1/4 each of (factual, must, might, planned), independently stratified per tense
    - `relation`: balanced 1/5 each of (because, if, although, before, after), with `if` on future items
    """
    tenses = ["past", "present", "future"]
    modalities = ["factual", "must", "might", "planned"]
    non_if_rels = ["because", "although", "before", "after"]

    tense_list = [tenses[i % 3] for i in range(n)]
    neg_list = [bool(i % 2) for i in range(n)]
    rng.shuffle(tense_list)
    rng.shuffle(neg_list)

    # Decouple modality from tense: stratify all 4 modalities across each tense bucket.
    mod_by_pos: list[str] = [""] * n
    mod_offset = 0
    for t in tenses:
        positions = [i for i, tv in enumerate(tense_list) if tv == t]
        rng.shuffle(positions)
        for k, pos in enumerate(positions):
            mod_by_pos[pos] = modalities[(k + mod_offset) % len(modalities)]
        mod_offset = (mod_offset + len(positions)) % len(modalities)

    # Assign `if` exclusively to future items (natural English conditionals) while balancing all 5 relations.
    n_if_target = n // 5
    fut_positions = [i for i, t in enumerate(tense_list) if t == "future"]
    rng.shuffle(fut_positions)
    if_positions = set(fut_positions[: min(n_if_target, len(fut_positions))])

    other_count = n - len(if_positions)
    other_rels = [non_if_rels[i % len(non_if_rels)] for i in range(other_count)]
    rng.shuffle(other_rels)

    schedule: list[tuple[str, bool, str, str]] = []
    other_idx = 0
    for pos, (t, neg) in enumerate(zip(tense_list, neg_list)):
        mod = mod_by_pos[pos]
        if pos in if_positions:
            rel = "if"
        else:
            rel = other_rels[other_idx]
            other_idx += 1
        schedule.append((t, neg, mod, rel))
    return schedule


def _select_stratified_anchors(
    items: Sequence[dict[str, Any]],
    anchor_count: int,
    rng: random.Random,
) -> set[str]:
    """Deterministically select `anchor_count` item IDs stratified across strata."""
    if anchor_count <= 0 or not items:
        return set()
    target = min(anchor_count, len(items))
    by_stratum: dict[str, list[str]] = {}
    for it in items:
        by_stratum.setdefault(it["stratum"], []).append(it["id"])
    strata = sorted(by_stratum.keys())
    for st in strata:
        rng.shuffle(by_stratum[st])

    selected: set[str] = set()
    # Proportional allocation with round-robin remainder
    total = len(items)
    for st in strata:
        share = int(round(target * len(by_stratum[st]) / total))
        for iid in by_stratum[st][:share]:
            if len(selected) < target:
                selected.add(iid)
    # Fill any remainder round-robin across strata
    idx = 0
    while len(selected) < target:
        st = strata[idx % len(strata)]
        candidates = [iid for iid in by_stratum[st] if iid not in selected]
        if candidates:
            selected.add(candidates[0])
        idx += 1
        if idx > total * 2:
            break
    return selected


def generate_dev_items(count: int = DEFAULT_DEV_COUNT, seed: int = 202601) -> list[dict[str, Any]]:
    """Generate the public dev split (core domains only, disjoint value pools)."""
    rng = random.Random(seed)
    sched = _balanced_schedule(count, rng)
    return [
        _build_item(
            rng,
            item_id=f"D{idx + 1:02d}",
            stratum="core",
            tense=tense,
            negated=negated,
            modality=modality,
            relation=relation,
            use_long_actor=False,
            is_dev=True,
            template_idx=idx,
        )
        for idx, (tense, negated, modality, relation) in enumerate(sched)
    ]


def generate_test_items(
    count: int = DEFAULT_TEST_COUNT,
    seed: int = 994217,
    hidden_ratio: float = DEFAULT_HIDDEN_RATIO,
    *,
    pools_path: str | Path | None = None,
    hidden_count: int | None = None,
    naturalistic_count: int = 0,
    naturalistic_path: str | Path | None = None,
    anchor_count: int = 0,
) -> list[dict[str, Any]]:
    """Generate a test split (core + 5 hidden domains + optional naturalistic holdout + anchor metadata).

    Examples:
      - v0.1.0 pilot: `count=60, hidden_ratio=1/3, naturalistic_count=0` -> 40 core + 20 hidden.
      - v1.0.0 full:  `count=120, hidden_count=40, naturalistic_count=20, anchor_count=30`
                      -> 60 core + 40 hidden (8/domain across 5 domains) + 20 naturalistic, with 30 anchors.
    """
    if naturalistic_count < 0 or naturalistic_count > count:
        raise ValueError(f"naturalistic_count ({naturalistic_count}) must be between 0 and count ({count}).")

    pools = load_test_pools(pools_path)
    rng = random.Random(seed)

    n_synth = count - naturalistic_count
    if hidden_count is not None:
        if hidden_count < 0 or hidden_count > n_synth:
            raise ValueError(f"hidden_count ({hidden_count}) must be between 0 and synthetic count ({n_synth}).")
        n_hidden = hidden_count
    else:
        n_hidden = int(round(n_synth * hidden_ratio))
    n_core = n_synth - n_hidden

    hidden_names = list(pools["hidden_domains"].keys())
    strata = ["core"] * n_core + [hidden_names[i % len(hidden_names)] for i in range(n_hidden)]
    rng.shuffle(strata)

    sched = _balanced_schedule(n_synth, rng)
    long_flags = [i < max(1, n_synth // 5) for i in range(n_synth)] if n_synth > 0 else []
    rng.shuffle(long_flags)

    items: list[dict[str, Any]] = [
        _build_item(
            rng,
            item_id=f"T{idx + 1:03d}",
            stratum=stratum,
            tense=tense,
            negated=negated,
            modality=modality,
            relation=relation,
            use_long_actor=is_long,
            is_dev=False,
            template_idx=idx,
            test_pools=pools,
        )
        for idx, (stratum, (tense, negated, modality, relation), is_long) in enumerate(zip(strata, sched, long_flags))
    ]

    if naturalistic_count > 0:
        nat_pool = load_naturalistic_items(naturalistic_path)
        if len(nat_pool) < naturalistic_count:
            raise ValueError(
                f"Requested naturalistic_count={naturalistic_count}, but only {len(nat_pool)} items available."
            )
        nat_selected = nat_pool[:naturalistic_count]
        for offset, nat_it in enumerate(nat_selected):
            nat_copy = copy.deepcopy(nat_it)
            nat_copy["id"] = f"T{n_synth + offset + 1:03d}"
            nat_copy["stratum"] = "naturalistic"
            items.append(nat_copy)

    if anchor_count > 0:
        anchor_set = _select_stratified_anchors(items, anchor_count, rng)
        for it in items:
            it["is_anchor"] = it["id"] in anchor_set

    return items


def compute_dataset_sha256(items: list[dict[str, Any]]) -> str:
    """Canonical SHA-256 commitment hash over a dataset list."""
    canonical = json.dumps(items, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_commitment_record(
    test_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    *,
    version: str = BENCHMARK_VERSION,
    panel_manifest: list[dict[str, Any]] | None = None,
    anchor_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a public, leak-free pre-run SHA-256 commitment record (safe to commit to GitHub)."""
    strata_counts: dict[str, int] = {}
    neg_counts = {"true": 0, "false": 0}
    tense_counts: dict[str, int] = {}
    mod_counts: dict[str, int] = {}
    rel_counts: dict[str, int] = {}
    for it in test_items:
        strata_counts[it["stratum"]] = strata_counts.get(it["stratum"], 0) + 1
        neg_counts["true" if it["facts"]["negated"] else "false"] += 1
        t = it["facts"]["tense"]
        tense_counts[t] = tense_counts.get(t, 0) + 1
        m = it["facts"]["modality"]
        mod_counts[m] = mod_counts.get(m, 0) + 1
        r = it["facts"].get("relation")
        if r is not None:
            rel_counts[r] = rel_counts.get(r, 0) + 1

    mean_bytes = sum(len(it["sentence"].encode("utf-8")) for it in test_items) / max(1, len(test_items))

    resolved_anchor_ids = (
        sorted(set(anchor_ids))
        if anchor_ids is not None
        else sorted(it["id"] for it in test_items if it.get("is_anchor"))
    )
    anchor_items = [it for it in test_items if it["id"] in set(resolved_anchor_ids)]

    record: dict[str, Any] = {
        "schema": "codebook-relay-commitment/1",
        "version": version,
        "test_count": len(test_items),
        "dev_count": len(dev_items),
        "test_sha256": compute_dataset_sha256(test_items),
        "dev_sha256": compute_dataset_sha256(dev_items),
        "mean_english_bytes": round(mean_bytes, 2),
        "strata_counts": dict(sorted(strata_counts.items())),
        "prior_balance": {
            "negated": neg_counts,
            "tense": dict(sorted(tense_counts.items())),
            "modality": dict(sorted(mod_counts.items())),
            "relation": dict(sorted(rel_counts.items())),
        },
        "anchor_count": len(resolved_anchor_ids),
        "anchor_ids": resolved_anchor_ids,
        "anchor_sha256": compute_dataset_sha256(anchor_items) if anchor_items else None,
        "decoder_panel": panel_manifest or [],
    }
    return record

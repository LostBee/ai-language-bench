"""Seeded synthetic fact-bundle generator with balanced priors, natural grammar, hidden domains, and paraphrases."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from . import BENCHMARK_VERSION
from .config import DEFAULT_DEV_COUNT, DEFAULT_HIDDEN_RATIO, DEFAULT_TEST_COUNT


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


def load_test_pools(pools_path: str | Path | None = None) -> dict[str, Any]:
    """Load external private test value pools from JSON, or return the public synthetic demo pools."""
    if pools_path is None:
        return DEMO_TEST_POOLS
    p = Path(pools_path)
    return json.loads(p.read_text(encoding="utf-8"))

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November")

_NUM_WORDS_0_19 = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_NUM_WORDS_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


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
    if tense == "past":
        if negated:
            return f"didn't {v_base}" if paraphrase else f"did not {v_base}"
        return v_past
    if tense == "present":
        if negated:
            return f"isn't currently {v_ing}" if paraphrase else f"is not currently {v_ing}"
        return f"is currently {v_ing}"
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
) -> str:
    """Render natural 24-40 word English sentences with compressible framing and clean connectors."""
    recip_clause = f" {recip_prep} {recip_surface}" if recip_surface else ""
    loc_clause = f" in {loc_surface}" if loc_surface else ""
    obj_part = f"{qty_surface} {obj_surface}"

    templates = [
        f"According to the operations log, {actor_surface} {vp} the {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        f"In the regional report for {time_surface}{loc_clause}, {actor_surface} {vp} a total of {obj_part}{recip_clause}, {rel_surface} {sub_surface}.",
        f"{rel_surface.capitalize()} {sub_surface}, {actor_surface} {vp} the {obj_part}{recip_clause}{loc_clause} {time_surface}.",
        f"Field records confirm that {actor_surface} {vp} exactly {obj_part}{recip_clause}{loc_clause} {time_surface}, {rel_surface} {sub_surface}.",
        (
            f"At the facility{loc_clause}, {actor_surface} {vp} {obj_part}{recip_clause} {time_surface}, {rel_surface} {sub_surface}."
            if loc_surface
            else f"At the regional depot, {actor_surface} {vp} {obj_part}{recip_clause} {time_surface}, {rel_surface} {sub_surface}."
        ),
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
        sub_val_bytes = len(sub_val_canon)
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
        period = rng.choice(["morning", "afternoon", "week"])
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

    vp = _format_verb_phrase(tense, modality, negated, v_base, v_past, v_ing, paraphrase=False)
    vp_para = _format_verb_phrase(tense, modality, negated, v_pbase, v_ppast, v_ping, paraphrase=True)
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
        template_idx=template_idx + 2,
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
        "actor": len(actor_surface),
        "action": max(2, len(v_base)),
        "negated": 7 if negated else 2,
        "tense": 4 if tense != "present" else 9,
        "modality": max(2, len(modality)) if modality != "factual" else 2,
        "quantity": max(2, len(qty_surf)),
        "object": len(obj_plur),
        "time_rel": max(2, len(time_rel)),
        "time_val": len(time_val_surf),
        "relation": len(relation),
        "sub_subject": len(sub_subj),
        "sub_action": max(2, len(sub_act)),
    }
    if unit_canon is not None:
        spans["unit"] = max(2, len(unit_surface or unit_canon))
    if recipient is not None:
        spans["recipient"] = len(recipient)
    if location is not None:
        spans["location"] = len(location)
    if sub_val_canon is not None:
        spans["sub_value"] = max(2, sub_val_bytes)

    plain_facts: list[str] = [
        f"who: {facts['actor']}",
        f"action: {facts['action']}",
        f"negated: {str(facts['negated']).lower()}",
        f"tense: {facts['tense']}",
        f"modality: {facts['modality']}",
        f"quantity: {facts['quantity']}" + (f" {facts['unit']}" if facts["unit"] else ""),
        f"object: {facts['object']}",
    ]
    if facts["recipient"]:
        plain_facts.append(f"recipient: {facts['recipient']}")
    if facts["location"]:
        plain_facts.append(f"location: {facts['location']}")
    plain_facts.append(f"time: {facts['time_rel']} {facts['time_val']}")
    clause_str = f"{facts['relation']} {facts['sub_subject']} {facts['sub_action']}"
    if facts["sub_value"]:
        clause_str += f" {facts['sub_value']}"
    plain_facts.append(f"clause: {clause_str}")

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
    """Create balanced (tense, negated, modality, relation) tuples with natural grammar pairing."""
    tenses = ["past", "present", "future"]
    future_mods = ["must", "might", "planned"]
    non_if_rels = ["because", "although", "before", "after"]

    tense_list = [tenses[i % 3] for i in range(n)]
    neg_list = [bool(i % 2) for i in range(n)]
    rng.shuffle(tense_list)
    rng.shuffle(neg_list)

    # Assign `if` exclusively to future items (natural English conditionals) while balancing all 5 relations!
    n_if_target = n // 5
    fut_positions = [i for i, t in enumerate(tense_list) if t == "future"]
    rng.shuffle(fut_positions)
    if_positions = set(fut_positions[: min(n_if_target, len(fut_positions))])

    other_count = n - len(if_positions)
    other_rels = [non_if_rels[i % len(non_if_rels)] for i in range(other_count)]
    rng.shuffle(other_rels)

    schedule: list[tuple[str, bool, str, str]] = []
    fut_idx = 0
    other_idx = 0
    for pos, (t, neg) in enumerate(zip(tense_list, neg_list)):
        if t == "future":
            mod = future_mods[fut_idx % len(future_mods)]
            fut_idx += 1
        else:
            mod = "factual"
        if pos in if_positions:
            rel = "if"
        else:
            rel = other_rels[other_idx]
            other_idx += 1
        schedule.append((t, neg, mod, rel))
    return schedule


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
) -> list[dict[str, Any]]:
    """Generate a test split (core + 5 hidden domains, balanced priors, ~20% long rare actors).

    Uses external private pools JSON when `pools_path` is provided; otherwise uses `DEMO_TEST_POOLS`.
    """
    pools = load_test_pools(pools_path)
    rng = random.Random(seed)
    n_hidden = int(round(count * hidden_ratio))
    n_core = count - n_hidden
    hidden_names = list(pools["hidden_domains"].keys())
    strata = ["core"] * n_core + [hidden_names[i % len(hidden_names)] for i in range(n_hidden)]
    rng.shuffle(strata)

    sched = _balanced_schedule(count, rng)
    long_flags = [i < max(1, count // 5) for i in range(count)]
    rng.shuffle(long_flags)

    return [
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
) -> dict[str, Any]:
    """Build a public, leak-free pre-run SHA-256 commitment record (safe to commit to GitHub)."""
    strata_counts: dict[str, int] = {}
    neg_counts = {"true": 0, "false": 0}
    tense_counts: dict[str, int] = {}
    mod_counts: dict[str, int] = {}
    for it in test_items:
        strata_counts[it["stratum"]] = strata_counts.get(it["stratum"], 0) + 1
        neg_counts["true" if it["facts"]["negated"] else "false"] += 1
        t = it["facts"]["tense"]
        tense_counts[t] = tense_counts.get(t, 0) + 1
        m = it["facts"]["modality"]
        mod_counts[m] = mod_counts.get(m, 0) + 1

    mean_bytes = sum(len(it["sentence"].encode("utf-8")) for it in test_items) / max(1, len(test_items))

    return {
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
        },
        "decoder_panel": panel_manifest or [],
    }

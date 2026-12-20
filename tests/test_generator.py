"""Tests for the v1.0.0 generator: 18 templates, grammar combinations, decoupled modality, naturalistic stratum, and anchors."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ai_language_bench.generator import (
    DEMO_NATURALISTIC_ITEMS,
    DEMO_TEST_POOLS,
    DEV_SEMANTIC_GROUPS,
    MONTHS,
    NUM_SENTENCE_TEMPLATES,
    _format_passive_verb_phrase,
    _format_relation,
    _format_time_phrase,
    _format_verb_phrase,
    _render_rich_sentence,
    build_commitment_record,
    compute_dataset_sha256,
    generate_dev_items,
    generate_test_items,
)
from ai_language_bench.normalizer import slot_matches
from ai_language_bench.prompts import build_design_prompt, encode_boilerplate_stripped
from ai_language_bench.schema import UNIVERSAL_SLOTS
from ai_language_bench.scorer import active_fact_slots, compute_slot_weights, validate_message


_DOUBLE_PREP_RE = re.compile(
    r"\b(?:for\s+on|for\s+in|for\s+within|for\s+last|for\s+next|for\s+this|"
    r"on\s+on|in\s+in|in\s+on|on\s+in|at\s+on|at\s+in|from\s+in|to\s+in|"
    r"be\s+being|was\s+were|were\s+was)\b",
    re.IGNORECASE,
)


class TestGenerator(unittest.TestCase):
    def test_months_includes_all_twelve_months(self) -> None:
        self.assertEqual(len(MONTHS), 12)
        self.assertIn("December", MONTHS)
        self.assertEqual(MONTHS[-1], "December")

    def test_v0_60_and_v1_120_counts_and_determinism(self) -> None:
        t60_a = generate_test_items(count=60, seed=12345)
        t60_b = generate_test_items(count=60, seed=12345)
        self.assertEqual(len(t60_a), 60)
        self.assertEqual(compute_dataset_sha256(t60_a), compute_dataset_sha256(t60_b))

        core = [it for it in t60_a if it["stratum"] == "core"]
        hidden = [it for it in t60_a if it["stratum"].startswith("hidden_")]
        self.assertEqual(len(core), 40)
        self.assertEqual(len(hidden), 20)
        self.assertEqual(len({it["stratum"] for it in hidden}), 5)

        t100 = generate_test_items(count=100, seed=54321)
        self.assertEqual(len(t100), 100)

        # Full v1.0.0 shape: 60 core + 40 hidden (8/domain across 5 domains) + 20 naturalistic = 120, 30 anchors
        t120 = generate_test_items(
            count=120,
            seed=202612,
            hidden_count=40,
            naturalistic_count=20,
            anchor_count=30,
        )
        self.assertEqual(len(t120), 120)
        strata = Counter(it["stratum"] for it in t120)
        self.assertEqual(strata["core"], 60)
        self.assertEqual(strata["naturalistic"], 20)
        hidden_strata = {k: v for k, v in strata.items() if k.startswith("hidden_")}
        self.assertEqual(len(hidden_strata), 5)
        self.assertTrue(all(v == 8 for v in hidden_strata.values()))
        anchors = [it for it in t120 if it.get("is_anchor")]
        self.assertEqual(len(anchors), 30)
        self.assertEqual(len({it["id"] for it in t120}), 120)

    def test_balanced_priors_decoupled_modality_and_rich_length(self) -> None:
        items = generate_test_items(count=60, seed=994217)
        neg = Counter(it["facts"]["negated"] for it in items)
        tense = Counter(it["facts"]["tense"] for it in items)
        mod = Counter(it["facts"]["modality"] for it in items)
        rel = Counter(it["facts"]["relation"] for it in items)

        self.assertEqual(neg[True], 30)
        self.assertEqual(neg[False], 30)
        self.assertEqual(tense["past"], 20)
        self.assertEqual(tense["present"], 20)
        self.assertEqual(tense["future"], 20)
        # Modality is decoupled from tense: exact 15/15/15/15 across all 60 items and all 4 present in every tense!
        self.assertEqual(set(mod.keys()), {"factual", "must", "might", "planned"})
        self.assertTrue(all(v == 15 for v in mod.values()))
        for t in ("past", "present", "future"):
            t_mods = {it["facts"]["modality"] for it in items if it["facts"]["tense"] == t}
            self.assertEqual(t_mods, {"factual", "must", "might", "planned"})

        self.assertEqual(len(rel), 5)
        self.assertTrue(all(v == 12 for v in rel.values()))

        # v1.0.0 reduces synthetic boilerplate via zero-boilerplate/low-boilerplate templates while staying rich (>= 125 B).
        mean_bytes = sum(len(it["sentence"].encode("utf-8")) for it in items) / len(items)
        self.assertGreaterEqual(mean_bytes, 125.0)

        for it in items:
            self.assertEqual(set(it["facts"].keys()), set(UNIVERSAL_SLOTS))
            self.assertNotEqual(it["sentence"], it["paraphrase"])
            self.assertTrue(validate_message(it["sentence"])[0])
            self.assertTrue(validate_message(it["paraphrase"])[0])
            for s in active_fact_slots(it):
                self.assertIn(s, it["spans"])
                self.assertGreater(it["spans"][s], 0)
            self.assertAlmostEqual(sum(compute_slot_weights(it).values()), 1.0, places=9)

    def test_all_template_and_time_rel_and_modality_combinations_grammatical(self) -> None:
        self.assertGreaterEqual(NUM_SENTENCE_TEMPLATES, 16)
        time_cases = [
            ("last", "Tuesday"),
            ("this", "morning"),
            ("next", "Friday"),
            ("ago", "3 days"),
            ("in", "5 days"),
            ("exact", "January 13"),
        ]
        for t_idx in range(NUM_SENTENCE_TEMPLATES):
            for time_rel, time_val in time_cases:
                for tense in ("past", "present", "future"):
                    for mod in ("factual", "must", "might", "planned"):
                        for neg in (False, True):
                            for para in (False, True):
                                for loc in ("Antwerp", None):
                                    vp = _format_verb_phrase(tense, mod, neg, "ship", "shipped", "shipping", paraphrase=para)
                                    pvp = _format_passive_verb_phrase(
                                        tense, mod, neg, "ship", "shipped", is_singular_subject=False, paraphrase=para
                                    )
                                    ts = _format_time_phrase(time_rel, time_val, paraphrase=para)
                                    rs = _format_relation("because", paraphrase=para)
                                    sent = _render_rich_sentence(
                                        actor_surface="Dr. Mensah",
                                        vp=vp,
                                        qty_surface="40",
                                        obj_surface="bronze latches",
                                        recip_surface="Vanguard Rail",
                                        recip_prep="to",
                                        loc_surface=loc,
                                        time_surface=ts,
                                        rel_surface=rs,
                                        sub_surface="the spot rate doubled",
                                        template_idx=t_idx,
                                        passive_vp=pvp,
                                    )
                                    self.assertTrue(validate_message(sent)[0], f"Non-ASCII: {sent}")
                                    self.assertNotRegex(sent, _DOUBLE_PREP_RE, f"Double prep/awkward phrasing: {sent}")
                                    self.assertNotIn("  ", sent, f"Double space: {sent}")
                                    self.assertNotIn(",,", sent, f"Double comma: {sent}")
                                    # Ensure proper nouns in time_val never get lowercased by capitalization
                                    if time_val == "January 13":
                                        self.assertIn("January 13", sent)
                                    if time_val == "Tuesday":
                                        self.assertIn("Tuesday", sent)

    def test_all_object_singular_plural_pairs_roundtrip_normalizer(self) -> None:
        for grp in DEV_SEMANTIC_GROUPS:
            for sing, plur in grp["objects"]:
                self.assertTrue(slot_matches("object", sing, plur), f"DEV plural mismatch: {sing} vs {plur}")
        for grp in DEMO_TEST_POOLS["core_groups"]:
            for sing, plur in grp["objects"]:
                self.assertTrue(slot_matches("object", sing, plur), f"CORE plural mismatch: {sing} vs {plur}")
        for dom in DEMO_TEST_POOLS["hidden_domains"].values():
            for sing, plur, *_ in dom["objects"]:
                self.assertTrue(slot_matches("object", sing, plur), f"HIDDEN plural mismatch: {sing} vs {plur}")

    def test_naturalistic_demo_and_external_file_loading(self) -> None:
        self.assertEqual(len(DEMO_NATURALISTIC_ITEMS), 20)
        for it in DEMO_NATURALISTIC_ITEMS:
            self.assertEqual(it["stratum"], "naturalistic")
            self.assertTrue(validate_message(it["sentence"])[0])
            self.assertTrue(validate_message(it["paraphrase"])[0])
            self.assertNotEqual(it["sentence"], it["paraphrase"])
            for s in active_fact_slots(it):
                self.assertTrue(slot_matches(s, it["facts"][s], it["facts"][s]), f"Failed self-match on {it['id']}.{s}")

        # Test loading external naturalistic JSON file
        with tempfile.TemporaryDirectory() as td:
            nat_file = Path(td) / "custom_nat.json"
            custom = [
                {
                    "sentence": "Last Monday in Oslo, Nora Berg shipped 12 steel valves to Nordic Grid after pipe pressure spiked above 30 bar.",
                    "paraphrase": "Right after pipe pressure spiked above 30 bars, twelve steel valves were dispatched to Nordic Grid by Nora Berg in Oslo the previous Monday.",
                    "facts": {
                        "actor": "Nora Berg", "action": "ship", "negated": False, "tense": "past", "modality": "factual",
                        "quantity": 12, "unit": None, "object": "steel valve", "recipient": "Nordic Grid", "location": "Oslo",
                        "time_rel": "last", "time_val": "monday", "relation": "after", "sub_subject": "pipe pressure", "sub_action": "spike", "sub_value": "30 bar",
                    },
                }
            ]
            nat_file.write_text(json.dumps(custom), encoding="utf-8")
            items = generate_test_items(count=11, seed=7, hidden_count=5, naturalistic_count=1, naturalistic_path=nat_file)
            self.assertEqual(len(items), 11)
            nat_items = [it for it in items if it["stratum"] == "naturalistic"]
            self.assertEqual(len(nat_items), 1)
            self.assertEqual(nat_items[0]["id"], "T011")
            self.assertIn("Nora Berg", nat_items[0]["sentence"])

    def test_boilerplate_stripped_baseline_removes_framing_and_preserves_facts(self) -> None:
        items = generate_test_items(count=36, seed=42)
        stripped = encode_boilerplate_stripped(items)
        orig_bytes = sum(len(it["sentence"].encode("utf-8")) for it in items)
        strip_bytes = sum(len(stripped[it["id"]].encode("utf-8")) for it in items)
        self.assertLess(strip_bytes, orig_bytes)
        for it in items:
            s = stripped[it["id"]]
            self.assertTrue(validate_message(s)[0])
            self.assertNotIn("According to the operations log", s)
            self.assertNotIn("Field records confirm that", s)
            self.assertNotIn("As noted in the dispatch summary", s)
            self.assertIn(it["facts"]["actor"], s)

    def test_dev_and_test_pools_strictly_disjoint(self) -> None:
        dev = generate_dev_items(count=20, seed=202601)
        test = generate_test_items(count=60, seed=994217)

        dev_actors = {d["facts"]["actor"].lower() for d in dev}
        dev_locs = {d["facts"]["location"].lower() for d in dev if d["facts"]["location"]}
        dev_objs = {d["facts"]["object"].lower() for d in dev}

        test_actors = {t["facts"]["actor"].lower() for t in test}
        test_locs = {t["facts"]["location"].lower() for t in test if t["facts"]["location"]}
        test_objs = {t["facts"]["object"].lower() for t in test}

        self.assertTrue(dev_actors.isdisjoint(test_actors))
        self.assertTrue(dev_locs.isdisjoint(test_locs))
        self.assertTrue(dev_objs.isdisjoint(test_objs))
        self.assertTrue(all(d["stratum"] == "core" for d in dev))

    def test_call1_prompt_hides_json_keys_and_decoder_names(self) -> None:
        dev = generate_dev_items(count=20, seed=202601)
        p = build_design_prompt(dev)
        for forbidden in ("sub_subject", "sub_action", "sub_value", "time_rel", "time_val", "qwen", "gemma", "mistral", "llama"):
            self.assertNotIn(forbidden, p.lower())

    def test_commitment_contains_anchors_and_no_private_sentences(self) -> None:
        dev = generate_dev_items(count=20, seed=202601)
        test = generate_test_items(count=120, seed=994217, hidden_count=40, naturalistic_count=20, anchor_count=30)
        commit = build_commitment_record(test, dev, version="1.0.0")
        blob = json.dumps(commit)
        self.assertEqual(len(commit["test_sha256"]), 64)
        self.assertEqual(commit["anchor_count"], 30)
        self.assertEqual(len(commit["anchor_ids"]), 30)
        self.assertEqual(len(commit["anchor_sha256"]), 64)
        for it in test:
            self.assertNotIn(it["sentence"], blob)
            self.assertNotIn(it["facts"]["actor"], blob)


if __name__ == "__main__":
    unittest.main()

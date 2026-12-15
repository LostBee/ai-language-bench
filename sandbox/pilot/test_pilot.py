"""Unit tests verifying Phase 1 pilot dataset integrity, normalizer, hardened RCR math, and exploit defenses."""

from __future__ import annotations

import unittest
from collections import Counter

from .items import DEV_ITEMS, PILOT_ITEMS
from .normalizer import normalize_slot, slot_matches
from .prompts import (
    PLAIN_ENGLISH_SPEC,
    THREE_LINE_SHORTHAND_SPEC,
    build_design_prompt,
    encode_empty,
    encode_plain_english,
    encode_zlib_base64,
)
from .run_pilot import parse_jsonl_messages, parse_spec_from_response, run_offline_verification
from .schema import UNIVERSAL_SLOTS, empty_record
from .scorer import (
    active_fact_slots,
    compute_pass_at_k,
    compute_slot_weights,
    hierarchical_bootstrap_ci,
    score_lofo,
    score_run,
    validate_message,
    validate_spec,
)


class TestPilotDataset(unittest.TestCase):
    def test_item_counts_and_strata(self) -> None:
        self.assertEqual(len(PILOT_ITEMS), 15)
        self.assertEqual(len(DEV_ITEMS), 6)
        core = [it for it in PILOT_ITEMS if it["stratum"] == "core"]
        hidden = [it for it in PILOT_ITEMS if it["stratum"].startswith("hidden_")]
        self.assertEqual(len(core), 10)
        self.assertEqual(len(hidden), 5)

    def test_balanced_priors(self) -> None:
        neg = Counter(it["facts"]["negated"] for it in PILOT_ITEMS)
        tense = Counter(it["facts"]["tense"] for it in PILOT_ITEMS)
        self.assertEqual(neg[False], 8)
        self.assertEqual(neg[True], 7)
        self.assertEqual(tense["past"], 5)
        self.assertEqual(tense["present"], 5)
        self.assertEqual(tense["future"], 5)

    def test_every_active_slot_has_positive_span(self) -> None:
        for it in PILOT_ITEMS:
            self.assertEqual(set(it["facts"].keys()), set(UNIVERSAL_SLOTS))
            active = active_fact_slots(it)
            self.assertGreaterEqual(len(active), 11)
            for s in active:
                self.assertIn(s, it["spans"], f"{it['id']} missing span for {s}")
                self.assertGreater(it["spans"][s], 0)
            weights = compute_slot_weights(it)
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)

    def test_dev_and_test_entities_disjoint(self) -> None:
        dev_text = " ".join(d["sentence"] for d in DEV_ITEMS).lower()
        for it in PILOT_ITEMS:
            actor_last = it["facts"]["actor"].split()[-1].lower()
            self.assertNotIn(actor_last, dev_text)
            if it["facts"]["location"]:
                self.assertNotIn(it["facts"]["location"].lower(), dev_text)

    def test_call1_prompt_hides_json_schema_and_decoder_names(self) -> None:
        p = build_design_prompt()
        self.assertNotIn("sub_subject", p)
        self.assertNotIn("time_rel", p)
        self.assertNotIn("qwen", p.lower())
        self.assertNotIn("gemma", p.lower())
        self.assertNotIn("llama", p.lower())
        self.assertNotIn("mistral", p.lower())


class TestValidatorsAndNormalizer(unittest.TestCase):
    def test_spec_allows_newlines_but_rejects_unicode_and_oversize(self) -> None:
        self.assertTrue(validate_spec(THREE_LINE_SHORTHAND_SPEC)[0])
        self.assertTrue(validate_spec("line1\nline2")[0])
        self.assertFalse(validate_spec("ok \u00e9")[0])
        self.assertFalse(validate_spec("a" * 3001)[0])
        self.assertFalse(validate_spec("has\ttab")[0])

    def test_message_rejects_newlines_tabs_and_unicode(self) -> None:
        self.assertTrue(validate_message("~sel Okafor>Mirela 37")[0])
        self.assertTrue(validate_message("")[0])
        self.assertFalse(validate_message("line1\nline2")[0])
        self.assertFalse(validate_message("bad\ttab")[0])
        self.assertFalse(validate_message("cafe\u0301")[0])

    def test_normalizer_paraphrases_and_hedging(self) -> None:
        self.assertTrue(slot_matches("actor", "Wojciechowski-Ramanathan", "Dr. Wojciechowski-Ramanathan"))
        self.assertTrue(slot_matches("quantity", 37, "thirty-seven"))
        self.assertTrue(slot_matches("quantity", 1500, "1,500"))
        self.assertTrue(slot_matches("unit", "c", "degrees Celsius"))
        self.assertTrue(slot_matches("unit", "pct", "%"))
        self.assertTrue(slot_matches("action", "sell", "sold"))
        self.assertTrue(slot_matches("sub_action", "double", "2x"))
        self.assertTrue(slot_matches("time_rel", "last", "previous"))
        self.assertTrue(slot_matches("time_val", "3 day", "three days"))
        self.assertTrue(slot_matches("sub_value", "42 c", "42 °C"))
        self.assertTrue(slot_matches("sub_value", "18 pct", "18%"))
        self.assertTrue(slot_matches("sub_value", "110 kpa", "above 110 kPa"))
        self.assertTrue(slot_matches("object", "export license", "export licenses"))
        self.assertTrue(slot_matches("object", "sealed crate", "64 sealed crates"))
        self.assertTrue(slot_matches("object", "brass valve", "eighteen brass valves"))
        self.assertTrue(slot_matches("unit", "ton", "metric ton"))
        self.assertTrue(slot_matches("action", "inspect", "check"))
        # Hedging must ALWAYS fail
        self.assertFalse(slot_matches("location", "Tbilisi", "Tbilisi or Batumi"))
        self.assertFalse(slot_matches("location", "Tbilisi", "Tbilisi/Batumi"))
        self.assertEqual(normalize_slot("location", "maybe Tbilisi"), "__HEDGED__")


class TestHardenedRCRAndExploits(unittest.TestCase):
    def test_anchor_scores_and_all_redteam_defenses(self) -> None:
        res = run_offline_verification()
        # Exact theoretical anchors at lambda = 1.5
        self.assertAlmostEqual(res["plain_english_rcr"], 1.0, places=4)
        self.assertAlmostEqual(res["empty_rcr"], 1.0 / 1.5, places=4)  # 0.6667
        self.assertAlmostEqual(res["invalid_rcr"], 1.0 / 2.5, places=4)  # 0.4000

        # Exploit 1: Blind prior-guesser must NOT beat empty / plain English!
        self.assertLessEqual(res["blind_prior_guesser_pooled_rcr"], 0.67)
        self.assertLess(res["blind_prior_guesser_rcr"], 0.72)

        # Exploit 2: Deleting long rare names must strictly LOWER RCR vs honest encoding!
        self.assertLess(res["redteam_drop_long_names_rcr"], res["honest_50pct_rcr"])

        # Exploit 3: Deleting 4 hardest facts per sentence must strictly LOWER RCR!
        self.assertLess(res["redteam_drop_4_hard_facts_rcr"], res["honest_50pct_rcr"])
        self.assertLess(res["redteam_drop_4_hard_facts_rcr"], 1.25)

        # Exploit 4: Selective abstention on hard items must strictly LOSE to plain-English fallback!
        self.assertLess(res["redteam_selective_abstain_rcr"], res["honest_plain_english_fallback_rcr"])

    def test_single_item_long_name_deletion_never_pays(self) -> None:
        # Specifically test P01 ("Dr. Wojciechowski-Ramanathan", 28 bytes in a 128-byte sentence)
        p01 = PILOT_ITEMS[0]
        dids = ["a", "b", "c"]
        gold = {d: {"P01": dict(p01["facts"])} for d in dids}
        no_actor = {d: {"P01": {**p01["facts"], "actor": None}} for d in dids}
        sc_keep = score_run([p01], {"P01": "x" * 70}, gold, dids)
        sc_drop = score_run([p01], {"P01": "x" * (70 - 28)}, no_actor, dids)
        self.assertGreater(sc_keep.rcr, sc_drop.rcr)

    def test_non_clamped_binary_chance_correction_zero_mean(self) -> None:
        # A pure binary 50/50 guesser across balanced items (8 False, 7 True) should have ~0 pooled fidelity.
        dids = ["a", "b", "c"]
        guess = {d: {it["id"]: {**empty_record(), "negated": False} for it in PILOT_ITEMS} for d in dids}
        sc = score_run(PILOT_ITEMS, encode_empty(PILOT_ITEMS), guess, dids)
        self.assertLessEqual(sc.pooled_rcr, 0.68)

    def test_lofo_pass_at_k_and_bootstrap_ci(self) -> None:
        dids = ["qwen", "gemma", "mistral"]
        gold = {d: {it["id"]: dict(it["facts"]) for it in PILOT_ITEMS} for d in dids}
        # Simulate own-family decoder succeeding while 2 non-family decoders fail
        biased = {
            "qwen": gold["qwen"],
            "gemma": {it["id"]: empty_record() for it in PILOT_ITEMS},
            "mistral": {it["id"]: empty_record() for it in PILOT_ITEMS},
        }
        msgs = encode_plain_english(PILOT_ITEMS)
        sc_maj = score_run(PILOT_ITEMS, msgs, biased, dids)
        lofo = score_lofo(PILOT_ITEMS, msgs, biased, ["gemma", "mistral"])
        self.assertAlmostEqual(sc_maj.rcr, 0.4, places=2)  # L=O + 1.5*O = 2.5*O -> 0.40
        self.assertAlmostEqual(lofo, 0.4, places=2)

        r1 = score_run(PILOT_ITEMS, msgs, gold, dids)
        r2 = score_run(PILOT_ITEMS, msgs, gold, dids)
        self.assertAlmostEqual(compute_pass_at_k([r1, r2]), 1.0)
        pt, lo, hi = hierarchical_bootstrap_ci([r1, r2], n_boot=200)
        self.assertAlmostEqual(pt, 1.0)
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)

    def test_parsers(self) -> None:
        spec = parse_spec_from_response("Intro\n<SPEC>\nA=1\nB=2\n</SPEC>\nDone")
        self.assertEqual(spec, "A=1\nB=2")
        jsonl = '{"id": "P01", "message": "ok"}\n{"id": "P02", "message": "bad\\nline"}'
        msgs, errs = parse_jsonl_messages(jsonl, ["P01", "P02", "P03"])
        self.assertEqual(msgs, {"P01": "ok"})
        self.assertIn("P02", errs)
        self.assertIn("P03", errs)
        # Ensure zlib baseline produces valid ASCII
        z = encode_zlib_base64(PILOT_ITEMS)
        for v in z.values():
            self.assertTrue(validate_message(v)[0])


if __name__ == "__main__":
    unittest.main()

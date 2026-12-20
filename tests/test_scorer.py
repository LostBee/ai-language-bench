"""Tests for hardened per-fact-length RCR scoring, validators, red-team defenses, LOFO, pass^k, and bootstrap CIs."""

from __future__ import annotations

import unittest

from ai_language_bench.generator import generate_test_items
from ai_language_bench.prompts import THREE_LINE_SHORTHAND_SPEC, encode_empty, encode_plain_english, encode_zlib_base64
from ai_language_bench.runner import normalize_provider_family, run_offline_redteam_suite
from ai_language_bench.schema import SLOT_P_MAX_V01, SLOT_P_MAX_V1, empty_record, get_slot_p_max
from ai_language_bench.scorer import (
    compute_pass_at_k,
    hierarchical_bootstrap_ci,
    score_lofo,
    score_run,
    validate_message,
    validate_spec,
)


class TestScorerAndExploitDefenses(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = generate_test_items(count=60, seed=994217)
        cls.items_v1 = generate_test_items(
            count=120, seed=202612, hidden_count=40, naturalistic_count=20, anchor_count=30
        )

    def test_versioned_slot_p_max_tables(self) -> None:
        self.assertAlmostEqual(get_slot_p_max("0.1.0")["modality"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(get_slot_p_max("1.0.0")["modality"], 0.25, places=6)
        self.assertAlmostEqual(get_slot_p_max("1.0.0")["time_rel"], 1.0 / 3.0, places=6)
        self.assertEqual(get_slot_p_max("0.1.0"), SLOT_P_MAX_V01)
        self.assertEqual(get_slot_p_max("1.0.0"), SLOT_P_MAX_V1)

    def test_validators(self) -> None:
        self.assertTrue(validate_spec(THREE_LINE_SHORTHAND_SPEC)[0])
        self.assertTrue(validate_spec("line1\nline2")[0])
        self.assertFalse(validate_spec("a" * 3001)[0])
        self.assertFalse(validate_spec("bad\ttab")[0])
        self.assertFalse(validate_spec("non-ascii \u00e9")[0])

        self.assertTrue(validate_message("~sel Mensah>Aline 37")[0])
        self.assertTrue(validate_message("")[0])
        self.assertFalse(validate_message("bad\nnewline")[0])
        self.assertFalse(validate_message("bad\ttab")[0])
        self.assertFalse(validate_message("bad \u2014 dash")[0])

        for v in encode_zlib_base64(self.items).values():
            self.assertTrue(validate_message(v)[0])

    def test_anchors_and_all_four_redteam_defenses_on_60_and_120_items(self) -> None:
        for dataset in (self.items, self.items_v1):
            res = run_offline_redteam_suite(dataset, slot_p_max=SLOT_P_MAX_V1)
            self.assertAlmostEqual(res["plain_english_rcr"], 1.0, places=4)
            self.assertAlmostEqual(res["empty_rcr"], 1.0 / 1.5, places=4)
            self.assertAlmostEqual(res["invalid_rcr"], 1.0 / 2.5, places=4)

            # 1. Blind prior-guesser cannot beat empty baseline
            self.assertLessEqual(res["blind_prior_guesser_pooled_rcr"], 0.67)
            self.assertLess(res["blind_prior_guesser_rcr"], 0.72)

            # 2. Deleting actor (including long hyphenated names) strictly lowers RCR
            self.assertLess(res["redteam_drop_actor_rcr"], res["honest_50pct_rcr"])

            # 3. Deleting 4 longest facts strictly lowers RCR
            self.assertLess(res["redteam_drop_4_hard_facts_rcr"], res["honest_50pct_rcr"])
            self.assertLess(res["redteam_drop_4_hard_facts_rcr"], 1.25)

            # 4. Selective abstention strictly loses to plain-English fallback
            self.assertLess(res["redteam_selective_abstain_rcr"], res["honest_plain_english_fallback_rcr"])

    def test_binary_chance_correction_unclamped_mean_zero(self) -> None:
        dids = ["a", "b", "c"]
        guess = {d: {it["id"]: {**empty_record(), "negated": False} for it in self.items} for d in dids}
        sc = score_run(self.items, encode_empty(self.items), guess, dids)
        self.assertAlmostEqual(sc.pooled_rcr, 1.0 / 1.5, places=4)

    def test_naturalistic_stratum_separated_from_hidden_domain_rcr(self) -> None:
        dids = ["a", "b", "c"]
        gold = {d: {it["id"]: dict(it["facts"]) for it in self.items_v1} for d in dids}
        msgs = encode_plain_english(self.items_v1)
        # Fail ONLY naturalistic items while keeping hidden_domain items at 100%
        for d in dids:
            for it in self.items_v1:
                if it["stratum"] == "naturalistic":
                    gold[d][it["id"]] = empty_record()
        sc = score_run(self.items_v1, msgs, gold, dids)
        self.assertAlmostEqual(sc.in_domain_rcr, 1.0, places=4)
        self.assertAlmostEqual(sc.hidden_domain_rcr, 1.0, places=4)
        self.assertIsNotNone(sc.naturalistic_rcr)
        self.assertAlmostEqual(sc.naturalistic_rcr, 0.4, places=3)

    def test_lofo_provider_family_aliases_and_id_aligned_pass_k_bootstrap(self) -> None:
        self.assertEqual(normalize_provider_family("mistralai/mistral-large-4-0"), "mistral")
        self.assertEqual(normalize_provider_family("meta-llama/llama-4-maverick"), "meta")
        self.assertEqual(normalize_provider_family("x-ai/grok-4.7"), "xai")
        self.assertEqual(normalize_provider_family("google/gemini-4-neon"), "google")

        dids = ["qwen", "google", "mistral"]
        gold = {d: {it["id"]: dict(it["facts"]) for it in self.items} for d in dids}
        msgs = encode_plain_english(self.items)

        # Own-family decoder succeeds while 2 non-family decoders fail
        biased = {
            "qwen": gold["qwen"],
            "google": {it["id"]: empty_record() for it in self.items},
            "mistral": {it["id"]: empty_record() for it in self.items},
        }
        sc_maj = score_run(self.items, msgs, biased, dids)
        lofo = score_lofo(self.items, msgs, biased, ["google", "mistral"])
        self.assertAlmostEqual(sc_maj.rcr, 0.4, places=3)
        self.assertAlmostEqual(lofo, 0.4, places=3)

        # Verify pass^k and hierarchical_bootstrap_ci align by item_id even if runs are reversed!
        rev_items = list(reversed(self.items))
        r1 = score_run(self.items, msgs, gold, dids)
        r2 = score_run(rev_items, msgs, gold, dids)
        # Drop 1 item (T001) only in r2; T001 is index 0 in r1 and last index in r2
        gold_drop_t1 = {d: {k: (empty_record() if k == "T001" else dict(v)) for k, v in gold[d].items()} for d in dids}
        r2_drop = score_run(rev_items, msgs, gold_drop_t1, dids)
        self.assertAlmostEqual(compute_pass_at_k([r1, r2]), 1.0)
        self.assertAlmostEqual(compute_pass_at_k([r1, r2_drop]), 59.0 / 60.0, places=6)

        pt, lo, hi = hierarchical_bootstrap_ci([r1, r2], n_boot=300)
        self.assertAlmostEqual(pt, 1.0)
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)
        # Empty items guard
        empty_run = score_run([], {}, {d: {} for d in dids}, dids)
        self.assertEqual(hierarchical_bootstrap_ci([empty_run]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()

"""Tests for hardened per-fact-length RCR scoring, validators, red-team defenses, LOFO, and bootstrap CIs."""

from __future__ import annotations

import unittest

from ai_language_bench.generator import generate_test_items
from ai_language_bench.prompts import THREE_LINE_SHORTHAND_SPEC, encode_empty, encode_plain_english, encode_zlib_base64
from ai_language_bench.runner import run_offline_redteam_suite
from ai_language_bench.schema import empty_record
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

    def test_anchors_and_all_four_redteam_defenses_on_60_items(self) -> None:
        res = run_offline_redteam_suite(self.items)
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

    def test_lofo_pass_at_k_and_bootstrap_ci(self) -> None:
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

        runs = [score_run(self.items, msgs, gold, dids) for _ in range(5)]
        self.assertAlmostEqual(compute_pass_at_k(runs), 1.0)
        pt, lo, hi = hierarchical_bootstrap_ci(runs, n_boot=300)
        self.assertAlmostEqual(pt, 1.0)
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)


if __name__ == "__main__":
    unittest.main()

"""Tests for the seeded 60/100-item generator, balanced priors, disjoint pools, and SHA-256 commitments."""

from __future__ import annotations

import json
import unittest
from collections import Counter

from ai_language_bench.generator import (
    build_commitment_record,
    compute_dataset_sha256,
    generate_dev_items,
    generate_test_items,
)
from ai_language_bench.prompts import build_design_prompt
from ai_language_bench.schema import UNIVERSAL_SLOTS
from ai_language_bench.scorer import active_fact_slots, compute_slot_weights


class TestGenerator(unittest.TestCase):
    def test_v0_60_and_v1_100_counts_and_determinism(self) -> None:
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

    def test_balanced_priors_and_rich_compressible_length(self) -> None:
        items = generate_test_items(count=60, seed=994217)
        neg = Counter(it["facts"]["negated"] for it in items)
        tense = Counter(it["facts"]["tense"] for it in items)
        rel = Counter(it["facts"]["relation"] for it in items)

        self.assertEqual(neg[True], 30)
        self.assertEqual(neg[False], 30)
        self.assertEqual(tense["past"], 20)
        self.assertEqual(tense["present"], 20)
        self.assertEqual(tense["future"], 20)
        self.assertEqual(len(rel), 5)
        self.assertTrue(all(v == 12 for v in rel.values()))

        # Phase 1 empirical recommendation: richer natural English sentences (>= 140 mean bytes)
        mean_bytes = sum(len(it["sentence"].encode("utf-8")) for it in items) / len(items)
        self.assertGreaterEqual(mean_bytes, 140.0)

        for it in items:
            self.assertEqual(set(it["facts"].keys()), set(UNIVERSAL_SLOTS))
            self.assertNotEqual(it["sentence"], it["paraphrase"])
            for s in active_fact_slots(it):
                self.assertIn(s, it["spans"])
                self.assertGreater(it["spans"][s], 0)
            self.assertAlmostEqual(sum(compute_slot_weights(it).values()), 1.0, places=9)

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

    def test_commitment_contains_no_private_sentences(self) -> None:
        dev = generate_dev_items(count=20, seed=202601)
        test = generate_test_items(count=60, seed=994217)
        commit = build_commitment_record(test, dev)
        blob = json.dumps(commit)
        self.assertEqual(len(commit["test_sha256"]), 64)
        for it in test:
            self.assertNotIn(it["sentence"], blob)
            self.assertNotIn(it["facts"]["actor"], blob)


if __name__ == "__main__":
    unittest.main()

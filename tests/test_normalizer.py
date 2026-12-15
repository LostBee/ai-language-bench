"""Tests for the pure-Python deterministic value normalizer and hedging detector."""

from __future__ import annotations

import unittest

from ai_language_bench.normalizer import is_hedged, normalize_slot, slot_matches


class TestNormalizer(unittest.TestCase):
    def test_names_numbers_units_verbs_and_dates(self) -> None:
        self.assertTrue(slot_matches("actor", "Papadopoulos-Alvarez", "Dr. Papadopoulos-Alvarez"))
        self.assertTrue(slot_matches("actor", "Balasubramanian-Keller", "Inspector Balasubramanian-Keller"))
        self.assertTrue(slot_matches("quantity", 37, "thirty-seven"))
        self.assertTrue(slot_matches("quantity", 1500, "1,500"))
        self.assertTrue(slot_matches("unit", "c", "degrees Celsius"))
        self.assertTrue(slot_matches("unit", "ton", "metric ton"))
        self.assertTrue(slot_matches("unit", "pct", "%"))
        self.assertTrue(slot_matches("unit", "ppm", "parts per million"))
        self.assertTrue(slot_matches("action", "inspect", "check"))
        self.assertTrue(slot_matches("action", "ship", "dispatched"))
        self.assertTrue(slot_matches("action", "revoke", "suspended"))
        self.assertTrue(slot_matches("sub_action", "exceed", "surpassed"))
        self.assertTrue(slot_matches("sub_action", "double", "2x"))
        self.assertTrue(slot_matches("time_rel", "last", "previous"))
        self.assertTrue(slot_matches("time_rel", "next", "following"))
        self.assertTrue(slot_matches("time_val", "3 day", "three days"))
        self.assertTrue(slot_matches("time_val", "june 14", "June 14th"))
        self.assertTrue(slot_matches("time_val", "november 27", "11/27"))
        self.assertTrue(slot_matches("time_val", "april 7", "Apr7"))
        self.assertTrue(slot_matches("time_val", "6 hour", "6h"))
        self.assertTrue(slot_matches("time_val", "6 hour", "6 hr"))
        self.assertTrue(slot_matches("sub_value", "42 c", "42 °C"))
        self.assertTrue(slot_matches("sub_value", "66 c", "66C"))
        self.assertTrue(slot_matches("sub_value", "25 pct", "25pct"))
        self.assertTrue(slot_matches("sub_value", "410 ppm", "410ppm"))
        self.assertTrue(slot_matches("sub_value", "27 bar", "above 27bar"))
        self.assertTrue(slot_matches("sub_value", "110 kpa", "above 110 kPa"))
        self.assertTrue(slot_matches("sub_value", "15 pct", "below 15%"))

    def test_object_pluralization_and_leading_qty_stripping(self) -> None:
        self.assertTrue(slot_matches("object", "dock pass", "dock passes"))
        self.assertTrue(slot_matches("object", "timber box", "64 timber boxes"))
        self.assertTrue(slot_matches("object", "bronze latch", "eighteen bronze latches"))
        self.assertTrue(slot_matches("object", "agar broth", "240 ml of agar broth"))
        self.assertFalse(slot_matches("object", "amber lamp", "amber lantern"))

    def test_hedging_strictly_rejected(self) -> None:
        self.assertTrue(is_hedged("Brugge or Aarhus"))
        self.assertTrue(is_hedged("Brugge/Aarhus"))
        self.assertTrue(is_hedged("maybe Brugge"))
        self.assertEqual(normalize_slot("location", "Brugge or Aarhus"), "__HEDGED__")
        self.assertFalse(slot_matches("location", "Brugge", "Brugge or Aarhus"))
        self.assertFalse(slot_matches("location", "Brugge", "Brugge / Aarhus"))


if __name__ == "__main__":
    unittest.main()

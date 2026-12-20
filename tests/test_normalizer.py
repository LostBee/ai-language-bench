"""Tests for the pure-Python deterministic value normalizer and hedging detector."""

from __future__ import annotations

import unittest

from ai_language_bench.normalizer import is_hedged, normalize_slot, parse_number, slot_matches
from ai_language_bench.schema import ENUM_VALUES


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
        self.assertTrue(slot_matches("action", "test", "assaying"))
        self.assertTrue(slot_matches("action", "reroute", "diverting"))
        self.assertTrue(slot_matches("action", "revoke", "suspending"))
        self.assertTrue(slot_matches("action", "audit", "reviewing"))
        self.assertTrue(slot_matches("sub_action", "exceed", "surpassed"))
        self.assertTrue(slot_matches("sub_action", "exceed", "surpasses"))
        self.assertTrue(slot_matches("sub_action", "drop", "falls below"))
        self.assertTrue(slot_matches("sub_action", "drop", "decreases"))
        self.assertTrue(slot_matches("sub_action", "rise", "increases"))
        self.assertTrue(slot_matches("sub_action", "delay", "postpones"))
        self.assertTrue(slot_matches("sub_action", "expire", "lapses"))
        self.assertTrue(slot_matches("sub_action", "fail", "breaks"))
        self.assertTrue(slot_matches("sub_action", "close", "shuts"))
        self.assertTrue(slot_matches("sub_action", "double", "2x"))
        self.assertTrue(slot_matches("relation", "before", "prior to when"))
        self.assertTrue(slot_matches("modality", "must", "had to"))
        self.assertTrue(slot_matches("modality", "must", "obliged"))
        self.assertTrue(slot_matches("modality", "might", "might have"))
        self.assertTrue(slot_matches("modality", "planned", "intended to"))
        self.assertTrue(slot_matches("time_rel", "last", "previous"))
        self.assertTrue(slot_matches("time_rel", "next", "following"))
        self.assertTrue(slot_matches("time_val", "3 day", "three days"))
        self.assertTrue(slot_matches("time_val", "3 day", "within three days"))
        self.assertTrue(slot_matches("time_val", "june 14", "June 14th"))
        self.assertTrue(slot_matches("time_val", "june 14", "14 June"))
        self.assertTrue(slot_matches("time_val", "june 14", "14th june"))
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
        self.assertTrue(slot_matches("object", "quartz lens", "quartz lenses"))
        self.assertFalse(slot_matches("object", "amber lamp", "amber lantern"))

    def test_hedging_strictly_rejected_but_compound_units_allowed(self) -> None:
        self.assertTrue(is_hedged("Brugge or Aarhus"))
        self.assertTrue(is_hedged("Brugge/Aarhus"))
        self.assertTrue(is_hedged("maybe Brugge"))
        self.assertEqual(normalize_slot("location", "Brugge or Aarhus"), "__HEDGED__")
        self.assertFalse(slot_matches("location", "Brugge", "Brugge or Aarhus"))
        self.assertFalse(slot_matches("location", "Brugge", "Brugge / Aarhus"))

        # Compound rate units with slash must NOT be falsely rejected as hedging
        self.assertFalse(is_hedged("km/h"))
        self.assertFalse(is_hedged("90 km/h"))
        self.assertFalse(is_hedged("m/s"))
        self.assertFalse(is_hedged("l/min"))
        self.assertTrue(slot_matches("unit", "km/h", "km/h"))
        self.assertTrue(slot_matches("sub_value", "90 km/h", "90 km/h"))

    def test_non_finite_numbers_rejected(self) -> None:
        self.assertIsNone(parse_number("nan"))
        self.assertIsNone(parse_number("inf"))
        self.assertIsNone(parse_number("-inf"))
        self.assertIsNone(parse_number(float("nan")))
        self.assertIsNone(parse_number(float("inf")))
        self.assertIsNone(normalize_slot("quantity", "nan"))

    def test_compared_to_removed_from_active_enum_but_backward_compatible(self) -> None:
        self.assertNotIn("compared_to", ENUM_VALUES["relation"])
        self.assertEqual(normalize_slot("relation", "compared_to"), "compared_to")
        self.assertTrue(slot_matches("relation", "compared_to", "compared to"))


if __name__ == "__main__":
    unittest.main()

"""End-to-end integration tests: CLI dry-run, 5 independent runs, surgical Call 3 repair, rescore, and privacy."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai_language_bench.cli import main as cli_main
from ai_language_bench.config import DEFAULT_DECODERS, WorkspacePaths
from ai_language_bench.runner import (
    MockLLMClient,
    evaluate_model,
    generate_datasets,
    load_datasets,
    rescore_saved_runs,
)


class TestEndToEndHarness(unittest.TestCase):
    def test_full_cli_pipeline_mock_dry_run_and_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. generate
            self.assertEqual(cli_main(["--root", str(root), "generate", "--test-count", "30", "--dev-count", "10"]), 0)
            paths = WorkspacePaths(root=root)
            self.assertTrue(paths.dev_path.is_file())
            self.assertTrue(paths.test_path.is_file())
            self.assertTrue(paths.commitment_path.is_file())

            # 2. validate --mock
            self.assertEqual(cli_main(["--root", str(root), "validate", "--mock"]), 0)

            # 3. baselines --mock
            self.assertEqual(cli_main(["--root", str(root), "baselines", "--mock"]), 0)

            # 4. run --runs 5 --mock
            self.assertEqual(
                cli_main(["--root", str(root), "run", "--model", "anthropic/mock-frontier", "--runs", "5", "--mock"]),
                0,
            )

            # Verify 5 distinct shuffled item orders & fresh random IDs across runs
            run_dir = paths.runs_dir / "anthropic__mock-frontier"
            orders = []
            all_rids = set()
            for k in range(1, 6):
                rec = json.loads((run_dir / f"run_{k}.json").read_text(encoding="utf-8"))
                orders.append(tuple(rec["item_order"]))
                all_rids.update(rec["run_id_map"].keys())
            self.assertEqual(len(set(orders)), 5)
            self.assertEqual(len(all_rids), 5 * 30)

            # 5. rescore archived runs with ZERO calls to tested model
            summary_before = json.loads((paths.results_dir / "anthropic__mock-frontier.json").read_text(encoding="utf-8"))
            self.assertEqual(cli_main(["--root", str(root), "rescore", "--model", "anthropic/mock-frontier", "--mock"]), 0)
            summary_after = json.loads((paths.results_dir / "anthropic__mock-frontier.json").read_text(encoding="utf-8"))
            # Note: mock client re-instantiated by CLI doesn't know previous random code strings unless seeded;
            # test exact rescore parity with shared MockLLMClient below!
            self.assertEqual(summary_after["runs"], 5)
            self.assertGreater(summary_before["metrics"]["rcr_mean"], 1.5)
            self.assertGreater(summary_before["metrics"]["spec_lift"], 0.2)

            # 6. report
            self.assertEqual(cli_main(["--root", str(root), "report"]), 0)
            lb_path = paths.results_dir / "LEADERBOARD.md"
            self.assertTrue(lb_path.is_file())
            self.assertIn("anthropic/mock-frontier", lb_path.read_text(encoding="utf-8"))

            # 7. Strict privacy audit: NO private sentences anywhere in results/ or data/public/
            _, test_items = load_datasets(paths)
            public_blobs = [
                paths.commitment_path.read_text(encoding="utf-8"),
                (paths.results_dir / "anthropic__mock-frontier.json").read_text(encoding="utf-8"),
                (paths.results_dir / "validation.json").read_text(encoding="utf-8"),
                (paths.results_dir / "baselines.json").read_text(encoding="utf-8"),
                lb_path.read_text(encoding="utf-8"),
            ]
            combined = "\n".join(public_blobs)
            for it in test_items:
                self.assertNotIn(it["sentence"], combined)

    def test_surgical_call3_repair_and_exact_rescore_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = WorkspacePaths(root=Path(td))
            generate_datasets(paths, test_count=15, dev_count=6)
            _, test_items = load_datasets(paths)
            mock = MockLLMClient({it["sentence"]: it for it in test_items}, inject_one_repair=True)

            # Evaluate 2 runs; Run 1 hits intentional bad ASCII on item 0 -> triggers Call 3 surgical repair!
            s1 = evaluate_model(paths, mock, mock, "google/mock-model", runs=2, max_workers=1)
            self.assertEqual(s1["model_usage"]["repair_runs"], 1)
            self.assertAlmostEqual(s1["metrics"]["full_recovery_rate"], 1.0, places=4)
            self.assertIsNotNone(s1["metrics"]["lofo_rcr"])  # google shares family with gemma decoder!

            # Now rescore archived runs with ZERO calls to tested model; must match s1 identically!
            calls_before = mock.calls
            s2 = rescore_saved_runs(paths, mock, "google/mock-model", decoders=DEFAULT_DECODERS, max_workers=1)
            self.assertEqual(s2["metrics"]["rcr_mean"], s1["metrics"]["rcr_mean"])
            self.assertEqual(s2["metrics"]["full_recovery_rate"], s1["metrics"]["full_recovery_rate"])
            # Ensure ONLY decoder calls happened during rescore (2 runs * 15 items * 3 decoders + 1 run no-spec * 45 = 135)
            self.assertEqual(mock.calls - calls_before, 135)


if __name__ == "__main__":
    unittest.main()

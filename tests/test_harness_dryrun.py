"""End-to-end integration tests: CLI dry-run, 5 independent runs, custom spec eval, spec-lift-all-runs, rescore, and privacy."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai_language_bench.cli import main as cli_main
from ai_language_bench.config import DEFAULT_DECODERS, WorkspacePaths
from ai_language_bench.prompts import THREE_LINE_SHORTHAND_SPEC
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

            # 3. baselines --mock (verifies boilerplate_stripped is wired in!)
            self.assertEqual(cli_main(["--root", str(root), "baselines", "--mock"]), 0)
            base_data = json.loads((paths.results_dir / "baselines.json").read_text(encoding="utf-8"))
            self.assertIn("boilerplate_stripped", base_data["live_baselines"])
            self.assertGreater(base_data["live_baselines"]["boilerplate_stripped"]["rcr"], 1.0)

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

    def test_v1_generate_spec_lift_all_runs_and_eval_spec_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Generate v1.0.0 dataset with naturalistic holdout + anchor_ids
            rc = cli_main([
                "--root", str(root), "--version", "1.0.0",
                "generate", "--test-count", "30", "--dev-count", "8",
                "--hidden-count", "10", "--naturalistic-count", "5", "--anchor-count", "10",
            ])
            self.assertEqual(rc, 0)
            paths = WorkspacePaths(root=root, version="1.0.0")
            commit = json.loads(paths.commitment_path.read_text(encoding="utf-8"))
            self.assertEqual(commit["anchor_count"], 10)
            self.assertEqual(commit["strata_counts"]["naturalistic"], 5)

            # Run 3 runs with --spec-lift-all-runs (and v1.0.0 also defaults to all runs)
            rc = cli_main([
                "--root", str(root), "--version", "1.0.0",
                "run", "--model", "mistralai/mock-mistral", "--runs", "3", "--spec-lift-all-runs", "--mock",
            ])
            self.assertEqual(rc, 0)
            res = json.loads((paths.results_dir / "mistralai__mock-mistral.json").read_text(encoding="utf-8"))
            self.assertEqual(res["spec_lift_runs"], 3)
            self.assertEqual(len(res["per_run_spec_lift"]), 3)
            self.assertIsNotNone(res["metrics"]["lofo_rcr"])  # mistralai -> mistral matches ministral decoder!
            self.assertIn("naturalistic_rcr", res["metrics"])

            # Mode A eval-spec: pre-encoded messages JSONL + custom spec file (zero encoder LLM calls)
            _, test_items = load_datasets(paths)
            spec_file = root / "human_expert.txt"
            spec_file.write_text(THREE_LINE_SHORTHAND_SPEC, encoding="utf-8")
            msgs_file = root / "human_msgs.jsonl"
            msgs_file.write_text(
                "\n".join(json.dumps({"id": it["id"], "message": it["sentence"]}) for it in test_items) + "\n",
                encoding="utf-8",
            )
            rc = cli_main([
                "--root", str(root), "--version", "1.0.0",
                "eval-spec", "--spec-file", str(spec_file), "--messages-file", str(msgs_file),
                "--label", "human/expert-v1", "--mock",
            ])
            self.assertEqual(rc, 0)
            h_res = json.loads((paths.results_dir / "human__expert-v1.json").read_text(encoding="utf-8"))
            self.assertEqual(h_res["model_id"], "human/expert-v1")
            self.assertAlmostEqual(h_res["metrics"]["rcr_mean"], 1.0, places=4)
            self.assertEqual(h_res["model_usage"]["cost_usd"], 0.0)

            # Mode B eval-spec: custom spec file with encoder model (--mock)
            rc = cli_main([
                "--root", str(root), "--version", "1.0.0",
                "eval-spec", "--spec-file", str(spec_file), "--label", "human/encoded-v1", "--runs", "2", "--mock",
            ])
            self.assertEqual(rc, 0)
            he_res = json.loads((paths.results_dir / "human__encoded-v1.json").read_text(encoding="utf-8"))
            self.assertEqual(he_res["runs"], 2)
            self.assertEqual(he_res["spec_lift_runs"], 2)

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

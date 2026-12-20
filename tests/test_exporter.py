"""Tests for sanitized tf-bundle/2 exporter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai_language_bench.config import WorkspacePaths
from ai_language_bench.exporter import MODEL_DISPLAY_META, _display_name_and_provider, export_tf_bundle_data


class TestExporter(unittest.TestCase):
    def test_v1_display_metadata_covers_all_15_models(self) -> None:
        expected = {
            "google/gemini-4-neon": ("Gemini 4 Neon (Medium)", "Google"),
            "qwen/qwen4-max": ("Qwen4-Max (Medium)", "Alibaba"),
            "anthropic/claude-haiku-5.5": ("Claude Haiku 5.5 (Medium)", "Anthropic"),
            "openai/gpt-6.3-astra": ("GPT-6.3 Astra (Medium)", "OpenAI"),
            "google/gemma-4-31b-it": ("Gemma 4 31B IT (Medium)", "Google"),
            "anthropic/claude-sonnet-5.5": ("Claude Sonnet 5.5 (Medium)", "Anthropic"),
            "anthropic/claude-opus-5.5": ("Claude Opus 5.5 (Medium)", "Anthropic"),
            "openai/gpt-6.2-sol": ("GPT-6.2 Sol (Medium)", "OpenAI"),
            "mistralai/mistral-large-4-0": ("Mistral Large 4 (Medium)", "Mistral"),
            "openai/gpt-6-luna": ("GPT-6 Luna (Medium)", "OpenAI"),
            "x-ai/grok-4.7": ("Grok 4.7 (Medium)", "xAI"),
            "meta-llama/llama-4-maverick": ("Llama 4 Maverick (Medium)", "Meta"),
            "z-ai/glm-5.4": ("GLM-5.4 (Medium)", "Zhipu"),
            "google/gemini-3.8-flash": ("Gemini 3.8 Flash (Medium)", "Google"),
            "deepseek/deepseek-v4-pro": ("DeepSeek V4 Pro (Medium)", "DeepSeek"),
        }
        for model_id, want in expected.items():
            self.assertIn(model_id, MODEL_DISPLAY_META)
            self.assertEqual(_display_name_and_provider(model_id), want)

    def test_export_excludes_baseline_files_and_writes_lf_only(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        paths = WorkspacePaths(root=repo_root, version="1.0.0")
        if not paths.results_dir.exists() or not paths.commitment_path.exists():
            self.skipTest("v1.0.0 results not present in workspace")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tf-snapshot"
            info = export_tf_bundle_data(
                paths,
                out_dir=out_dir,
                commit="a" * 40,
                release_date="2026-12-20",
            )
            self.assertEqual(info["model_count"], 15)

            tf_results = json.loads((out_dir / "results" / "data" / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(tf_results["schema"], "tf-results/1")
            self.assertEqual(len(tf_results["rows"]), 15)
            self.assertEqual(tf_results["extra"]["runs_per_model"], 5)
            self.assertEqual(tf_results["extra"]["test_count"], 100)
            self.assertIn("boilerplate_stripped", tf_results["extra"]["baselines"])
            self.assertIn("expert_reference", tf_results["extra"]["baselines"])
            row_names = [r["model"] for r in tf_results["rows"]]
            self.assertTrue(all("expert" not in name.lower() for name in row_names))

            summary = json.loads((out_dir / "results" / "data" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["models"]), 15)
            self.assertEqual(summary["runs_per_model"], 5)
            self.assertIn("expert_reference", summary)
            self.assertEqual(summary["expert_reference"]["model_id"], "baseline/expert_reference")
            providers = {m["provider"] for m in summary["models"]}
            self.assertEqual(
                providers,
                {"Google", "Alibaba", "Anthropic", "OpenAI", "Mistral", "xAI", "Meta", "Zhipu", "DeepSeek"},
            )
            self.assertIn("ablations", summary)
            self.assertIn("secondary_panel", summary["ablations"])
            self.assertIn("spec_cap_1000", summary["ablations"])

            for rel in info["files_written"]:
                raw = (out_dir / rel).read_bytes()
                self.assertNotIn(b"\r", raw, f"CRLF found in {rel}")


if __name__ == "__main__":
    unittest.main()

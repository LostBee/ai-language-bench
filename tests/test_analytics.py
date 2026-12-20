"""Tests for the publication-grade offline analytics module (`ai_language_bench/analytics.py` + `cli.py analyze`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ai_language_bench.analytics import (
    FallbackRegexTokenizer,
    _anova_2way,
    _anova_3way,
    analyze_spec_features,
    compute_token_vs_byte_rcr,
    decompose_variance,
    extract_spec_features,
    lambda_sensitivity_sweep,
    pairwise_bootstrap_tests,
)
from ai_language_bench.cli import main as cli_main
from ai_language_bench.config import WorkspacePaths
from ai_language_bench.generator import generate_test_items
from ai_language_bench.schema import empty_record


def _make_synthetic_run(
    items: list[dict[str, Any]],
    decoder_ids: list[str],
    *,
    model_id: str,
    run_index: int,
    spec: str,
    msg_len_frac: float,
    drop_fraction: float = 0.0,
    include_nospec: bool = True,
) -> dict[str, Any]:
    messages: dict[str, str] = {}
    dec_w: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in decoder_ids}
    dec_no: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in decoder_ids}
    n_drop = int(round(len(items) * drop_fraction))

    for idx, it in enumerate(items):
        iid = it["id"]
        target_len = max(8, int(round(len(it["sentence"]) * msg_len_frac)))
        # Realistic ASCII tokenizable message
        base = f"{it['facts']['actor']}|{it['facts']['action']}|{it['facts']['quantity']}|{it['facts']['object']}"
        msg = (base + " " + "x" * target_len)[:target_len].strip()
        messages[iid] = msg
        for d in decoder_ids:
            if idx < n_drop:
                dec_w[d][iid] = empty_record()
            else:
                dec_w[d][iid] = dict(it["facts"])
            dec_no[d][iid] = {**empty_record(), "actor": it["facts"]["actor"]}

    return {
        "run_index": run_index,
        "model_id": model_id,
        "spec": spec,
        "spec_valid": True,
        "spec_chars": len(spec),
        "messages": messages,
        "decoded_with_spec": dec_w,
        "decoded_no_spec": dec_no if include_nospec else None,
    }


class TestOfflineAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = generate_test_items(count=24, seed=777)
        cls.dids = ["dec/a", "dec/b", "dec/c"]
        spec_a = (
            "## COMPACT SPEC A\n"
            "1. Format: A|V|N|T|M|Q|U|O|R|L|TR|TV;REL:SS:SA:SV\n"
            "2. Symbols: ~ = not, ! = must, ? = might, P = planned\n"
            "3. Delimiters: | ; : @\n"
            "Example 1: Hannah bought 12 bowls -> Hannah|buy|+|p|f|12||bowl\n"
            "Example 2: Mateo shipped 50 crates -> Mateo|ship|+|p|f|50||crate\n"
        )
        spec_b = (
            "SPEC B\n"
            "- Use concise English words separated by commas.\n"
            "Example: Input -> Output\n"
        )
        spec_c = "Write plain short summaries without symbols."

        cls.runs_by_model = {
            "lab/model-strong": [
                _make_synthetic_run(cls.items, cls.dids, model_id="lab/model-strong", run_index=r, spec=spec_a, msg_len_frac=0.45, drop_fraction=0.0)
                for r in range(1, 4)
            ],
            "lab/model-mid": [
                _make_synthetic_run(cls.items, cls.dids, model_id="lab/model-mid", run_index=r, spec=spec_b, msg_len_frac=0.60, drop_fraction=0.10)
                for r in range(1, 4)
            ],
            "lab/model-weak": [
                _make_synthetic_run(cls.items, cls.dids, model_id="lab/model-weak", run_index=r, spec=spec_c, msg_len_frac=0.80, drop_fraction=0.35)
                for r in range(1, 4)
            ],
        }

    def test_lambda_sensitivity_sweep(self) -> None:
        res = lambda_sensitivity_sweep(self.items, self.runs_by_model, self.dids)
        self.assertEqual(res["ref_lambda"], 1.5)
        self.assertEqual(set(res["per_lambda"].keys()), {"1", "1.25", "1.5", "2", "3"})
        # Strong > mid > weak across all lambdas
        for lam_key, info in res["per_lambda"].items():
            self.assertEqual(info["ranking"], ["lab/model-strong", "lab/model-mid", "lab/model-weak"], f"Rank flip at {lam_key}")
            self.assertAlmostEqual(info["spearman_rho"], 1.0, places=4)
            self.assertAlmostEqual(info["kendall_tau"], 1.0, places=4)
        # Higher lambda penalizes imperfect model-weak monotonically
        self.assertGreater(
            res["per_lambda"]["1"]["model_rcr"]["lab/model-weak"],
            res["per_lambda"]["3"]["model_rcr"]["lab/model-weak"],
        )

    def test_token_vs_byte_rcr(self) -> None:
        tok = FallbackRegexTokenizer()
        res = compute_token_vs_byte_rcr(self.items, self.runs_by_model, self.dids, [tok])
        self.assertEqual(res["tokenizers_evaluated"], ["fallback-ascii-bpe-approx"])
        entry = res["by_tokenizer"]["fallback-ascii-bpe-approx"]
        self.assertEqual(entry["tokenizer_name"], "fallback-ascii-bpe-approx")
        self.assertEqual(entry["backend"], "fallback-regex")
        for m in self.runs_by_model:
            self.assertGreater(entry["models"][m]["byte_rcr"], 0.0)
            self.assertGreater(entry["models"][m]["token_rcr"], 0.0)
            self.assertEqual(len(entry["models"][m]["per_run_token_rcr"]), 3)

    def test_anova_variance_decomposition_recovers_pure_sources(self) -> None:
        # Pure run effect
        y_run = np.zeros((4, 10, 3))
        for r in range(4):
            y_run[r, :, :] = float(r)
        a_run = _anova_3way(y_run)
        self.assertAlmostEqual(a_run["variance_shares"]["run"], 1.0, places=4)

        # Pure item effect
        y_item = np.zeros((4, 10, 3))
        for i in range(10):
            y_item[:, i, :] = float(i)
        a_item = _anova_3way(y_item)
        self.assertAlmostEqual(a_item["variance_shares"]["item"], 1.0, places=4)

        # Pure decoder effect
        y_dec = np.zeros((4, 10, 3))
        for d in range(3):
            y_dec[:, :, d] = float(d)
        a_dec = _anova_3way(y_dec)
        self.assertAlmostEqual(a_dec["variance_shares"]["decoder"], 1.0, places=4)

        # 2-way pure item effect
        a2 = _anova_2way(y_item[:, :, 0])
        self.assertAlmostEqual(a2["variance_shares"]["item"], 1.0, places=4)

        # End-to-end decompose_variance on synthetic runs
        dec_out = decompose_variance(self.items, self.runs_by_model, self.dids)
        self.assertEqual(set(dec_out["per_model"].keys()), set(self.runs_by_model.keys()))
        ss_sum = sum(dec_out["per_model"]["lab/model-mid"]["three_way_run_item_decoder"]["ss_shares"].values())
        self.assertAlmostEqual(ss_sum, 1.0, places=2)

    def test_pairwise_paired_bootstrap_significance(self) -> None:
        pb = pairwise_bootstrap_tests(self.items, self.runs_by_model, self.dids, n_boot=500, seed=42)
        self.assertEqual(len(pb["pairs"]), 3)
        self.assertEqual(pb["model_order"], ["lab/model-strong", "lab/model-mid", "lab/model-weak"])
        for p in pb["pairs"]:
            self.assertGreater(p["mean_rcr_diff"], 0.0)
            self.assertLessEqual(p["ci95_low"], p["mean_rcr_diff"])
            self.assertGreaterEqual(p["ci95_high"], p["mean_rcr_diff"])
            self.assertTrue(p["significant_005"])
            self.assertGreater(p["boot_win_rate"], 0.95)

    def test_spec_structural_feature_extractor_and_correlations(self) -> None:
        sample_spec = (
            "## RULES\n"
            "1. Fields: A|V|N|T|M|Q|U|O\n"
            "2. Polarity: ~ = not, + = yes\n"
            "3. Modality: ! = must, ? = might\n"
            "4. Clauses: ;b = because, ;i = if\n"
            "Example 1: Hannah sold 5 jars -> Hannah|sell|+|p|f|5||jar\n"
        )
        feats = extract_spec_features(sample_spec)
        self.assertGreater(feats["spec_chars"], 100)
        self.assertEqual(feats["line_count"], 6)
        self.assertGreater(feats["non_alnum_symbol_density"], 0.1)
        self.assertGreaterEqual(feats["explicit_example_count"], 1)
        self.assertIn("pipe", feats["delimiter_types"])
        self.assertIn("semicolon", feats["delimiter_types"])
        self.assertIn("tilde", feats["delimiter_types"])
        self.assertTrue(feats["has_table"])
        self.assertGreaterEqual(feats["rule_line_count"], 4)

        ana = analyze_spec_features(self.items, self.runs_by_model, self.dids)
        self.assertEqual(ana["run_count"], 9)
        self.assertEqual(ana["model_count"], 3)
        self.assertIn("spec_chars", ana["correlations"])
        self.assertIn("vs_rcr", ana["correlations"]["spec_chars"])
        self.assertIn("vs_spec_lift", ana["correlations"]["spec_chars"])
        self.assertIn("vs_model_pass_at_k", ana["correlations"]["spec_chars"])

    def test_cli_analyze_end_to_end_and_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(cli_main(["--root", str(root), "generate", "--test-count", "15", "--dev-count", "6"]), 0)
            self.assertEqual(cli_main(["--root", str(root), "run", "--model", "lab/alpha", "--runs", "2", "--mock"]), 0)
            self.assertEqual(cli_main(["--root", str(root), "run", "--model", "lab/beta", "--runs", "2", "--mock"]), 0)

            out_json = root / "analytics_out.json"
            self.assertEqual(
                cli_main(["--root", str(root), "analyze", "--out", str(out_json), "--n-boot", "200"]),
                0,
            )
            self.assertTrue(out_json.is_file())
            blob = out_json.read_text(encoding="utf-8")
            data = json.loads(blob)
            self.assertEqual(data["schema"], "codebook-relay-analytics/1")
            self.assertEqual(data["model_count"], 2)

            # Strict privacy: ZERO private sentences leaked in analytics JSON
            paths = WorkspacePaths(root=root)
            test_items = json.loads(paths.test_path.read_text(encoding="utf-8"))
            for it in test_items:
                self.assertNotIn(it["sentence"], blob)


if __name__ == "__main__":
    unittest.main()

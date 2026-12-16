"""Automated template, anti-leakage, de-poisoning, and cap enforcement tests for v2-pure-native."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import unittest

from e05_v2.data_builder import (
    classify_run_command,
    extract_short_native_confirmation,
    is_protected_test_path,
    load_config,
    resolve_path,
)
from e05_v2.dataset_audit import deep_audit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CFG = PROJECT_ROOT / "configs" / "dataset_v2.yaml"


class TestV2DataAndTemplate(unittest.TestCase):
    def test_14_point_deep_audit_passes_completely(self):
        report = deep_audit(DATASET_CFG)
        self.assertTrue(report["passed"], msg=f"Deep audit failures: {report['failures']}")
        self.assertEqual(report["checks_passed"], report["checks_total"])
        self.assertGreaterEqual(report["checks_total"], 14)

    def test_system_prompt_has_exact_minimal_fast_exit_rule(self):
        prompt = (PROJECT_ROOT / "prompts" / "system_e05_40c6m_v2.md").read_text(encoding="utf-8")
        self.assertIn("40 tool calls and 6 minutes in total.", prompt)
        self.assertNotIn("8 minutes in total", prompt)
        self.assertIn("Run `git diff` once before `submit_patch`.", prompt)
        self.assertIn(
            "Once `submit_patch` returns `patch_size > 0` and `files_changed > 0`, reply with only `Done` and do NOT call any tool again.",
            prompt,
        )

    def test_wrapper_and_command_classifier_rejects_poison(self):
        wrapped = '__public_sft_output="$(cd /workspace && (\ngit diff\n) 2>&1)"\n__public_sft_exit=$?\nprintf \'%s\' "$__public_sft_output"\nexit "$__public_sft_exit"'
        self.assertIsNone(classify_run_command(wrapped))
        self.assertEqual(classify_run_command("pytest"), "bare_test_rejected")
        self.assertEqual(classify_run_command("pytest ."), "bare_test_rejected")
        self.assertEqual(classify_run_command("python3 -m unittest discover"), "bare_test_rejected")
        self.assertEqual(classify_run_command("rm repro.py"), "mutate_or_temp")
        self.assertEqual(classify_run_command("python3 repro.py"), "run_script_temp")
        self.assertEqual(classify_run_command("git diff"), "inspect")
        self.assertEqual(classify_run_command("git grep -n foo pkg/"), "locate")
        self.assertEqual(classify_run_command("pytest tests/test_foo.py -x -q -k bar"), "verify_strict")
        self.assertEqual(classify_run_command("python3 -c 'import pkg; assert pkg.x() == 1'"), "verify_inline_py")

    def test_protected_test_path_guard(self):
        self.assertTrue(is_protected_test_path("tests/test_core.py"))
        self.assertTrue(is_protected_test_path("pkg/test_utils.py"))
        self.assertTrue(is_protected_test_path("pkg/utils_test.py"))
        self.assertTrue(is_protected_test_path("conftest.py"))
        self.assertFalse(is_protected_test_path("pkg/core.py"))

    def test_short_native_confirmation_never_invents_reasoning(self):
        self.assertIsNone(extract_short_native_confirmation(""))
        self.assertIsNone(extract_short_native_confirmation("   \n  "))
        src = "The patch is verified and submitted. Here is a long paragraph that follows.\n\nSecond paragraph."
        out = extract_short_native_confirmation(src)
        self.assertEqual(out, "The patch is verified and submitted.")
        long_first = (
            "The issue was that hexadecimal HTML entities (e.g., &#x25a0;) were being incorrectly escaped "
            "by python-markdown because the RE_AMP regular expression in markdown/serializers.py only "
            "accounted for decimal entities and named entities."
        )
        self.assertEqual(extract_short_native_confirmation(long_first), long_first)

    def test_both_splits_cover_all_five_tools_and_recovery_exists(self):
        cfg, base = load_config(DATASET_CFG)
        data_dir = resolve_path(base, cfg["paths"]["output_dir"])
        expected_tools = {"edit_file", "read_file", "run_command", "submit_patch", "assistant_final"}
        rec_counts = {}
        for split in ("train", "validation"):
            rows = [json.loads(ln) for ln in gzip.open(data_dir / f"{split}.jsonl.gz", "rt", encoding="utf-8") if ln.strip()]
            tools = {r["tool_name"] for r in rows}
            self.assertEqual(tools, expected_tools, msg=f"Split {split} missing tools: {expected_tools - tools}")
            rec_counts[split] = sum(1 for r in rows if r["category"].startswith("edit_recovery"))
        self.assertGreaterEqual(rec_counts["train"], 7)

    def test_train_configs_a_and_b_are_valid_and_distinct(self):
        import yaml

        cfg_a = yaml.safe_load((PROJECT_ROOT / "configs" / "train_v2_A_alpha8.yaml").read_text(encoding="utf-8"))
        cfg_b = yaml.safe_load((PROJECT_ROOT / "configs" / "train_v2_B_alpha16.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_a["training"]["rank"], 16)
        self.assertEqual(cfg_a["training"]["alpha"], 8)
        self.assertEqual(cfg_b["training"]["rank"], 16)
        self.assertEqual(cfg_b["training"]["alpha"], 16)
        self.assertEqual(cfg_a["training"]["snapshot_fractions"], [0.5, 1.0, 1.5, 2.0])
        self.assertEqual(cfg_b["training"]["snapshot_fractions"], [0.5, 1.0, 1.5, 2.0])
        self.assertTrue(cfg_a["training"]["use_sample_weights"])
        self.assertTrue(cfg_b["training"]["use_sample_weights"])


if __name__ == "__main__":
    unittest.main()

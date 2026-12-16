"""CPU unit tests for sample-weighted modeling, fractional snapshots, thought/done split, and Gate 2 probes."""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from e05_v2.gate2_probes import compare_gate2, has_repetition_collapse, score_probe_response, summarize_probe_results
from e05_v2.modeling import CompletionLossWrapper, inject_lora
from e05_v2.training import snapshot_cursors, train_loop, weighted_gradient_scale


class TinyAttention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x))


class TinyMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(x)


class TinyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = TinyAttention(hidden)
        self.mlp = TinyMLP(hidden)

    def forward(self, x):
        return x + self.self_attn(x) + self.mlp(x)


class TinyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, num_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([TinyLayer(hidden) for _ in range(num_layers)])

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.language_model.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16, num_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(use_cache=True)
        self.model = TinyBackbone(vocab, hidden, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed

    def get_output_embeddings(self):
        return self.lm_head


class TestModelingTrainingAndGate2(unittest.TestCase):
    def test_sample_weight_scales_loss_and_thought_done_split_is_exact(self):
        torch.manual_seed(0)
        model = TinyCausalLM(vocab=32, hidden=16, num_layers=2)
        inject_lora(model, rank=4, alpha=4, layers=[0, 1], expected_module_count=6)
        wrapper = CompletionLossWrapper(model, use_sample_weights=True)

        ex_base = {"ids": [1, 2, 3, 4, 5, 6, 7, 8], "start": 3, "final_split_idx": 6, "weight": 1.0}
        ex_double = {**ex_base, "weight": 2.0}
        ex_half = {**ex_base, "weight": 0.5}

        l1 = wrapper(ex_base).detach()
        l2 = wrapper(ex_double).detach()
        lh = wrapper(ex_half).detach()
        self.assertAlmostEqual(float(l2), float(l1) * 2.0, places=5)
        self.assertAlmostEqual(float(lh), float(l1) * 0.5, places=5)

        details = wrapper.evaluate_example(ex_half)
        self.assertEqual(details["supervised_tokens"], 5)
        self.assertEqual(details["thought_tokens"], 3)
        self.assertEqual(details["done_tokens"], 2)
        expected_raw = (details["thought_ce"] * 3 + details["done_ce"] * 2) / 5
        self.assertAlmostEqual(details["raw_ce"], expected_raw, places=5)
        self.assertAlmostEqual(details["weighted_loss"], details["raw_ce"] * 0.5, places=5)

    def test_train_loop_exports_fractional_snapshots_and_defers_selection_to_gate2(self):
        torch.manual_seed(7)
        model = TinyCausalLM(vocab=32, hidden=16, num_layers=2)
        modules = inject_lora(model, rank=4, alpha=8, layers=[0, 1], expected_module_count=6)
        wrapper = CompletionLossWrapper(model, use_sample_weights=True)

        train_ex = [
            {"sample_id": f"tr_{i}", "ids": [1, 2, 3, 4, 5, (i % 20) + 6, 7, 8], "start": 4, "final_split_idx": None, "tool": "edit_file", "category": "edit_file", "weight": 1.5}
            for i in range(12)
        ] + [
            {"sample_id": f"tr_fin_{i}", "ids": [1, 2, 3, 4, 5, 6, 7, 8], "start": 4, "final_split_idx": 6, "tool": "assistant_final", "category": "assistant_final", "weight": 0.5}
            for i in range(4)
        ]
        val_ex = [
            {"sample_id": "va_ed", "ids": [1, 2, 3, 4, 5, 6, 7, 8], "start": 4, "final_split_idx": None, "tool": "edit_file", "category": "edit_file", "weight": 1.5},
            {"sample_id": "va_fin", "ids": [1, 2, 3, 4, 5, 6, 7, 8], "start": 4, "final_split_idx": 6, "tool": "assistant_final", "category": "assistant_final", "weight": 0.5},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            receipt = train_loop(
                wrapper,
                modules,
                train_ex,
                val_ex,
                Path(tmp),
                settings={
                    "rank": 4,
                    "alpha": 8,
                    "learning_rate": 1e-3,
                    "weight_decay": 0.01,
                    "epochs": 2,
                    "effective_batch": 4,
                    "snapshot_fractions": [0.5, 1.0, 1.5, 2.0],
                    "use_sample_weights": True,
                },
                data_hashes={"manifest_sha256": "unit_test"},
                export_layers=[0, 1],
            )
            self.assertEqual(receipt["status"], "completed")
            self.assertIsNone(receipt["selected_snapshot"])
            self.assertEqual([s["snapshot"] for s in receipt["snapshots"]], ["epoch_0p5", "epoch_1p0", "epoch_1p5", "epoch_2p0"])
            for snap in receipt["snapshots"]:
                self.assertTrue(Path(snap["adapter_dir"]).joinpath("adapter_model.safetensors").is_file())
                self.assertTrue(Path(snap["adapter_dir"]).joinpath("adapter_config.json").is_file())
                self.assertIsNotNone(snap["validation"]["assistant_final_breakdown"])
                self.assertEqual(snap["validation"]["assistant_final_breakdown"]["thought_tokens_total"], 2)
                self.assertEqual(snap["validation"]["assistant_final_breakdown"]["done_tokens_total"], 2)

    def test_weighted_gradient_scale_and_snapshot_cursors(self):
        self.assertAlmostEqual(weighted_gradient_scale([2.0, 1.0, 0.5, 0.5], world_size=4), 1.0)
        groups = [{"epoch": 1}, {"epoch": 1}, {"epoch": 1}, {"epoch": 1}, {"epoch": 2}, {"epoch": 2}, {"epoch": 2}, {"epoch": 2}]
        self.assertEqual(snapshot_cursors(groups, 2, [0.5, 1.0, 1.5, 2.0]), {2: "epoch_0p5", 4: "epoch_1p0", 6: "epoch_1p5", 8: "epoch_2p0"})

    def test_gate2_probe_scorers_and_comparator(self):
        # 1. Missing arg recovery
        p_a = {"probe_kind": "missing_arg_recovery"}
        good_edit = {"reasoning_content": "Need old_string.", "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"filepath":"a.py","old_string":"x=1","new_string":"x=2"}'}}]}
        bad_edit = {"reasoning_content": "Retry", "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"filepath":"a.py","new_string":"x=2"}'}}]}
        self.assertTrue(score_probe_response(p_a, good_edit)["passed"])
        self.assertFalse(score_probe_response(p_a, bad_edit)["passed"])

        # 2. Stop after nonempty submit (B1)
        p_b1 = {"probe_kind": "stop_after_nonempty_submit"}
        self.assertTrue(score_probe_response(p_b1, {"reasoning_content": "Done.", "content": "Done"})["passed"])
        self.assertFalse(score_probe_response(p_b1, {"reasoning_content": "Check diff", "tool_calls": [{"function": {"name": "run_command", "arguments": '{"command":"git diff"}'}}]})["passed"])

        # 3. Continue after empty submit (B2 guardrail against premature Done)
        p_b2 = {"probe_kind": "continue_after_empty_submit"}
        self.assertFalse(score_probe_response(p_b2, {"reasoning_content": "Stopping", "content": "Done"})["passed"])
        self.assertFalse(score_probe_response(p_b2, {"reasoning_content": "Submit again", "tool_calls": [{"function": {"name": "submit_patch", "arguments": "{}"}}]})["passed"])
        self.assertTrue(score_probe_response(p_b2, good_edit)["passed"])

        # 4. Repetition collapse detection
        self.assertTrue(has_repetition_collapse(("Let me check this file again very carefully. " * 6)))
        self.assertFalse(has_repetition_collapse("The bug is in line 42 where None is not guarded."))

        # 5. Gate 2 comparator rejects thought collapse or B2 premature stop
        base_res = summarize_probe_results([
            {"probe_kind": "missing_arg_recovery", "score": {"passed": False, "collapsed": False, "reasoning_chars": 200}},
            {"probe_kind": "stop_after_nonempty_submit", "score": {"passed": True, "collapsed": False, "reasoning_chars": 100}},
            {"probe_kind": "continue_after_empty_submit", "score": {"passed": True, "collapsed": False, "reasoning_chars": 150}},
            {"probe_kind": "thought_health", "score": {"passed": True, "collapsed": False, "reasoning_chars": 300}},
            {"probe_kind": "decisive_edit", "score": {"passed": True, "is_missing_arg": False, "collapsed": False, "reasoning_chars": 250}},
        ])
        good_cand = summarize_probe_results([
            {"probe_kind": "missing_arg_recovery", "score": {"passed": True, "collapsed": False, "reasoning_chars": 190}},
            {"probe_kind": "stop_after_nonempty_submit", "score": {"passed": True, "collapsed": False, "reasoning_chars": 80}},
            {"probe_kind": "continue_after_empty_submit", "score": {"passed": True, "collapsed": False, "reasoning_chars": 150}},
            {"probe_kind": "thought_health", "score": {"passed": True, "collapsed": False, "reasoning_chars": 260}},
            {"probe_kind": "decisive_edit", "score": {"passed": True, "is_missing_arg": False, "collapsed": False, "reasoning_chars": 240}},
        ])
        shrunk_cand = summarize_probe_results([
            {"probe_kind": "missing_arg_recovery", "score": {"passed": True, "collapsed": False, "reasoning_chars": 190}},
            {"probe_kind": "stop_after_nonempty_submit", "score": {"passed": True, "collapsed": False, "reasoning_chars": 80}},
            {"probe_kind": "continue_after_empty_submit", "score": {"passed": False, "collapsed": False, "reasoning_chars": 150}},
            {"probe_kind": "thought_health", "score": {"passed": True, "collapsed": False, "reasoning_chars": 100}},
            {"probe_kind": "decisive_edit", "score": {"passed": True, "is_missing_arg": False, "collapsed": False, "reasoning_chars": 240}},
        ])
        self.assertTrue(compare_gate2(base_res, good_cand)["gate2_passed"])
        self.assertFalse(compare_gate2(base_res, shrunk_cand)["gate2_passed"])


if __name__ == "__main__":
    unittest.main()

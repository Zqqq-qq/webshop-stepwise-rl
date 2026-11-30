import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from webshop_lab import evaluation, ppo, register
from webshop_lab.common import file_hash
from webshop_lab.model import ContextBudgetExceeded
from webshop_lab.evaluation import load_episodes

class ContextLimitTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
    def test_unreadable_initial_page_is_recorded_without_fabricated_action(self):
        for mode in ("terminal","neural_potential"):
            cfg={"reward_mode":mode,"reward_scheme_version":"neural-terminal-potential-v1",
                 "goal_fingerprint":"catalog","context_length":2048,"max_steps":3}
            model=Mock()
            with patch.object(ppo,"request",return_value={"instruction":"shop","observation":"long",
                    "goal_fingerprint":"catalog"}), patch.object(ppo,"fit_history",
                    side_effect=ContextBudgetExceeded("current page exceeds budget")):
                ep=ppo.collect(model,None,None,SimpleNamespace(eos_token_id=0,max_new_tokens=96),
                               "http://mock",1,cfg,"shop",Mock())
            self.assertEqual(ep["end"],"context_limit")
            self.assertEqual(ep["turns"],[])
            self.assertEqual(ep["terminal_reward"],0)
            model.generate.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
    def test_context_failure_after_an_action_closes_neural_potential(self):
        import torch
        logits=torch.zeros(1,3)
        model=Mock(device="cpu")
        model.generate.return_value=SimpleNamespace(sequences=torch.tensor([[1,1]]),scores=[logits])
        tok=Mock();tok.decode.return_value="Action: search[shoe]"
        state={"instruction":"shop","observation":"home","goal_fingerprint":"catalog","available":{}}
        cfg={"reward_mode":"neural_potential","reward_scheme_version":"neural-terminal-potential-v1",
             "goal_fingerprint":"catalog","context_length":2048,"max_steps":3}
        with patch.object(ppo,"request",side_effect=[state,{**state,"done":False,"reward":0.9}]), \
                patch.object(ppo,"fit_history",side_effect=[([{"role":"system","content":"shop"},
                    {"role":"user","content":"home"}],[1]),ContextBudgetExceeded("too long")]), \
                patch.object(ppo,"replay",return_value=(logits[0].log_softmax(-1)[:1],torch.tensor(0.0))), \
                patch.object(ppo,"is_executable",return_value=True):
            ep=ppo.collect(model,tok,None,SimpleNamespace(eos_token_id=0,max_new_tokens=96),
                           "http://mock",1,cfg,"shop",Mock(return_value=(0.75,False)))
        self.assertEqual(ep["end"],"context_limit")
        self.assertEqual(len(ep["turns"]),1)
        self.assertEqual(ep["turns"][0]["reward"],0)
        self.assertEqual(ep["terminal_reward"],0)

    def test_only_explicit_zero_reward_context_failure_can_have_no_actions(self):
        row={"task_id":1,"steps":[],"final_reward":0.0,"done":False,"goal_fingerprint":"catalog",
             "termination":"context_limit","context_error":"budget exceeded"}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"episodes.jsonl"
            p.write_text(json.dumps(row)+"\n")
            self.assertEqual(len(load_episodes(p)),1)
            for change in ({"termination":"max_steps"},{"done":True},{"final_reward":1.0},{"context_error":None}):
                p.write_text(json.dumps({**row,**change})+"\n")
                with self.assertRaises(ValueError):load_episodes(p)

    def test_evaluate_zero_action_context_failure_through_reports(self):
        row = {"task_id": 1, "steps": [], "final_reward": 0.0, "done": False,
               "run_id": "run-1", "goal_fingerprint": "a" * 64,
               "termination": "context_limit", "context_error": "budget exceeded"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text(json.dumps({"model": "Qwen/Qwen2.5-1.5B-Instruct",
                                          "revision": "a" * 40, "seed": 42}))
            ids = root / "ids.json"
            ids.write_text("[1]")
            meta = root / "run.meta.json"
            meta.write_text(json.dumps({"run_id": row["run_id"], "config": json.loads(config.read_text()),
                                        "config_sha256": file_hash(config),
                                        "selected_ids": [1], "repeats": 1,
                                        "health": {"goal_fingerprint": row["goal_fingerprint"]}}))
            jsonl = root / "run.jsonl"
            jsonl.write_text(json.dumps(row) + "\n")
            args = SimpleNamespace(jsonl=jsonl, meta=meta, config=config, split_ids=ids, method="B1",
                                   output=root / "metrics.json", cases=root / "cases.md",
                                   figures_dir=root / "figures", register_row=root / "row.csv")
            with patch.object(register, "git_head", return_value="a" * 40):
                evaluation.evaluate(args)
            result = json.loads(args.output.read_text())
            metrics = result["metrics"]
            self.assertTrue(result["usable_as_result"])
            self.assertEqual(metrics["episodes"], 1)
            self.assertEqual(metrics["success_rate"], 0)
            self.assertEqual(metrics["mean_terminal_reward"], 0)
            self.assertIsNone(metrics["invalid_action_rate"])
            self.assertIsNone(metrics["grounding_accuracy"])
            self.assertEqual(metrics["context_limit_terminated"], 1)
            self.assertEqual(metrics["max_steps_terminated"], 0)
            self.assertEqual(result["failures"]["counts"]["context_limit"], 1)
            self.assertEqual(result["failures"]["cases"][0]["reason"], "budget exceeded")
            self.assertIn("上下文预算超限", args.cases.read_text())
            for kind in ("outcomes", "failures"):
                self.assertIn("context_limit", (args.figures_dir / f"B1-{kind}.svg").read_text())
            columns, registered = register.read_register(args.register_row)
            self.assertEqual(registered[0]["invalid_action_rate"], "")
            self.assertEqual(register.validate(columns, registered, root, check_git=False)["status"], "ok")

    def test_mixed_context_failures_keep_task_and_action_denominators_separate(self):
        base = {"final_reward": 0.0, "done": False, "goal_fingerprint": "catalog"}
        early = {**base, "task_id": 1, "steps": [], "termination": "context_limit",
                 "context_error": "initial page exceeds budget"}
        late = {**early, "task_id": 2, "steps": [{"grounding": 0}],
                "context_error": "later page exceeds budget"}
        timeout = {**base, "task_id": 3, "termination": "max_steps", "steps": [{"grounding": 1}]}
        purchase = {**base, "task_id": 4, "termination": "purchase", "steps": [{"grounding": 1}],
                    "done": True, "final_reward": 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in (early, late, timeout, purchase)))
            rows = load_episodes(path)
            metrics = evaluation.summarize_episodes(rows)
            self.assertEqual(metrics["episodes"], 4)
            self.assertEqual(metrics["success_rate"], 0.25)
            self.assertEqual(metrics["mean_terminal_reward"], 0.25)
            self.assertEqual(metrics["max_steps_terminated"], 1)
            self.assertEqual(metrics["context_limit_terminated"], 2)
            self.assertAlmostEqual(metrics["invalid_action_rate"], 1 / 3)
            self.assertAlmostEqual(metrics["grounding_accuracy"], 2 / 3)
            failures = evaluation.failure_breakdown(rows, per_class=2)
            self.assertEqual(failures["counts"]["context_limit"], 2)
            self.assertEqual(failures["counts"]["engineering"], 0)
            self.assertEqual([case["reason"] for case in failures["cases"] if case["class"] == "context_limit"],
                             [early["context_error"], late["context_error"]])
            network = {**timeout, "steps": [{"grounding": 0, "error": "network timeout"}]}
            self.assertEqual(evaluation.classify_episode(network)["class"], "engineering")
            path.write_text(json.dumps({**late, "context_error": ""}) + "\n")
            with self.assertRaises(ValueError):
                load_episodes(path)

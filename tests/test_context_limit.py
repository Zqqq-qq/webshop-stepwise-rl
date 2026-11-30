import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from webshop_lab import ppo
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

import json
import tempfile
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_full_potential_ppo import arm_config, audit_rewards, frozen_validation_ids, summarize
from webshop_lab.common import file_hash, write_json

class FullPotentialTests(unittest.TestCase):
    def test_arm_configs_keep_policy_and_budget_identical(self):
        base={"seed":1,"max_steps":3,"prm_checkpoint":"fixed","reward_mode":"neural_potential",
              "reward_scheme_version":"neural-terminal-potential-v1"}
        a=arm_config(base,42,"terminal")
        b=arm_config(base,42,"neural_potential")
        self.assertEqual(a,{"seed":42,"max_steps":3,"reward_mode":"terminal"})
        self.assertEqual(b["prm_checkpoint"],"fixed")
        self.assertEqual(b["seed"],a["seed"])
        self.assertEqual(b["max_steps"],a["max_steps"])
    def test_positive_failed_episode_reward_is_rejected(self):
        ep={"purchase_completed":False,"environment_final_score":0.9,"terminal_reward":0.0,
            "turns":[{"reward":0.6},{"reward":-0.6}]}
        audit_rewards([ep])
        ep["turns"][-1]["reward"]=-0.3
        with self.assertRaises(ValueError):
            audit_rewards([ep])

    def test_frozen_validation_rejects_matching_wrong_evaluation_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = list(range(160))
            val = root / "val_ids.json"
            val.write_text(json.dumps(ids))
            write_json(root / "protocol.json", {"evaluation":{
                "ids_path":val.name, "ids_sha256":file_hash(val), "expected_tasks":160}})
            wrong_ids = ids[:-1] + [999]
            for name in ("b1", "terminal-seed42", "terminal-seed43",
                         "neural_potential-seed42", "neural_potential-seed43"):
                (root / (name + ".val.jsonl")).write_text("".join(
                    json.dumps({"task_id":task,"done":False,"final_reward":0.0,
                                "steps":[{"grounding":1}],"goal_fingerprint":"catalog"})+"\n"
                    for task in wrong_ids))
            with self.assertRaisesRegex(ValueError, "frozen order"):
                summarize(root,root)
            val.write_text(json.dumps(wrong_ids))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                frozen_validation_ids(root,root)

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('six_eval',Path(__file__).resolve().parents[1]/'scripts/evaluate_ppo_six_vs_three.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class PairedEvaluationTests(unittest.TestCase):
    def row(self,task=1,done=False,n=0):
        return dict(task_id=task,done=done,final_reward=1. if done else 0.,
            termination='purchase' if done else 'context_limit',context_error='budget',
            steps=[{} for _ in range(n)])

    def test_context_failures_remain_in_denominator_and_tokens_are_unknown(self):
        s=m.summary([self.row(),self.row(2,True,1)])
        self.assertEqual(s['success_rate'],.5);self.assertEqual(s['mean_environment_return'],.5)
        self.assertEqual(s['context_limit_tasks'],1);self.assertIsNone(s['generated_tokens'])

    def test_reordered_tasks_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.jsonl';p.write_text('\n'.join(json.dumps(self.row(i)) for i in (2,1)))
            with self.assertRaises(ValueError):m.load_rows(p,[1,2])

    def test_pairing_sign_and_long_cohort_full_changes(self):
        self.assertEqual(m.paired_interval([1.,1.])['ci95'],[1.,1.])
        b1=self.row(1,True,4);three=self.row(1,True,3);three['final_reward']=.6;six=self.row(1,True,5)
        result=m.cohort_table([b1],[three],[six])[0]
        self.assertTrue(result['three_early_purchase']);self.assertFalse(result['six_early_purchase'])
        self.assertEqual(result['three_full'],0);self.assertEqual(result['six_full'],1)

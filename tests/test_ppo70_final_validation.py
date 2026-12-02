"""Guard against wrong-task pooling and treating seed repeats as independent tasks."""
import sys
import importlib.util
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_ppo70_final_validation import clustered_difference, validate_rows
from evaluate_ppo_six_vs_three import reward


class FinalValidationTests(unittest.TestCase):
    def test_shared_wrong_task_order_cannot_replace_frozen_ids(self):
        rows = [{'task_id': i} for i in reversed(range(160))]
        with self.assertRaisesRegex(ValueError, 'reordered'):
            validate_rows(rows, list(range(160)))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Optional NumPy audit dependency unavailable')
    def test_opposite_seed_effects_cancel_inside_every_task_cluster(self):
        groups = {
            'terminal-seed42': [dict(done=True, final_reward=0.) for _ in range(160)],
            'neural_potential-seed42': [dict(done=True, final_reward=1.) for _ in range(160)],
            'terminal-seed43': [dict(done=True, final_reward=1.) for _ in range(160)],
            'neural_potential-seed43': [dict(done=True, final_reward=0.) for _ in range(160)],
        }
        result = clustered_difference(groups, reward)
        self.assertEqual(result['per_seed_differences'], [1., -1.])
        self.assertEqual(result['ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()

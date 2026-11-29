import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_prm_controlled import crop_legacy_prefix, fixed_batches


class ControlledTrainingTests(unittest.TestCase):
    def test_equal_budget_covers_full_pool_without_short_batches(self):
        rows = list(range(693))
        batches = list(fixed_batches(rows, 174, 8))
        self.assertEqual(len(batches), 174)
        self.assertTrue(all(len(batch) == 8 for batch in batches))
        self.assertEqual([x for batch in batches for x in batch][:693], rows)
        self.assertEqual(sum(map(len, batches)), 1392)
        self.assertEqual(list(fixed_batches([10,20,30], 2, 2)), [[10,20],[30,10]])

    def test_crop_preserves_old_tokens_and_excludes_future_turns(self):
        encoded = {"input_ids": list(range(12)), "attention_mask": [1] * 12,
                   "assistant_mask": [0,0,1,1,0,0,0,0,1,1,1,0],
                   "assistant_spans": [[2,4],[8,11]], "turn_end_indices": [3,10],
                   "turn_mask": [1,1], "template_sha256": "template",
                   "score_position": "assistant_im_end"}
        original = copy.deepcopy(encoded)
        prefix = crop_legacy_prefix(encoded, 0)
        self.assertEqual(prefix["input_ids"], [0,1,2,3,4])
        self.assertEqual(prefix["assistant_mask"], [0,0,1,1,0])
        self.assertEqual(prefix["assistant_spans"], [[2,4]])
        self.assertEqual(prefix["turn_end_indices"], [3])
        self.assertEqual(encoded, original)
        with self.assertRaises(ValueError):
            crop_legacy_prefix(encoded, -1)

    def test_invalid_training_budgets_are_rejected(self):
        for rows, updates, size in (([],174,8), ([1],0,8), ([1],1,0)):
            with self.assertRaises(ValueError):
                list(fixed_batches(rows, updates, size))

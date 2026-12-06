"""The external token counter must bind to the actual rollout and every turn."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_prm_hidden_results import sha
from audit_ppo70_six_step_results import token_total


class TokenEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.raw = b'original rollout bytes'
        self.rows = [dict(task_id=104, repeat=0, steps=[{}, {}])]
        self.audit = dict(source_rollout_sha256=sha(self.raw), generated_tokens=7,
                          episodes=[dict(task_id=104, repeat=0, generated_tokens_per_turn=[3, 4])])

    def test_bound_external_counts_are_accepted_without_retokenizing_text(self):
        self.assertEqual(token_total(self.audit, self.raw, self.rows), 7)

    def test_count_from_another_rollout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'another rollout'):
            token_total(self.audit, b'changed rollout bytes', self.rows)

    def test_total_alone_cannot_hide_a_missing_turn(self):
        self.audit['episodes'][0]['generated_tokens_per_turn'] = [7]
        with self.assertRaisesRegex(ValueError, 'alignment'):
            token_total(self.audit, self.raw, self.rows)


if __name__ == '__main__':
    unittest.main()

import unittest

from v28_rsi.meta_utility import repair_meta_gain


def receipt(deficit, *, errors=0, success=False):
    return {'outcome': {'absolute_error': deficit + errors,
                        'errors': ['tool failure'] * errors, 'success': success}}


class MetaUtilityTests(unittest.TestCase):
    def gain(self, old, new, revision, known, **flags):
        return repair_meta_gain(old, new, revision, known,
                                task_changed=flags.get('task_changed', True),
                                behavior_changed=flags.get('behavior_changed', True))

    def test_equal_partial_result_is_not_gain(self):
        self.assertFalse(self.gain(receipt(1), receipt(1), receipt(2), receipt(2)))

    def test_immediate_revision_or_old_discovery_blocks_child_credit(self):
        self.assertFalse(self.gain(receipt(0, success=True), receipt(0, success=True), receipt(2), receipt(2)))
        self.assertFalse(self.gain(receipt(2), receipt(0, success=True), receipt(0, success=True), receipt(2)))

    def test_task_method_and_actual_behavior_must_change(self):
        for flag in ('task_changed', 'behavior_changed'):
            self.assertFalse(self.gain(receipt(2), receipt(1), receipt(2), receipt(2), **{flag: False}))

    def test_genuine_next_task_success_or_strict_goal_progress(self):
        self.assertTrue(self.gain(receipt(2), receipt(0, success=True), receipt(2), receipt(2)))
        self.assertTrue(self.gain(receipt(2), receipt(1), receipt(3), receipt(3)))

    def test_fewer_tool_errors_does_not_improve_goal(self):
        self.assertFalse(self.gain(receipt(1, errors=2), receipt(1), receipt(2), receipt(2)))

    def test_previously_discovered_goal_progress_is_not_lost_by_rank(self):
        self.assertFalse(repair_meta_gain(receipt(2), receipt(1), receipt(3), receipt(3),
            task_changed=True, behavior_changed=True, old_observations=[receipt(1, errors=2)]))


if __name__ == '__main__':
    unittest.main()

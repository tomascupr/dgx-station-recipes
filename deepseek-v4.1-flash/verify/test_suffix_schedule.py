"""CPU-only regression for the real suffix scheduler. Run python3 -IB verify/test_suffix_schedule.py."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastpath import fastpath_w9_suffix as suffix
from fastpath.w9_suffix_kernels import SuffixDrafter


class Scheduler:
    """Observe the placeholders passed to vLLM after the real schedule wrapper runs."""

    make_spec_decoding_stats = update_from_output = None

    def schedule(self):
        return len(self.running[0].spec_token_ids)


suffix.patch_scheduler(SimpleNamespace(Scheduler=Scheduler))


class SuffixScheduleTest(unittest.TestCase):
    def setUp(self):
        self.req = SimpleNamespace(request_id="a", is_prefill_chunk=False, spec_token_ids=[])
        self.sched = Scheduler()
        self.sched.running, self.sched.waiting = [self.req], []
        self.drafter = SuffixDrafter.__new__(SuffixDrafter)
        self.drafter.mirror_key = ("a", 1)
        self.drafter.lflag_host = [0, suffix.TRIGGER]
        runner = SimpleNamespace(req_states=SimpleNamespace(req_id_to_index={"a": 1}))
        self.enterContext(patch.dict(suffix.STATE, runner=runner, drafter=self.drafter,
                                     early=None, proposed=None, early_on=True, early_capable=False))
        self.choose = self.enterContext(patch.object(suffix.DYN, "choose", return_value=7))

    def schedule(self, placeholders, drafted):
        # AsyncScheduler sets these from the previous batch's size, before finished requests leave.
        self.req.spec_token_ids = [-1] * placeholders
        suffix.STATE["last_drafted_k"] = drafted
        return self.sched.schedule()

    def test_multi_to_single_does_not_reuse_copy_flag(self):
        self.drafter.invalidate()  # batch > 1 skipped the suffix kernel, leaving its old flag intact
        for batch, drafted in [(2, 5), (8, 5), (9, 3), (31, 3)]:
            with self.subTest(batch=batch):
                suffix.STATE["proposed"] = frozenset(["a", *range(1, batch)])
                self.assertEqual(self.schedule(drafted, drafted), drafted)
        self.assertEqual(suffix.STATE["wide_steps"], 0)

    def test_wrong_owner_or_slot_cannot_authorize_a_wide_step(self):
        for key in [("b", 1), ("a", 0), None]:
            with self.subTest(key=key):
                self.drafter.mirror_key = key
                self.assertEqual(self.schedule(31, 7), 7)

    def test_short_placeholders_win_even_if_proposal_state_lags(self):
        for width in (3, 5):
            with self.subTest(width=width):
                self.assertEqual(self.schedule(width, 7), width)

    def test_single_stream_can_change_width_every_step(self):
        # A solo step always leaves 31 placeholders for the next one, regardless of its verified width.
        loop = SimpleNamespace(num_steps=7, set_active=lambda n: None)
        for previous, following in [(3, 7), (5, 7), (5, 31), (31, 3)]:
            with self.subTest(previous=previous, following=following):
                for width in (previous, following):
                    self.drafter.lflag_host[1] = suffix.TRIGGER if width == 31 else suffix.TRIGGER - 1
                    self.choose.return_value = min(width, 7)
                    suffix.early_decide(loop, self.drafter, ["a"], 1)
                    self.assertEqual(self.schedule(31, min(width, 7)), width)


if __name__ == "__main__":
    unittest.main()

"""python -m unittest discover -s training (run by ./presubmit)"""
import unittest
from pathlib import Path

from meva_labels import raw_activities
from theft_eval import cuts_for, flags

KPF = Path(__file__).resolve().parent.parent / "fixtures/real/meva_activities_theft.yml"
STEM = "2018-03-15.14-50-00.14-55-00.school.G421"
CUTS = cuts_for(STEM, raw_activities(KPF))


class Cuts(unittest.TestCase):
    def test_one_theft_cut_per_event_12s_before_it(self):
        # each real event lists two actors; 6544 - 12 s * 30 fps = 6184 = Sentinel's 206 s cut
        thefts = [(c["start_frame"], c["end_frame"], c["event"]) for c in CUTS if c["kind"] == "theft"]
        self.assertEqual(thefts, [(6184, 7084, [6544, 6684]), (7388, 8288, [7748, 7880])])

    def test_ordinary_windows_are_everyday_only_and_not_empty(self):
        # 0-900 has no activity, 2700-3600 has a pick-up, 5400-6300 is empty again
        ordinary = [(c["start_frame"], c["end_frame"]) for c in CUTS if c["kind"] == "ordinary"]
        self.assertEqual(ordinary, [(900, 1800), (1800, 2700)])


class Flags(unittest.TestCase):
    theft = CUTS[0]  # event is 0.40-0.56 of the cut
    track = lambda self, beh, a, b: {"id": 3, "behavior": beh, "start_frac": a, "end_frac": b}

    def resp(self, route="dismiss", tracks=(), **kw):
        return {"route": route, "tracks": list(tracks), **kw}

    def test_route_and_custody(self):
        self.assertEqual(flags(self.resp("vlm"), self.theft), (True, False, False, False))
        self.assertEqual(flags(self.resp(custody=[{"type": "custody_change"}]), self.theft), (False, False, True, False))

    def test_nn_flag_needs_a_track_in_the_event_window(self):
        hit = self.resp(tracks=[self.track("pickup", 0.30, 0.60)])
        miss = self.resp(tracks=[self.track("carrying", 0.90, 1.00), self.track("talking", 0.30, 0.60)])
        self.assertTrue(flags(hit, self.theft)[1])
        self.assertFalse(flags(miss, self.theft)[1])
        # an ordinary cut has no event: any track in the cut counts
        self.assertTrue(flags(miss, CUTS[-1])[1])

    def test_removed_needs_the_stolen_box_after_the_event_starts(self):
        cut = {**self.theft, "object_box": [0.4, 0.4, 0.5, 0.5]}  # event starts 12 s into the cut
        removed = lambda bbox, t: self.resp(removed=[{"bbox": bbox, "t_after": t}])
        self.assertTrue(flags(removed([0.45, 0.45, 0.6, 0.6], 20), cut)[3])
        self.assertFalse(flags(removed([0.6, 0.6, 0.7, 0.7], 20), cut)[3])  # somewhere else
        self.assertFalse(flags(removed([0.45, 0.45, 0.6, 0.6], 5), cut)[3])  # before the event
        self.assertTrue(flags(removed([0.6, 0.6, 0.7, 0.7], 5), CUTS[-1])[3])  # ordinary cut: any event


if __name__ == "__main__":
    unittest.main()

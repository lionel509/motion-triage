"""python -m unittest discover -s training (run by ./presubmit)"""
import json
import re
import unittest
from collections import Counter
from pathlib import Path

from meva_labels import raw_activities
from theft_eval import UCF_FIXTURE, bag_seen, custody_on_bag, cuts_for, flags, report, ucf_cuts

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
        self.assertTrue(flags(removed([0.6, 0.6, 0.7, 0.7], 5), self.theft)[3])  # event but no object_box (UCF): any event


class Bag(unittest.TestCase):
    cut = {"start_frame": 600}
    bag = {600: (100, 100, 140, 140), 606: (100, 100, 140, 140)}  # MEVA's box for the stolen bag, source pixels

    def test_bag_seen_counts_annotated_frames_with_an_overlapping_detection(self):
        # 1000x500 frame: frame 0 sees the bag (fractions of the frame), frame 1 only a far-off one
        resp = [{"objects": [{"cls": 28, "box": [0.1, 0.2, 0.14, 0.28]}]}, {"objects": [{"cls": 28, "box": [0.8, 0.8, 0.9, 0.9]}]}]
        self.assertEqual(bag_seen(self.cut, self.bag, resp, (1000, 500)), (1, 2))

    def test_custody_counts_only_when_the_event_is_on_the_bag(self):
        on = {"custody": [{"t": 0.0, "box": [105, 105, 145, 145]}]}
        off = {"custody": [{"t": 0.0, "box": [600, 300, 640, 340]}]}
        self.assertEqual((custody_on_bag(self.cut, self.bag, on), custody_on_bag(self.cut, self.bag, off)), (True, False))


class Ucf(unittest.TestCase):
    def test_fixture_is_the_44_theft_test_videos_and_enough_normals(self):
        fx = json.loads(UCF_FIXTURE.read_text())
        self.assertEqual(Counter(s.rstrip("0123456789_x") for s in fx["theft"]),
                         {"Shoplifting": 21, "Burglary": 13, "Stealing": 5, "Robbery": 5})
        self.assertEqual(fx["theft"]["Burglary021_x264"], [60, 200, 840, 1340])  # two annotated windows
        self.assertGreaterEqual(len(fx["normal"]), 60)  # some are under 30 s and drop out

    def test_theft_cut_per_window_12s_lead_slid_back_to_fit_the_video(self):
        cuts = ucf_cuts("Burglary021_x264", [60, 200, 840, 1340], 100)  # 100 s = 3000 frames
        self.assertEqual([(c["start_frame"], c["event"], c["cls"]) for c in cuts],
                         [(0, [60, 200], "Burglary"), (480, [840, 1340], "Burglary")])
        self.assertEqual(ucf_cuts("Burglary021_x264", [1100, 1180], 40)[0]["start_frame"], 300)  # 40 s video
        self.assertEqual(ucf_cuts("Burglary021_x264", [60, 200], 20), [])  # shorter than one cut
        self.assertEqual(ucf_cuts("Shoplifting033_x264", [630, 750], 29.97)[0]["start_frame"], 0)  # 899 frames: 1 short is fine

    def test_normal_gets_its_middle_30s(self):
        (c,) = ucf_cuts("Normal_Videos_003_x264", [], 90)
        self.assertEqual((c["kind"], c["start_frame"], c["end_frame"]), ("ordinary", 900, 1800))

    def test_report_has_a_column_per_class_and_the_normals(self):
        t = lambda cls, f: ({"kind": "theft", "cls": cls}, f)
        got = [t("Robbery", (1, 0, 0, 0)), t("Robbery", (0, 0, 0, 1)), t("Stealing", (1, 1, 0, 0)), ({"kind": "ordinary"}, (0, 0, 1, 1))]
        rows = [re.findall(r"\d+/\d+", l) for l in report(got).splitlines()]
        self.assertEqual(rows[1], ["1/2", "1/1", "2/3", "0/1"])  # Robbery, Stealing, all theft, ordinary
        self.assertEqual(rows[3], ["0/2", "0/1", "0/3", "1/1"])
        self.assertEqual(rows[4], ["1/2", "0/1", "1/3", "1/1"])  # (d) object_removed


if __name__ == "__main__":
    unittest.main()

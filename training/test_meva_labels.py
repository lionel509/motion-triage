"""python -m unittest discover -s training (run by ./presubmit)"""
import unittest
from pathlib import Path

from meva_labels import match_track, parse_activities

KPF = Path(__file__).resolve().parent.parent / "fixtures/real/meva_activities_everyday.yml"


class RealKpfNames(unittest.TestCase):
    def test_everyday_activities_map(self):
        # MEVA's real act2 names: phone/talking/sitting were silently dropped (#5)
        got = {beh for beh, *_ in parse_activities(KPF)}
        self.assertEqual(got, {"phone", "talking", "sitting", "door"})


def track(x1):
    return [{"frame_index": i, "box": {"x1": x1, "y1": 100, "x2": x1 + 50, "y2": 300}} for i in range(8)]


class Matching(unittest.TestCase):
    acts = [("phone", 1, 0, 300)]
    geo = {1: {f: (100, 100, 150, 300) for f in range(300)}}

    def test_the_actor_gets_the_label(self):
        self.assertEqual(match_track(track(102), 8, self.acts, self.geo)[0], "phone")

    def test_bystander_beside_the_actor_does_not(self):
        # a person standing next to the texter at a bus stop is not texting (#5)
        self.assertIsNone(match_track(track(160), 8, self.acts, self.geo))


if __name__ == "__main__":
    unittest.main()

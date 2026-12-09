import unittest

from track_eval import score


class Score(unittest.TestCase):
    def test_recall_and_ids_per_actor(self):
        # actor 1 is followed by track 7, then track 8 (two IDs); actor 2 is never found
        a1, a2 = (0, 0, 10, 20), (100, 100, 110, 120)
        frames = [({1: a1, 2: a2}, {7: (0, 1, 10, 21)}), ({1: a1, 2: a2}, {8: (1, 0, 11, 20)})]
        self.assertEqual(score(frames), (2, 4, 2.0))

    def test_one_track_cannot_match_two_actors(self):
        near = {1: (0, 0, 10, 20), 2: (2, 0, 12, 20)}
        self.assertEqual(score([(near, {7: (1, 0, 11, 20)})])[:2], (1, 2))

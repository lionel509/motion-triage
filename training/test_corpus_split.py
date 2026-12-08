"""python -m unittest discover -s training (run by ./presubmit)"""
import unittest

from clips_to_corpus import window_tracks
from train import _is_val


def det(x):
    return {"box": {"x1": x, "y1": 0.0, "x2": x + 10, "y2": 40.0}, "det_conf": 0.9, "kps": []}


class Windows(unittest.TestCase):
    def test_long_clip_cut_into_windows_keeps_source_frame_index(self):
        # one person standing still for 10 sampled frames, 4-frame windows (#5)
        tracks = window_tracks([[det(5.0)] for _ in range(10)], 4)
        self.assertEqual([sorted(t) for t in tracks], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])


class Split(unittest.TestCase):
    def test_tracks_of_one_clip_share_a_split(self):
        # per-track hashing put one clip's tracks in both train and val (#5)
        ids = [f"meva_school_G330__20180307T092000Z-t{i}" for i in range(40)]
        self.assertEqual(len({_is_val(s) for s in ids}), 1)

    def test_cameras_filming_the_same_minute_share_a_split(self):
        ids = [f"meva_school_G{c}__20180307T0920{s:02d}Z-t0" for c in range(300, 340) for s in (0, 4)]
        self.assertEqual(len({_is_val(s) for s in ids}), 1)


if __name__ == "__main__":
    unittest.main()

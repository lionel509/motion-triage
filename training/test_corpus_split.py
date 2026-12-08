"""python -m unittest discover -s training (run by ./presubmit)"""
import unittest

from clips_to_corpus import window_tracks
from train import _is_val, _in_cuts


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


class HoldoutCuts(unittest.TestCase):
    # a test cut: school G421, 2018-03-15 14:50:00 clip, frames 6184-7084 @30 fps = 206-236 s
    cuts = [{"video": "2018-03-15.14-50-00.14-55-00.school.G421", "start_frame": 6184, "end_frame": 7084}]

    def rec(self, sid, f0, f1):
        return {"sample_id": sid, "fps_sampled": 5.0,
                "frames": [{"frame_index": f0}, None, {"frame_index": f1}]}

    def test_any_camera_filming_the_cut_window_is_held_out(self):
        # #9's test cuts leaked into training through other cameras (#5)
        other_cam = self.rec("meva_school_G299__20180315T145004Z-t3", 1000, 1100)  # 204-224 s
        self.assertTrue(_in_cuts(other_cam, self.cuts))
        # augment_clips.py copies (-dark, -rot…) are the same footage (#14 review)
        self.assertTrue(_in_cuts(self.rec("meva_school_G299-dark__20180315T145004Z-t3", 1000, 1100), self.cuts))

    def test_other_times_and_sites_stay(self):
        self.assertFalse(_in_cuts(self.rec("meva_school_G299__20180315T145004Z-t3", 0, 100), self.cuts))
        self.assertFalse(_in_cuts(self.rec("meva_bus_G331__20180315T145000Z-t1", 1000, 1100), self.cuts))
        self.assertFalse(_in_cuts(self.rec("store_cam1__20180315T145000Z-t1", 1000, 1100), self.cuts))


if __name__ == "__main__":
    unittest.main()

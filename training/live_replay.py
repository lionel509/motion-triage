"""Replay a clip against POST /live in real time (5 fps, `t` = capture time) and print
per-frame latency, how many responses carried next_1s once a person was 0.8 s old, and
the live 1 s-ahead error vs that track's actual foot point 1 s later (and vs constant
velocity), % of frame.   python -I training/live_replay.py <clip> <start_s> <dur_s> [url]
"""
import glob, subprocess, sys, tempfile, time  # noqa: E401

import numpy as np
import requests

FPS = 5
clip, ss, dur = sys.argv[1:4]
url = (sys.argv[4] if len(sys.argv) > 4 else "http://localhost:8091") + "/live"
lat, resp = [], []
with tempfile.TemporaryDirectory() as d:
    subprocess.run(["ffmpeg", "-v", "error", "-ss", ss, "-t", dur, "-i", clip, "-vf", f"fps={FPS}", f"{d}/%04d.jpg"], check=True)
    t0 = time.monotonic()
    for k, f in enumerate(sorted(glob.glob(f"{d}/*.jpg"))):
        time.sleep(max(0, t0 + k / FPS - time.monotonic()))  # real-time pacing
        t = time.monotonic() - t0
        resp.append(requests.post(url, files={"frame": open(f, "rb")}, data={"camera": f"replay-{t0}", "t": t}).json())
        lat.append((time.monotonic() - t0 - t) * 1000)

foot = {}  # track id -> [(t, x, y)]: bottom-centre of the box in each response
for r in resp:
    for tr in r["tracks"]:
        b = tr["box"]
        foot.setdefault(tr["id"], []).append((r["t"], (b[0] + b[2]) / 2, b[3]))
old = got = 0
err = ([], [])  # 1 s-ahead error: (learned, constant velocity)
for r, t in ((r, r["t"]) for r in resp):
    for tr in r["tracks"]:
        a = np.array(foot[tr["id"]])
        if t - a[0, 0] < 0.8:
            continue
        old += 1
        got += bool(tr["path"])
        if not tr["path"] or a[-1, 0] < t + 1:
            continue  # no path yet, or no actual 1 s future to score against
        at = lambda s: np.array([np.interp(s, a[:, 0], a[:, k]) for k in (1, 2)])  # noqa: E731
        now = at(t)
        for e, pred in zip(err, (tr["path"]["next_1s"], now + (now - at(t - 0.4)) * 2.5)):
            e.append(100 * np.linalg.norm(np.array(pred) - at(t + 1)))
print(f"latency ms p50 {np.percentile(lat, 50):.0f} p95 {np.percentile(lat, 95):.0f} over {len(lat)} frames (interval {1000 // FPS} ms)")
print(f"next_1s on {got}/{old} responses for tracks tracked >= 0.8 s")
print(f"live 1 s-ahead error % of frame over {len(err[0])} predictions: learned {np.mean(err[0]):.2f} vs constant-velocity {np.mean(err[1]):.2f}")

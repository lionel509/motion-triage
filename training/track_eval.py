"""Person recall and IDs per actor on 8 annotated MEVA cuts (#6), one frame at a time through /live.

Each cut is 30 s at 5 fps (fixtures/track_cuts.json). A MEVA person box in a sampled frame counts as
found when a track box overlaps it (IoU >= 0.3, one track per actor); IDs per actor = distinct track
ids that found one actor. Also p50/p95 of each request's wall time (the frame interval is 200 ms).

::

    python training/track_eval.py --clips DIR --url http://localhost:8097 --kpf-root <MEVA annotation dir>

Attribution: MEVA (Kitware/IARPA), CC BY 4.0.
"""
import argparse
import json
import statistics
from pathlib import Path

from meva_labels import iou
from theft_eval import fetch, live, meva, size

CUTS = Path(__file__).resolve().parent.parent / "fixtures/track_cuts.json"


def score(frames, thr=0.3):
    """frames: [(actors {id: box}, tracks {id: box})] -> (actor boxes found, actor boxes, mean IDs per found actor)"""
    found = total = 0
    ids = {}
    for actors, tracks in frames:
        total += len(actors)
        pairs = sorted(((iou(a, t), k, i) for k, a in actors.items() for i, t in tracks.items()), reverse=True)
        ua, ut = set(), set()
        for v, k, i in pairs:
            if v >= thr and k not in ua and i not in ut:
                ua.add(k)
                ut.add(i)
                ids.setdefault(k, set()).add(i)
                found += 1
    return found, total, sum(map(len, ids.values())) / max(len(ids), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8097")
    ap.add_argument("--clips", required=True, help="dir of the 5-minute clips (fetched here when missing)")
    ap.add_argument("--kpf-root", default="data/meva-data-repo/annotation")
    a = ap.parse_args()
    frames, ms = [], []
    for c in json.loads(CUTS.read_text()):
        clip = fetch(c["video"], Path(a.clips))
        _, types, geo = meva(c["video"], a.kpf_root)
        w, h = size(clip)
        resp, t = live(a.url, clip, c)
        ms += t
        cut = [({(c["id"], i): g[f] for i, g in geo.items() if types.get(i) == "person" and f in g},
                {tr["id"]: [v * m for v, m in zip(tr["box"], (w, h, w, h))] for tr in r["tracks"]})
               for k, r in enumerate(resp) if (f := c["start_frame"] + 6 * k)]
        frames += cut
        found, total, per = score(cut)
        print(f"{c['id']:26} recall {found}/{total} {found / max(total, 1):4.0%}  IDs/actor {per:.2f}", flush=True)
    found, total, per = score(frames)
    q = statistics.quantiles(ms, n=100)
    print(f"all: recall {found}/{total} {found / total:.1%}  IDs/actor {per:.2f}  p50 {q[49]:.0f} ms  p95 {q[94]:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Theft test set + one scorer (#9): every MEVA person_steals_object event plus ordinary cuts.

Cuts are 30 s at 5 fps (source frames at 30 fps), listed in fixtures/theft_cuts.json: a theft cut
starts 12 s before the annotated event (Sentinel's eval does the same); an ordinary cut is a
30 s window of a clip where every annotated activity is EVERYDAY and at least one is present.
Scored with one /triage call per cut; detectors: (a) route != dismiss, (b) the behaviour NN says
pickup/carrying/theft on a track in the event window (any track for ordinary cuts), (c) the
top-level ``custody`` list is non-empty (#10), (d) an ``object_removed`` event (#15): for a theft, one that
starts after the event does and overlaps the stolen object's ``object_box`` in the cut list (its first
annotated box, fractions of the frame); for an ordinary cut, any at all.

::

    aws s3 ls --no-sign-request --recursive s3://mevadata-public-01/drops-123-r13/ > /tmp/s3_list.txt
    python training/theft_eval.py --select /tmp/s3_list.txt --exclude <clips the NN trained on> ...
    python training/theft_eval.py --clips "$(mktemp -d ~/.cache/meva-theft.XXXX)" --url http://localhost:8097

Attribution: MEVA (Kitware/IARPA), CC BY 4.0.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from fetch_meva import BUCKET
from meva_labels import raw_activities

THEFT = "person_steals_object"
# Allowed in an ordinary cut. Anything else overlapping the window (pick-ups, put-downs, carrying,
# hand-offs, purchases, loading, trunks, vehicle motion, ...) keeps the window out.
EVERYDAY = {"person_talks_to_person", "person_texts_on_phone", "person_talks_on_phone",
            "person_reads_document", "person_interacts_with_laptop", "person_sits_down",
            "person_stands_up", "person_opens_facility_door", "person_closes_facility_door",
            "person_enters_scene_through_structure", "person_exits_scene_through_structure",
            "person_enters_vehicle", "person_exits_vehicle", "person_opens_vehicle_door",
            "person_closes_vehicle_door", "person_rides_bicycle", "person_embraces_person"}
NN_FLAGS = {"pickup", "carrying", "theft"}
FPS, CUT, LEAD, CLIP = 30, 30 * 30, 12 * 30, 300 * 30
CUTS_FILE = Path(__file__).resolve().parent.parent / "fixtures/theft_cuts.json"


def events(acts) -> list[tuple[int, int]]:
    return sorted({(f0, f1) for n, _, f0, f1 in acts if n == THEFT})  # one row per actor -> one per event


def cuts_for(stem, acts, per_clip=2) -> list[dict]:
    p = stem.split(".")  # date.start.end.site.camera

    def cut(kind, start, activity, **kw):
        return {"id": f"{kind}_{p[-1]}_{p[0][5:]}_{p[1][:5]}_{start // FPS}s", "kind": kind, "video": stem,
                "activity": activity, "start_frame": start, "end_frame": start + CUT, **kw}

    out = [cut("theft", max(0, f0 - LEAD), THEFT, event=[f0, f1]) for f0, f1 in events(acts)]
    ordinary = []
    for a in range(0, CLIP, CUT):
        names = {n for n, _, f0, f1 in acts if f0 < a + CUT and f1 > a}
        if names and names <= EVERYDAY:
            ordinary.append(cut("ordinary", a, "+".join(sorted(names))))
    return out + ordinary[:per_clip]  # ponytail: first windows of the clip, no per-site balancing


def select(kpf_root, s3_list, exclude, n=60, per_clip=2) -> list[dict]:
    """Every theft event, plus n ordinary cuts spread (stride) over the unseen annotated clips."""
    size = {re.sub(r"\.r13\.avi$", "", l.split()[3].rsplit("/", 1)[1]): int(l.split()[2])
            for l in Path(s3_list).read_text().splitlines()}
    seen = Path(exclude).read_text() if exclude else ""
    rows = {}
    for p in sorted(Path(kpf_root).rglob("*activities.yml")):
        stem = re.sub(r"[.-]activities\.yml$", "", p.name)
        rows[stem] = cuts_for(stem, raw_activities(p), per_clip)
    pool = [r for s, r in rows.items() if s in size and 100e6 <= size[s] <= 200e6 and s not in seen
            and sum(c["kind"] == "ordinary" for c in r) == per_clip]
    picked = pool[::max(1, len(pool) // (n // per_clip))][: n // per_clip]
    return [c for r in rows.values() for c in r if c["kind"] == "theft"] + \
           [c for r in picked for c in r if c["kind"] == "ordinary"]


def flags(r, cut) -> tuple[bool, bool, bool, bool]:
    lo, hi = 0.0, 1.0
    if "event" in cut:
        lo, hi = ((f - cut["start_frame"]) / CUT for f in cut["event"])
    nn = any(t.get("behavior") in NN_FLAGS and t["start_frac"] < hi and t["end_frac"] > lo
             for t in r.get("tracks", []))
    def hit(e):  # an ordinary cut has no event or stolen object: any event counts
        if "event" not in cut:
            return True
        a, b = e["bbox"], cut["object_box"]
        return e["t_after"] >= lo * CUT / FPS and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    return r.get("route") != "dismiss", nn, bool(r.get("custody")), any(hit(e) for e in r.get("removed", []))


def fetch(stem, clips: Path) -> Path | None:
    dest = clips / f"{stem}.r13.avi"
    if not dest.exists():
        url = f"https://{BUCKET}.s3.amazonaws.com/drops-123-r13/{stem[:10]}/{stem.split('.')[2][:2]}/{dest.name}"
        try:
            urllib.request.urlretrieve(url, f"{dest}.part")
        except OSError as e:  # not every annotated clip is in this drop
            print(f"  not fetched {stem}: {e}")
            return None
        Path(f"{dest}.part").rename(dest)
    return dest


def triage(url, clip: Path, cut) -> dict:
    import requests
    for q in (4, 8, 12, 20):  # ffmpeg q4 ~ PIL q75; step down only if 150 frames pass /triage's 64 MB limit (#8)
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["ffmpeg", "-v", "fatal", "-ss", str(cut["start_frame"] / FPS), "-t", "30", "-i", str(clip),
                            "-vf", "fps=5", "-q:v", str(q), f"{d}/%03d.jpg"], check=True)
            jpgs = [f.read_bytes() for f in sorted(Path(d).glob("*.jpg"))]
        if sum(map(len, jpgs)) < 60e6:
            break
    if q > 4:
        print(f"  {cut['id']}: sent at ffmpeg q{q} ({sum(map(len, jpgs)) / 1e6:.0f} MB), q4 is over 64 MB")
    if len(jpgs) < 145 or sum(map(len, jpgs)) >= 60e6:
        sys.exit(f"{cut['id']}: not a clean 30 s cut")
    files = [("frame", ("f.jpg", b, "image/jpeg")) for b in jpgs] + \
            [("context", (None, json.dumps({"clip_seconds": 30})))]
    r = requests.post(f"{url}/triage", files=files, timeout=900).json()
    if "error" in r:
        sys.exit(f"{cut['id']}: {r['error']}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8097")
    ap.add_argument("--clips", help="dir for the downloaded 5-minute clips (reused on re-runs)")
    ap.add_argument("--cuts", default=str(CUTS_FILE))
    ap.add_argument("--kpf-root", default="data/meva-data-repo/annotation")
    ap.add_argument("--select", metavar="S3_LIST", help="write the cut list instead of scoring")
    ap.add_argument("--exclude", help="text file naming clips the NN trained on; their stems are skipped")
    a = ap.parse_args()
    if a.select:
        cuts = select(a.kpf_root, a.select, a.exclude)
        Path(a.cuts).write_text("[\n" + ",\n".join(json.dumps(c) for c in cuts) + "\n]\n")
        print(f"{len(cuts)} cuts -> {a.cuts}")
        return 0

    ann = [p for p in Path(a.kpf_root).rglob("*activities.yml") if THEFT in p.read_text(errors="ignore")]
    n_ann = sum(len(events(raw_activities(p))) for p in ann)
    cuts = json.loads(Path(a.cuts).read_text())
    clips = {s: fetch(s, Path(a.clips)) for s in sorted({c["video"] for c in cuts})}
    cuts = [c for c in cuts if clips[c["video"]]]
    th = [c for c in cuts if c["kind"] == "theft"]
    print(f"{THEFT} events: {n_ann} in the MEVA annotations ({len(ann)} clips), {len(th)} fetched")
    got = []
    for c in cuts:
        got.append((c, flags(triage(a.url, clips[c["video"]], c), c)))
        print(f"{c['id']:34} route/NN/custody/removed {''.join('1' if x else '0' for x in got[-1][1])}", flush=True)
    names = ["(a) /triage route != dismiss", "(b) NN pickup/carrying/theft", "(c) custody-change event", "(d) object_removed"]
    t = [f for c, f in got if c["kind"] == "theft"]
    o = [f for c, f in got if c["kind"] == "ordinary"]
    print(f"{'detector':30} theft recall   ordinary flag rate (n={len(o)})")
    for i, name in enumerate(names):
        ti, oi = sum(f[i] for f in t), sum(f[i] for f in o)
        print(f"{name:30} {ti}/{len(t)} {ti / max(len(t), 1):4.0%}      {oi}/{len(o)} {oi / max(len(o), 1):4.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

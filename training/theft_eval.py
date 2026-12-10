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

A second test set (#16), scoring only: the UCF-Crime temporal test split (44 Shoplifting/Burglary/Stealing/
Robbery videos with annotated windows, plus normal videos), listed in fixtures/ucf_crime_test.json (ids and
frame windows only). The videos are read member by member out of the 103 GB zip over HTTP Range::

    python training/theft_eval.py --ucf "$(mktemp -d ~/.cache/ucf-crime.XXXX)" --url http://localhost:8097

UCF-Crime states no licence and is scraped footage: score on it, never train on it, never commit its frames.
Attribution: MEVA (Kitware/IARPA), CC BY 4.0.
"""
from __future__ import annotations

import argparse
import functools
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from fetch_meva import BUCKET
from meva_labels import _load, iou, parse_geom, raw_activities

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
UCF_FIXTURE = CUTS_FILE.with_name("ucf_crime_test.json")
UCF_ZIP = "https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip"
BAG_IOU = 0.3  # a detection counts as the stolen bag when it overlaps MEVA's box this much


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
    def hit(e):  # a cut with no annotated object box (ordinary, or a UCF window) counts any event
        if "object_box" not in cut:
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


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a URL that serves byte ranges, so zipfile can pull single members."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])

    seekable = readable = lambda self: True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if self.pos >= end:
            return b""
        data = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}), timeout=120).read()
        self.pos += len(data)
        return data


@functools.cache
def ucf_zip():
    zf = zipfile.ZipFile(RangeFile(UCF_ZIP))
    return zf, {Path(n).name: n for n in zf.namelist()}


def fetch_ucf(stem, root: Path) -> Path:
    dest = root / f"{stem}.mp4"
    if not dest.exists():
        zf, member = ucf_zip()
        with zf.open(member[dest.name]) as src, open(f"{dest}.part", "wb") as out:
            shutil.copyfileobj(src, out, 1 << 23)  # 8 MB per range request
        Path(f"{dest}.part").rename(dest)
    return dest


def ucf_cuts(stem, wins, dur) -> list[dict]:
    """A theft cut per annotated window (12 s lead, slid back if the video ends first); a normal video gets its middle 30 s."""
    last = int(dur * FPS) - CUT  # latest start that still leaves 30 s
    cut = lambda kind, start, **kw: {"id": f"{stem.removesuffix('_x264')}_{start // FPS}s", "kind": kind, "video": stem,
                                     "start_frame": start, "end_frame": start + CUT, **kw}
    if last < -FPS // 2:  # up to 0.5 s short still gives the 145+ frames /triage needs
        return []
    last = max(last, 0)
    if not wins:
        return [cut("ordinary", last // 2)]
    return [cut("theft", max(0, min(f0 - LEAD, last)), cls=re.match(r"[A-Za-z]+", stem)[0], event=[f0, f1])
            for f0, f1 in zip(wins[::2], wins[1::2])]


def ucf(root) -> tuple[list[dict], dict]:
    fx = json.loads(UCF_FIXTURE.read_text())
    cuts, clips = [], {}
    for stem, wins in {**fx["theft"], **dict.fromkeys(fx["normal"], [])}.items():
        clips[stem] = fetch_ucf(stem, Path(root))
        dur = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", clips[stem]])
        cuts += ucf_cuts(stem, wins, float(dur))
    return cuts, clips


def extract(clip: Path, cut, q=4) -> list[bytes]:
    """The cut's 30 s as 5 fps JPEGs; ffmpeg q4 ~ PIL q75."""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "fatal", "-ss", str(cut["start_frame"] / FPS), "-t", "30", "-i", str(clip),
                        "-vf", "fps=5", "-q:v", str(q), f"{d}/%03d.jpg"], check=True)
        return [f.read_bytes() for f in sorted(Path(d).glob("*.jpg"))]


def triage(url, clip: Path, cut) -> dict:
    import requests
    for q in (4, 8, 12, 20):  # step down only if 150 frames pass /triage's 64 MB limit (#8)
        jpgs = extract(clip, cut, q)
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


def report(got) -> str:
    """One row per detector, one column per theft class, all theft, and the ordinary cuts: flagged/total."""
    cols = {}
    for c, f in got:
        cols.setdefault(c.get("cls", c["kind"]), []).append(f)
        if "cls" in c:
            cols.setdefault("all theft", []).append(f)
    cols = dict(sorted(cols.items(), key=lambda kv: (kv[0] == "ordinary", kv[0])))
    names = ["(a) /triage route != dismiss", "(b) NN pickup/carrying/theft", "(c) custody-change event", "(d) object_removed"]
    rows = [("detector", [f"{k} (n={len(v)})" for k, v in cols.items()])]
    rows += [(n, [f"{(k := sum(f[i] for f in v))}/{len(v)} {k / len(v):.0%}" for v in cols.values()]) for i, n in enumerate(names)]
    return "\n".join(f"{n:30}" + "".join(f"{c:>19}" for c in cells) for n, cells in rows)


def live(url, clip: Path, cut) -> tuple[list[dict], list[float]]:
    """The cut, one frame at a time, to /live: the responses and each request's wall time in ms."""
    import requests
    out, ms, cam = [], [], f"{cut['id']}-{time.time()}"  # one camera per cut: the tracker keeps its IDs
    for k, jpg in enumerate(extract(clip, cut)):
        t0 = time.perf_counter()
        out.append(requests.post(f"{url}/live", files={"frame": ("f.jpg", jpg, "image/jpeg")},
                                 data={"camera": cam, "t": k / 5}).json())
        ms.append((time.perf_counter() - t0) * 1000)
    return out, ms


def meva(stem, root) -> tuple[list, dict, dict]:
    """A clip's MEVA activities, actor types and per-frame actor boxes (source pixels)."""
    f = lambda kind: next(Path(root).rglob(f"{stem}.{kind}.yml"))  # noqa: E731
    types = {t["types"]["id1"]: next(iter(t["types"]["cset3"])) for t in _load(f("types"))}
    return raw_activities(f("activities")), types, parse_geom(f("geom"))


def stolen_bag(cut, root) -> dict[int, tuple]:
    """Source frame -> MEVA box of the bag stolen in this theft cut's event ({} if the object is not a bag)."""
    acts, types, geo = meva(cut["video"], root)
    return next((geo[a] for n, a, f0, f1 in acts if n == THEFT and [f0, f1] == cut["event"] and types.get(a) == "bag"), {})


def size(clip: Path) -> tuple[int, int]:
    q = ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(clip)]
    return tuple(map(int, subprocess.check_output(q, text=True).strip().split(",")))


def custody_on_bag(cut, bag, r) -> bool:
    """A custody event whose object box overlaps the stolen bag's MEVA box (annotation nearest in time, within 1 s)."""
    for e in r.get("custody", []):
        f = cut["start_frame"] + e["t"] * FPS
        g = min(bag, key=lambda g: abs(g - f), default=None)
        if g is not None and abs(g - f) <= FPS and iou(e["box"], bag[g]) >= BAG_IOU:
            return True
    return False


def bag_seen(cut, bag, resp, size) -> tuple[int, int]:
    """(annotated frames of the stolen bag the detector saw, annotated frames) among a cut's /live responses."""
    w, h = size
    frames = [(bag[f], r) for k, r in enumerate(resp) if (f := cut["start_frame"] + 6 * k) in bag]
    return sum(any(iou(b, [v * m for v, m in zip(o["box"], (w, h, w, h))]) >= BAG_IOU for o in r["objects"])
               for b, r in frames), len(frames)


def score(url, cuts, clips, kpf_root=None) -> int:
    """Triage every cut and print the table; with MEVA's annotations, also how much of each stolen bag the detector saw."""
    got, bags = [], []  # bags: per MEVA theft cut with a stolen bag, (frames seen, annotated frames, custody on it)
    for c in cuts:
        r = triage(url, clips[c["video"]], c)
        got.append((c, flags(r, c)))
        print(f"{c['id']:34} route/NN/custody/removed {''.join('1' if x else '0' for x in got[-1][1])}", end="")
        if kpf_root and c["kind"] == "theft" and "cls" not in c and (bag := stolen_bag(c, kpf_root)):
            seen = bag_seen(c, bag, live(url, clips[c["video"]], c)[0], size(clips[c["video"]]))
            bags.append((*seen, custody_on_bag(c, bag, r)))
            print(f"   stolen bag seen in {seen[0]}/{seen[1]} annotated frames, custody on it {int(bags[-1][2])}", end="")
        print(flush=True)
    print(report(got))
    if bags:
        print(f"stolen bag (IoU >= {BAG_IOU} with MEVA's box): detected in {sum(b[0] for b in bags)}/{sum(b[1] for b in bags)} "
              f"annotated frames, custody on it in {sum(b[2] for b in bags)}/{len(bags)} cuts")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8097")
    ap.add_argument("--clips", help="dir for the downloaded 5-minute clips (reused on re-runs)")
    ap.add_argument("--ucf", metavar="DIR", help="score the UCF-Crime test split instead; videos cached in DIR")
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
    if a.ucf:
        cuts, clips = ucf(a.ucf)
        print(f"UCF-Crime test split: {sum(c['kind'] == 'theft' for c in cuts)} theft windows in "
              f"{len({c['video'] for c in cuts if c['kind'] == 'theft'})} videos, {sum(c['kind'] == 'ordinary' for c in cuts)} normal cuts")
        return score(a.url, cuts, clips)

    ann = [p for p in Path(a.kpf_root).rglob("*activities.yml") if THEFT in p.read_text(errors="ignore")]
    n_ann = sum(len(events(raw_activities(p))) for p in ann)
    cuts = json.loads(Path(a.cuts).read_text())
    clips = {s: fetch(s, Path(a.clips)) for s in sorted({c["video"] for c in cuts})}
    cuts = [c for c in cuts if clips[c["video"]]]
    th = [c for c in cuts if c["kind"] == "theft"]
    print(f"{THEFT} events: {n_ann} in the MEVA annotations ({len(ann)} clips), {len(th)} fetched")
    return score(a.url, cuts, clips, a.kpf_root)


if __name__ == "__main__":
    raise SystemExit(main())

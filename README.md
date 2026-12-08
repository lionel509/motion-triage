# motion-triage

Real-time human-motion analysis as a standalone service. **Pixels in,
behavioral verdicts out** — `detect → track → pose → behavior`.

Runs as its own process behind a thin API, so it can power a closed product
without entangling it: the caller speaks HTTP/gRPC and never links the model
code. That process boundary is deliberate — it's what keeps copyleft on this
side of the wire.

## See it work

Every person is detected, tracked across frames, given a 17-keypoint skeleton,
and flagged with a behavior — plus a red arrow showing head-facing direction.
All overlays are the real pipeline output, drawn frame by frame.

**Multi-person behavior flags + head direction** — one busy scene, every body
tracked and classified at once:

![multi-person behavior flags](docs/demos/v0.2_multiflag_cafeteria.gif)

**Clean tracking through a wide outdoor view:**

![walking tracked across the frame](docs/demos/v0.1_walking_tracked.gif)

> Demo footage is from the **MEVA** dataset (Kitware / IARPA, CC BY 4.0 —
> consented actors). 

## What it does

Given a short sequence of frames from a single camera, motion-triage:

1. **Detects** people and vehicles per frame (YOLO).
2. **Tracks** them across frames (IoU tracker, tolerant to short gaps / occlusion).
3. **Estimates pose** — 17-keypoint COCO skeletons per person (YOLO-pose).
4. **Classifies behavior** from each skeleton's trajectory and returns the flags
   below, plus an `ALERT` / `DISMISS` decision with a reason.

It is camera-geometry aware (operator-drawn zones / lines) and perspective-aware:
motion is measured in the subject's own body-lengths, not raw pixels, so a
distant walker and a near loiterer are never confused.

## Behavior flags

The NN's job is to describe **what a body is doing**, in under a millisecond, so
the alert decision becomes a cheap rule (`flag × zone × hour`) instead of a slow
model call. Flags graduate from *experimental* to *validated* only after they
beat the per-class accuracy gate.

Flags + held-out F1 as of **v1.1** (yolo26n-pose, ~6k labeled tracks; the
3-class core ships, multi-flag rides informational until each flag is
alert-grade):

| flag | source of labels | v1.1 F1 |
|------|------------------|---------|
| standing | displacement + real corpus | **0.95** |
| walking | displacement + real corpus | **0.92** |
| carrying | MEVA KPF annotations | **0.89**¹ |
| pickup / set-down | MEVA KPF annotations | **0.80** |
| pacing | movement-without-travel band | **0.73** |
| door interaction | targeted MEVA door pull + operator zones | **0.62**² |

¹ Carrying looked hopeless at first (F1 0.00 — nearly indistinguishable from
walking on the skeleton alone). It was a **data** problem, not a sensor one:
a targeted pull of carrying-annotated clips took it to 0.89, no object
detector needed. ² Door doubled (0.29 → 0.62) the same way — a targeted pull
of door-opening clips. Both still climb with night data (see the lighting
augmenter, `training/augment_clips.py`).

Composition is the whole point: `pacing` is benign at a storefront at noon and
an alert at 3 a.m.; `pickup` inside a package zone is theft-shaped, on a loading
dock it's a job. The NN supplies the verb; zones and hours supply the meaning.

**Suspicion scoring** makes that composition concrete and tunable without
retraining — every flag carries a weight, context multiplies it, a threshold
fires it:

```text
sus = max(flag_weight[behavior], reason_weight[reason]) × night × zone   (→ [0,1])
sus_alert = sus ≥ threshold
```

It's a plain JSON policy ([`service/sus_policy.example.json`](service/sus_policy.example.json)),
emitted per track as `sus_score` / `sus_alert`. Walking weighs `0.0` — never
suspicious on its own; a person *loitering at night* scores `1.0` and alerts,
while the same person *standing briefly* scores `0.30` and doesn't.

## Architecture

```
frames ─▶ detect ─▶ track ─▶ pose ─▶ behavior ─▶ { decision, reason, tracks[] }
          (YOLO)    (IoU)   (YOLO-pose) (rules → temporal-conv NN)
```

The behavior layer ships in two stages, same API for both:

- **heuristics:** hand-crafted keypoint features (hip vertical velocity,
  posture-height ratio, arm-extension, stride regularity, head direction) feeding
  a rule engine. No training data required; the sanity baseline forever.
- **learned:** a small temporal conv net over `[T=16, V=17, C=6]` skeleton
  sequences. If it can't beat the heuristics on the held-out gate, it isn't
  trained yet — and it doesn't ship.

## The pipeline, end to end

```bash
# 1. any folder of short clips → pose-track corpus (GPU: --device 0)
python training/clips_to_corpus.py --clips data/clips/mine --out data/corpus.jsonl --device 0

# 2. label: heuristic prelabels for the easy classes...
python training/prelabel.py --corpus data/corpus.jsonl --out data/labels.csv
#    ...and authoritative labels from MEVA's own activity annotations:
python training/meva_labels.py --corpus data/corpus.jsonl --out data/labels_meva.csv

# 3. train → ONNX + sidecars (numpy/MLX weight sidecar written too)
python training/train.py --corpus data/corpus.jsonl --labels-csv data/labels.csv \
    --out models/behavior.onnx --device cuda

# 4. SEE it: annotated video + a README-ready GIF
python training/render_demo.py --clip data/clips/mine/x.mp4 --model models/behavior.onnx \
    --out demo.mp4 --gif docs/demos/vX_scene.gif
```

Inference runs three ways from one trained model: **Rust/ort** (ONNX; CoreML on
macOS, CPU elsewhere — the production path), pure **numpy** (anywhere), or **MLX**
(Apple-silicon GPU). All cross-verified per-sample (`training/infer_mlx.py`).

## Versioned demos

Every iteration drops a demo GIF under [`docs/demos/`](docs/demos/), named
`v<major.minor>_<scene>.gif`, so the repo's history shows the model getting
better over time. The tier numbers track **capability**, not a model binary:

| tier | demo | capability shown |
|------|------|------------------|
| v0.1 | `v0.1_walking_tracked.gif` | detect → track → pose → the validated core flags (walking / standing / pacing) |
| v0.2 | `v0.2_multiflag_cafeteria.gif` | many people at once, head-direction arrows, and the first MEVA-trained flags |
| v1.0 | — | 26n-pose parity model: macro-F1 0.907, **night 0.909** (night weakness closed); deployed live + suspicion scoring |
| v1.1 | — | carrying 0.89 + pickup 0.80 — six behavior flags functional (multi-flag macro-F1 0.82). Clean demo GIFs are being regenerated with the higher-confidence pipeline; the `door` flag is weak (F1 0.62) and was phantom-firing on bright spots / low-confidence detections, now being hardened. |
| v1.2 | — | retrained on 115 MEVA clips (7.9k labeled 30 s tracks, 48 frames) with the everyday flags (talking 0.57, phone 0.53, standing 0.48, walking 0.39, sitting 0.21; carrying 0.50, pickup 0.23): macro-F1 **0.35** on a scene-held-out split (whole minutes, every camera; v1.0/v1.1 split per track, so one clip could sit in both train and val). `BEHAVIOR_BENIGN_CLASSES` lets a sure everyday read (benign mass ≥ 0.8) dismiss a soft geometry read: on held-out scenes 56% of everyday tracks dismissed, 12% of non-everyday ones wrongly. Demo cuts: 4/4 thefts still go to review; a busy gym walk-past still does too (one person in frame all 30 s reads only 23% talking). |
| v1.3 | — | same recipe on 424 MEVA clips (17.6k labeled tracks; #9's theft-test cut windows held out on every camera; scene-held-out val 1,520): macro-F1 0.33 (talking 0.55, door 0.55, phone 0.53, standing 0.50, walking 0.49); at benign mass 0.8, **8%** of non-everyday tracks wrongly dismissed (v1.2: 12%) and 61% of everyday ones dismissed. A hand-to-face channel was tried and didn't beat the 6-channel model on the same data (macro 0.337 vs 0.349, false dismissals 10% vs 7%). Demo: thefts 4/4 to review; the gym walk-past still to review (one person reads 25% talking). No theft class: MEVA's only 5 theft events are #9's test set. |
| v2.0 | — | **path estimation, live**: each person's foot point 1 s ahead + a surprise score, from one ridge layer on velocity features (`training/train_path.py`, `PATH_MODEL`). 1 s-ahead error on 78 held-out MEVA tracks: **0.27%** of frame vs 0.34% constant velocity. Runs on a live feed (`POST /live`, one frame at a time): 1.02% vs 1.36% on a 60 s real-time replay, p95 44 ms/frame at 5 fps. |

## The contract

[`docs/API.md`](docs/API.md) is the only thing callers depend on. Detector, pose
model, language, and behavior model can all change behind it without any caller
noticing. A gRPC mirror lives in [`proto/motion.proto`](proto/motion.proto).

## Why it exists

Every ingredient is open — YOLO, YOLO-pose, ST-GCN. The *assembled, deployable*
service — one that runs unattended on real outdoor CCTV and emits trustworthy
behavior verdicts — is not. Commercial platforms (Ambient.ai, Spot AI, Verkada)
keep it closed; research repos stop at benchmark numbers or frontal-webcam demos
their own authors warn don't survive the real world. This is the missing middle.

The hard part was never the models. It's the unglamorous engineering: tracking
through occlusion, pose quality at 30+ ft on a 2 MP night-mode sensor, ID
switches when two people cross, not crying wolf at 3 a.m. — and the discipline of
a gate that refuses to ship a flag that hasn't earned it.

## Data & privacy

- **Training data and footage never enter this repo** — `data/` and `models/`
  are gitignored; only curated MEVA demos live under `docs/demos/`.
- Skeleton sequences are stored without identity — action classification, not
  gait recognition. See [`docs/DATA_PLAYBOOK.md`](docs/DATA_PLAYBOOK.md).
- Commercial-licensed training corpora (MEVA, VIRAT CC BY 4.0) carry attribution;
  research-only sets (UCF-Crime, NTU) are used for evaluation only, never training.

## License

AGPL-3.0. The detection layer wraps Ultralytics YOLO (AGPL), so the whole service
inherits it. Callers that talk to it across a process boundary (HTTP / gRPC) are
**not** derivative works and carry no AGPL obligation — that boundary is the
entire point of shipping this as a service. Swap the detector for a permissive one
(RTMDet / D-FINE / RF-DETR) and this can be relicensed Apache-2.0. Full text in
[LICENSE](LICENSE).

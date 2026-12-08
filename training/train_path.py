"""Fit the v2 path predictor (ridge on velocity features, 1 s ahead).

    python -I training/train_path.py <tracks.json> <path.json> [<parity.json>]

tracks.json: [{"pts": [[t_s, x1, y1, x2, y2], ...]}, ...] in time order, frame fractions
(MEVA KF1). The last 30% is held out for the printed error; path.json is refit on all.
parity.json = two real tracks + this file's outputs, which its twin service/src/path.rs
must reproduce: change both together.
"""
import json, sys  # noqa: E401

import numpy as np

H, DT = 5, 0.2  # 1 s ahead = 5 steps of 0.2 s
PARITY = (213, 252)  # held-out tracks that actually move


def grid(pts):  # foot point (bottom-centre of the box) on a 0.2 s grid ending at the last frame
    a = np.array(pts)
    T = np.arange(a[-1, 0], a[0, 0] - 1e-6, -DT)[::-1]
    return np.c_[np.interp(T, a[:, 0], (a[:, 1] + a[:, 3]) / 2), np.interp(T, a[:, 0], a[:, 4])]


def feats(P):  # row r is step i = r + 4: v(0.4 s), v(0.8 s), v|v|*10, bias
    i = np.arange(4, len(P))
    v2, v4 = (P[i] - P[i - 2]) / 2 * H, (P[i] - P[i - 4]) / 4 * H
    return np.c_[v2, v4, v4 * np.linalg.norm(v4, axis=1, keepdims=True) * 10, np.ones(len(i))]


def fit(tracks):  # steps i < len-H have a known 1 s future
    X = np.vstack([feats(P)[: len(P) - H - 4] for P in tracks])
    Y = np.vstack([P[4 + H :] - P[4 : len(P) - H] for P in tracks])
    return np.linalg.solve(X.T @ X + np.eye(7), X.T @ Y)


def errors(P, W):  # 1 s-ahead |predicted - actual|, % of frame: (learned, constant velocity)
    X = feats(P)[: len(P) - H - 4]
    return [100 * np.linalg.norm(P[4 : len(P) - H] + F - P[4 + H :], axis=1) for F in (X @ W, X[:, :2])]


if __name__ == "__main__":
    raw = json.load(open(sys.argv[1]))
    tracks = [P for P in (grid(t["pts"]) for t in raw) if len(P) > H + 4]  # >= 1.8 s
    cut = len(tracks) * 7 // 10
    W, held = fit(tracks[:cut]), tracks[cut:]
    e = [np.concatenate(x) for x in zip(*(errors(P, W) for P in held))]
    print(f"held-out {len(held)} tracks, 1 s-ahead error % of frame: learned {e[0].mean():.2f} vs constant-velocity {e[1].mean():.2f}")
    W = fit(tracks)
    json.dump({"w": W.tolist()}, open(sys.argv[2], "w"))
    if len(sys.argv) > 3:
        out = [{"pts": raw[j]["pts"], "P": grid(raw[j]["pts"])} for j in PARITY]
        for o in out:
            o["next_1s"], o["surprise"] = (o["P"][-1] + feats(o["P"])[-1] @ W).tolist(), errors(o.pop("P"), W)[0].mean()
        json.dump({"w": W.tolist(), "tracks": out}, open(sys.argv[3], "w"))

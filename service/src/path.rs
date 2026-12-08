//! v2 path estimation: where a tracked person will stand 1 s after their last
//! frame, and how unpredictable their movement was. One linear layer (ridge on
//! velocity features) fit by `training/train_path.py` and loaded from
//! `PATH_MODEL`. Twin of that file -- change both together (parity test on
//! `fixtures/real/path_parity.json`). Time-agnostic: callers pass the capture
//! time of each frame (clip-relative for /triage, wall clock for /live).
use serde::{Deserialize, Serialize};

const H: usize = 5; // 1 s ahead = 5 grid steps
const DT: f64 = 0.2; // grid step, seconds

#[derive(Deserialize)]
pub struct PathModel {
    w: [[f64; 2]; 7],
}

#[derive(Serialize)]
pub struct PathPred {
    /// Foot point [x, y] (frame fractions) 1 s after the track's last frame.
    pub next_1s: [f64; 2],
    /// Mean 1 s-ahead error along the track, % of frame; null if it is too short.
    pub surprise: Option<f64>,
}

/// `[t seconds, x, y]` per seen frame -> positions on a 0.2 s grid that ends at
/// the last frame (np.interp semantics).
fn grid(foot: &[[f64; 3]]) -> Vec<[f64; 2]> {
    if foot.len() < 2 {
        return vec![];
    }
    let (t0, t1) = (foot[0][0], foot[foot.len() - 1][0]);
    let n = ((t1 - t0 + 1e-6) / DT).ceil() as usize;
    (0..n)
        .map(|j| {
            let t = t1 - (n - 1 - j) as f64 * DT;
            let k = foot.partition_point(|f| f[0] <= t).clamp(1, foot.len() - 1) - 1;
            let (a, b) = (foot[k], foot[k + 1]);
            let f = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
            [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])]
        })
        .collect()
}

impl PathModel {
    pub fn load(path: &str) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
    }

    /// `foot` = one `[t seconds, x, y]` per seen frame. None under 0.8 s.
    pub fn predict(&self, foot: &[[f64; 3]]) -> Option<PathPred> {
        let p = grid(foot);
        let n = p.len();
        if n < 5 {
            return None;
        }
        // Position 1 s after step i: p[i] + [v0.4, v0.8, v0.8*|v0.8|*10, 1] @ w.
        let next = |i: usize| {
            let v = |d: usize| [0, 1].map(|c| (p[i][c] - p[i - d][c]) / d as f64 * H as f64);
            let (v2, v4) = (v(2), v(4));
            let m = v4[0].hypot(v4[1]) * 10.0;
            let f = [v2[0], v2[1], v4[0], v4[1], v4[0] * m, v4[1] * m, 1.0];
            [0, 1].map(|c| p[i][c] + f.iter().zip(&self.w).map(|(f, w)| f * w[c]).sum::<f64>())
        };
        let errs: Vec<f64> = (4..n - H)
            .map(|i| (next(i), p[i + H]))
            .map(|(q, a)| 100.0 * (q[0] - a[0]).hypot(q[1] - a[1]))
            .collect();
        let r = |x: f64| (x * 1e4).round() / 1e4;
        Some(PathPred {
            next_1s: next(n - 1).map(r),
            surprise: (!errs.is_empty()).then(|| r(errs.iter().sum::<f64>() / errs.len() as f64)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python (`training/train_path.py`) wrote the weights and the expected
    /// outputs for two real MEVA tracks; Rust must reproduce them.
    #[test]
    fn matches_python_train_path_py() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../fixtures/real/path_parity.json"
        );
        let text = std::fs::read_to_string(path).expect("fixtures/real/path_parity.json missing");
        let model: PathModel = serde_json::from_str(&text).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for t in v["tracks"].as_array().unwrap() {
            let foot: Vec<[f64; 3]> = t["pts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let p: Vec<f64> = p
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect();
                    [p[0], (p[1] + p[3]) / 2.0, p[4]]
                })
                .collect();
            let got = model.predict(&foot).expect("track long enough");
            for k in 0..2 {
                let want = t["next_1s"][k].as_f64().unwrap();
                assert!(
                    (got.next_1s[k] - want).abs() < 1e-4,
                    "next_1s[{k}]: rust={} python={want}",
                    got.next_1s[k]
                );
            }
            let want = t["surprise"].as_f64().unwrap();
            let s = got.surprise.expect("track has a 1 s future");
            assert!((s - want).abs() < 1e-4, "surprise: rust={s} python={want}");
        }
    }

    #[test]
    fn short_track_has_no_path() {
        let m = PathModel { w: [[0.0; 2]; 7] };
        let foot: Vec<[f64; 3]> = (0..4).map(|k| [k as f64 * 0.2, 0.5, 0.5]).collect();
        assert!(
            m.predict(&foot).is_none(),
            "0.6 s track: fewer than 5 grid points"
        );
    }
}

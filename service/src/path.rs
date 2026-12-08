#[cfg(test)]
mod tests {
    use super::*;

    /// Python (`training/train_path.py`) wrote the weights and the expected
    /// outputs for two real MEVA tracks; Rust must reproduce them.
    #[test]
    fn matches_python_train_path_py() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/real/path_parity.json");
        let text = std::fs::read_to_string(path).expect("fixtures/real/path_parity.json missing");
        let model: PathModel = serde_json::from_str(&text).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for t in v["tracks"].as_array().unwrap() {
            let foot: Vec<[f64; 3]> = t["pts"].as_array().unwrap().iter().map(|p| {
                let p: Vec<f64> = p.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
                [p[0], (p[1] + p[3]) / 2.0, p[4]]
            }).collect();
            let got = model.predict(&foot).expect("track long enough");
            for k in 0..2 {
                let want = t["next_1s"][k].as_f64().unwrap();
                assert!((got.next_1s[k] as f64 - want).abs() < 1e-4, "next_1s[{k}]: rust={} python={want}", got.next_1s[k]);
            }
            let want = t["surprise"].as_f64().unwrap();
            let s = got.surprise.expect("track has a 1 s future") as f64;
            assert!((s - want).abs() < 1e-4, "surprise: rust={s} python={want}");
        }
    }

    #[test]
    fn short_track_has_no_path() {
        let m = PathModel { w: [[0.0; 2]; 7] };
        let foot: Vec<[f64; 3]> = (0..4).map(|k| [k as f64 * 0.2, 0.5, 0.5]).collect();
        assert!(m.predict(&foot).is_none(), "0.6 s track: fewer than 5 grid points");
    }
}

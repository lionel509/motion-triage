//! Object custody (#10): carried objects (bags, laptops) are tracked like people,
//! each gets an owner, and a custody change is the one moment worth a paid model.
use serde::Serialize;

use crate::Track;

#[derive(Serialize, Debug)]
pub struct Custody {
    #[serde(rename = "type")]
    kind: &'static str,
    pub object: usize,
    pub cls: &'static str,
    pub owner: usize,
    pub taker: usize,
    pub t: f64,
}

pub fn detect(_tracks: &[Track], _n_frames: usize, _time: impl Fn(usize) -> f64) -> Vec<Custody> {
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{identity, Det, PERSON_CLASS};

    const BACKPACK: usize = 24;
    const T: fn(usize) -> f64 = |f| f as f64 / 5.0;

    /// Synthetic track: `at(frame)` gives the center while seen. Person boxes are
    /// 120x300, objects 40x40, so a person's "near" margin is ~90 px.
    fn trk(id: usize, cls: usize, frames: std::ops::RangeInclusive<usize>, at: impl Fn(usize) -> (f32, f32)) -> Track {
        let (w, h) = if cls == PERSON_CLASS { (120.0, 300.0) } else { (40.0, 40.0) };
        let boxes: Vec<Det> = frames.clone().map(|f| {
            let (cx, cy) = at(f);
            Det { x1: cx - w / 2.0, y1: cy - h / 2.0, x2: cx + w / 2.0, y2: cy + h / 2.0, score: 0.9, cls }
        }).collect();
        let n = boxes.len();
        Track { id, cls, first_frame: *frames.start(), last_frame: *frames.end(),
            first: boxes[0], last: boxes[n - 1],
            centers: boxes.iter().map(|d| (d.cx(), d.cy())).collect(), heights: vec![h; n],
            frame_idxs: frames.collect(), boxes, color_sigs: vec![identity::ColorSig::default(); n],
            split_from: None, split_by: None }
    }

    // Owner A has the bag frames 0-9, thief B joins at 8 and carries it off from
    // frame 15. B is near the bag for more frames than A over its whole life, so
    // the owner must come from before the change, not from the lifetime total.
    fn theft(bag_last: usize) -> Vec<Track> {
        let owner = trk(1, PERSON_CLASS, 0..=9, |_| (500.0, 500.0));
        let bag = trk(5, BACKPACK, 0..=bag_last, |f| (520.0 + 40.0 * f.saturating_sub(14) as f32, 600.0));
        let thief = trk(2, PERSON_CLASS, 8..=29, |f| (600.0 + 40.0 * f.saturating_sub(14) as f32, 500.0));
        vec![owner, bag, thief]
    }

    #[test]
    fn owner_is_who_had_it_first_and_taker_is_the_other() {
        let ev = detect(&theft(29), 40, T);
        assert_eq!(ev.len(), 1, "{ev:?}");
        let e = &ev[0];
        assert_eq!((e.object, e.cls, e.owner, e.taker), (5, "backpack", 1, 2));
        assert!((e.t - 3.0).abs() < 1e-9, "t {}", e.t);
    }

    #[test]
    fn custody_change_when_object_vanishes_next_to_non_owner() {
        let ev = detect(&theft(14), 40, T);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert_eq!((ev[0].owner, ev[0].taker), (1, 2));
    }

    // Owner carries the bag off while B stands next to it: nothing changed hands.
    #[test]
    fn no_event_when_owner_picks_it_up() {
        let owner = trk(1, PERSON_CLASS, 0..=29, |f| (500.0 + 40.0 * f.saturating_sub(14) as f32, 500.0));
        let bag = trk(5, BACKPACK, 0..=29, |f| (520.0 + 40.0 * f.saturating_sub(14) as f32, 600.0));
        let bystander = trk(2, PERSON_CLASS, 5..=29, |_| (600.0, 500.0));
        assert!(detect(&[owner, bag, bystander], 40, T).is_empty());
    }
}

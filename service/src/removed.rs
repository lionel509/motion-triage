//! Removed-object alert (#15): no detector class needed. A background block that was stable, then
//! changes right after a person's box covered it and stays changed, means something was taken (or left).
use image::RgbImage;
use serde::Serialize;

use crate::Det;

#[derive(Serialize, Debug)]
pub struct Removed {
    #[serde(rename = "type")]
    kind: &'static str,
    pub bbox: [f32; 4],
    pub person: usize,
    pub t_before: f64,
    pub t_after: f64,
}

#[derive(Default)]
pub struct Bg {}

impl Bg {
    /// One frame at time `t`; `boxes` are this frame's tracked person/vehicle boxes with track ids.
    pub fn step(&mut self, _img: &RgbImage, _boxes: &[(usize, Det)], _t: f64) -> Vec<Removed> { vec![] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PERSON_CLASS;
    use image::Rgb;

    /// 240x135 frames (one pixel per block): gray floor with a bright 10x10 "object" until frame `gone`.
    fn run(person: Option<(usize, usize)>, gone: usize) -> Vec<Removed> {
        let (mut bg, mut out) = (Bg::default(), vec![]);
        for f in 0..90 {
            let img = RgbImage::from_fn(240, 135, |x, y| {
                if f < gone && (100..110).contains(&x) && (60..70).contains(&y) { Rgb([220, 220, 220]) } else { Rgb([100, 100, 100]) }
            });
            let on = person.is_some_and(|(a, b)| (a..b).contains(&f));
            let boxes: Vec<_> = on.then(|| (7, Det { x1: 90.0, y1: 20.0, x2: 125.0, y2: 80.0, score: 0.9, cls: PERSON_CLASS })).into_iter().collect();
            out.extend(bg.step(&img, &boxes, f as f64 / 5.0));
        }
        out
    }

    #[test]
    fn object_gone_after_a_person_walked_over_it() {
        let ev = run(Some((20, 25)), 25);
        assert_eq!(ev.len(), 1, "{ev:?}");
        let e = &ev[0];
        assert_eq!(e.person, 7);
        assert!(e.bbox[0] < 110.0 / 240.0 && e.bbox[2] > 100.0 / 240.0 && e.bbox[1] < 70.0 / 135.0 && e.bbox[3] > 60.0 / 135.0, "{e:?}");
        assert!(e.t_before < 4.0 && e.t_after > 5.0, "{e:?}");
    }

    #[test]
    fn nothing_when_no_person_was_there() {
        assert!(run(None, 25).is_empty());
    }
}

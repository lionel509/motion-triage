//! Removed-object alert (#15): no detector class needed. A background block that was stable, then
//! changes right after a person's box covered it and stays changed, means something was taken (or left).
use image::RgbImage;
use serde::Serialize;

use crate::{Det, PERSON_CLASS};

const GW: usize = 240; // the frame is averaged down to GW x GH blocks (8 px at 1080p)
const GH: usize = 135;
const THR: f32 = 90.0; // summed |dRGB| of a block vs its background that counts as changed
const TAU: f64 = 10.0; // seconds the background takes to follow lighting drift
const MARGIN: f32 = 0.1; // person/vehicle boxes are grown by this fraction of their size
const HOLD: f64 = 3.0; // seconds a change must last
const GAP: f64 = 1.0; // the change must start this soon after a person's box left the block
const WARM: f64 = 3.0; // the region must have matched the background this long after the stream began
const BLOCKS: std::ops::RangeInclusive<usize> = 30..=400; // object-sized: not noise, not a door

#[derive(Serialize, Debug)]
pub struct Removed {
    #[serde(rename = "type")]
    kind: &'static str,
    pub bbox: [f32; 4], // x1 y1 x2 y2, fractions of the frame: crop the same box before and after
    pub person: usize,  // track whose box last covered the region
    pub t_before: f64,  // when the region last looked like the background
    pub t_after: f64,   // when the change had lasted HOLD
}

#[derive(Clone, Default)]
struct Cell { bg: [f32; 3], ok: bool, since: Option<f64>, hit: Option<(f64, usize)>, clean: f64 }

/// Per-camera background: a slow average of each block, learned only where no person/vehicle box is.
#[derive(Default)]
pub struct Bg { cells: Vec<Cell>, last: f64, t0: f64 }

impl Bg {
    /// One frame at time `t`; `boxes` are this frame's tracked person/vehicle boxes with track ids.
    pub fn step(&mut self, img: &RgbImage, boxes: &[(usize, Det)], t: f64) -> Vec<Removed> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        if self.cells.is_empty() { (self.cells, self.t0) = (vec![Cell::default(); GW * GH], t); }
        let a = ((t - self.last) / TAU).clamp(0.0, 1.0) as f32;
        self.last = t;
        let (mut sum, mut n) = (vec![[0f32; 3]; GW * GH], vec![0f32; GW * GH]);
        for (x, y, p) in img.enumerate_pixels() {
            let k = y as usize * GH / h * GW + x as usize * GW / w;
            for c in 0..3 { sum[k][c] += p[c] as f32; }
            n[k] += 1.0;
        }
        let mut covered = vec![false; GW * GH];
        for (id, d) in boxes {
            let (mx, my) = (MARGIN * (d.x2 - d.x1), MARGIN * (d.y2 - d.y1));
            let cells = |lo: f32, hi: f32, g: usize, px: usize| ((lo / px as f32 * g as f32).max(0.0) as usize)..((hi / px as f32 * g as f32).ceil().max(0.0) as usize).min(g);
            for gy in cells(d.y1 - my, d.y2 + my, GH, h) {
                for gx in cells(d.x1 - mx, d.x2 + mx, GW, w) {
                    covered[gy * GW + gx] = true;
                    if d.cls == PERSON_CLASS { self.cells[gy * GW + gx].hit = Some((t, *id)); }
                }
            }
        }
        for (k, c) in self.cells.iter_mut().enumerate() {
            let cur = sum[k].map(|v| v / n[k].max(1.0));
            if covered[k] { c.since = None; continue; }
            let d: f32 = (0..3).map(|i| (cur[i] - c.bg[i]).abs()).sum();
            if !c.ok || d < THR {
                c.bg = if c.ok { std::array::from_fn(|i| c.bg[i] + a * (cur[i] - c.bg[i])) } else { cur };
                (c.ok, c.since, c.clean) = (true, None, t);
            } else if t - *c.since.get_or_insert(t) >= HOLD && !c.since.zip(c.hit).is_some_and(|(s, (hit, _))| s - hit <= GAP) {
                // changed for good and no person just left it: the scene changed (lights, parked car), learn it
                (c.bg, c.since, c.clean) = (cur, None, t);
            }
        }
        // Changed blocks that started right after a person left; a blob is reported once all of it has held.
        let cand: Vec<bool> = self.cells.iter().map(|c| c.since.zip(c.hit).is_some_and(|(s, (hit, _))| s - hit <= GAP)).collect();
        let fresh = |k: usize| Cell { bg: sum[k].map(|v| v / n[k].max(1.0)), ok: true, clean: t, ..Default::default() };
        let mut seen = vec![false; GW * GH];
        let mut out = vec![];
        for s in (0..cand.len()).filter(|&k| cand[k]) {
            if std::mem::replace(&mut seen[s], true) { continue; }
            let mut blob = vec![s];
            let mut i = 0;
            while i < blob.len() {
                let k = blob[i];
                i += 1;
                let (x, y) = (k % GW, k / GW);
                let next = [(x > 0).then(|| k - 1), (x + 1 < GW).then(|| k + 1), (y > 0).then(|| k - GW), (y + 1 < GH).then(|| k + GW)];
                for j in next.into_iter().flatten().filter(|&j| cand[j] && !std::mem::replace(&mut seen[j], true)) { blob.push(j); }
            }
            if blob.len() < *BLOCKS.start() || !blob.iter().all(|&k| t - self.cells[k].since.unwrap_or(t) >= HOLD) { continue; }
            if blob.len() > *BLOCKS.end() { // too big for an object: the scene changed, learn it
                for &k in &blob { self.cells[k] = fresh(k); }
                continue;
            }
            let (xs, ys): (Vec<_>, Vec<_>) = blob.iter().map(|&k| (k % GW, k / GW)).unzip();
            let (x1, y1) = (*xs.iter().min().unwrap(), *ys.iter().min().unwrap());
            let (x2, y2) = (*xs.iter().max().unwrap() + 1, *ys.iter().max().unwrap() + 1);
            // a person still next to it: shadow, reflection or an undetected limb, not a taken object
            if (y1.saturating_sub(1)..(y2 + 1).min(GH)).any(|y| (x1.saturating_sub(1)..(x2 + 1).min(GW)).any(|x| covered[y * GW + x])) { continue; }
            let t_before = blob.iter().map(|&k| self.cells[k].clean).fold(f64::MAX, f64::min);
            if t_before - self.t0 < WARM { continue; }
            let person = blob.iter().filter_map(|&k| self.cells[k].hit).max_by(|a, b| a.0.total_cmp(&b.0)).map_or(0, |h| h.1);
            out.push(Removed { kind: "object_removed", bbox: [x1 as f32 / GW as f32, y1 as f32 / GH as f32, x2 as f32 / GW as f32, y2 as f32 / GH as f32], person, t_before, t_after: t });
            for &k in &blob { self.cells[k] = fresh(k); }
        }
        out
    }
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

    #[test]
    fn a_scene_change_is_learned_not_blamed_on_the_next_person() {
        // the whole frame brightens at 5 s (lights on, day/night switch); a person crosses it at 12 s
        let (mut bg, mut out) = (Bg::default(), vec![]);
        for f in 0..100 {
            let v = if f < 25 { 100 } else { 200 };
            let img = RgbImage::from_pixel(240, 135, Rgb([v, v, v]));
            let boxes: Vec<_> = (60..65).contains(&f).then(|| (7, Det { x1: 100.0, y1: 60.0, x2: 110.0, y2: 80.0, score: 0.9, cls: PERSON_CLASS })).into_iter().collect();
            out.extend(bg.step(&img, &boxes, f as f64 / 5.0));
        }
        assert!(out.is_empty(), "{out:?}");
    }
}

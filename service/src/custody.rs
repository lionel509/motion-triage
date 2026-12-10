//! Object custody (#10): carried objects (bags, laptops) are tracked like people,
//! each gets an owner, and a custody change is the one moment worth a paid model.
use std::cmp::Reverse;

use image::{imageops, GrayImage, RgbImage};
use serde::Serialize;

use crate::{Det, Track, MAX_GAP, PERSON_CLASS};

// COCO has no "box" class; boxes stay invisible until a detector has one.
const CARRIED: [(usize, &str); 4] = [(24, "backpack"), (26, "handbag"), (28, "suitcase"), (63, "laptop")];
pub const CONF: f32 = 0.10; // bags are small and dark; the person floor of 0.30 hides most of them
const MIN_SEEN: usize = 4; // shorter object tracks are detector flicker
const MOVE: f32 = 0.3; // object heights per frame that count as moving
const HOLD: usize = 2; // seen frames a change must last before it fires
const SHIFT: f32 = 0.15; // box sizes an object at rest may jitter per frame: under MOVE, so following never reads as moving
const NCC: f32 = 0.7; // correlation with the template that still counts as the same object
const FLAT: f32 = 8.0; // gray std below this is a blank patch, which matches anything

/// TRACK_OBJECTS=1: follow a carried object by its pixels through the frames the detector misses (#17).
pub fn on() -> bool { std::env::var("TRACK_OBJECTS").as_deref() == Ok("1") }

fn gray(img: &RgbImage, b: [f32; 4]) -> (GrayImage, u32, u32) {
    let (x, y) = (b[0].max(0.0) as u32, b[1].max(0.0) as u32);
    let (w, h) = ((b[2].max(0.0) as u32).min(img.width()).saturating_sub(x), (b[3].max(0.0) as u32).min(img.height()).saturating_sub(y));
    (imageops::grayscale(&imageops::crop_imm(img, x, y, w, h).to_image()), x, y)
}

/// Two sightings of an object that stayed put: a patch cut from the second is the object at rest.
pub fn rest(a: &Det, b: &Det) -> bool { dist(a, b) < SHIFT * b.h() }

/// The template a missed object is followed by: its box, in gray.
pub fn patch(img: &RgbImage, b: &Det) -> GrayImage { gray(img, [b.x1, b.y1, b.x2, b.y2]).0 }

/// `tpl` (cut from box `b`) matched against the window around `b`: the object's box there if the best
/// normalized cross-correlation is at least NCC. Sampled on a ~16x16 grid, so a big bag stays cheap.
pub fn follow(img: &RgbImage, tpl: &GrayImage, b: &Det) -> Option<Det> {
    let (tw, th) = tpl.dimensions();
    let (mx, my) = (SHIFT * tw as f32, SHIFT * th as f32);
    let (win, ox, oy) = gray(img, [b.x1 - mx, b.y1 - my, b.x2 + mx, b.y2 + my]);
    let k = (tw.min(th) / 16).max(1) as usize;
    let pts: Vec<(u32, u32)> = (0..th).step_by(k).flat_map(|y| (0..tw).step_by(k).map(move |x| (x, y))).collect();
    let n = pts.len() as f32;
    let t: Vec<f32> = pts.iter().map(|&(x, y)| tpl.get_pixel(x, y)[0] as f32).collect();
    let tm = t.iter().sum::<f32>() / n;
    let tv: f32 = t.iter().map(|v| (v - tm).powi(2)).sum();
    if pts.is_empty() || win.width() < tw || win.height() < th || (tv / n).sqrt() < FLAT { return None; }
    let ncc = |dx: u32, dy: u32| {
        let w: Vec<f32> = pts.iter().map(|&(x, y)| win.get_pixel(dx + x, dy + y)[0] as f32).collect();
        let wm = w.iter().sum::<f32>() / n;
        let (cov, wv) = t.iter().zip(&w).fold((0.0, 0.0), |(c, v), (a, b)| (c + (a - tm) * (b - wm), v + (b - wm).powi(2)));
        cov / (tv * wv).sqrt().max(1e-6)
    };
    let (score, dx, dy) = (0..=win.height() - th).flat_map(|dy| (0..=win.width() - tw).map(move |dx| (dx, dy)))
        .map(|(dx, dy)| (ncc(dx, dy), dx, dy)).max_by(|a, b| a.0.total_cmp(&b.0))?;
    let (x1, y1) = ((ox + dx) as f32, (oy + dy) as f32);
    (score >= NCC).then(|| Det { x1, y1, x2: x1 + tw as f32, y2: y1 + th as f32, ..*b })
}

pub fn is_carried(cls: usize) -> bool { CARRIED.iter().any(|&(c, _)| c == cls) }

#[derive(Serialize, Debug)]
pub struct Custody {
    #[serde(rename = "type")]
    kind: &'static str,
    pub object: usize,
    pub cls: &'static str,
    pub owner: usize,
    pub taker: usize,
    pub t: f64,
    #[serde(rename = "box")]
    box_: [f32; 4], // the object at t: x1, y1, x2, y2 in pixels
}

fn at(t: &Track, f: usize) -> Option<&Det> { t.frame_idxs.binary_search(&f).ok().map(|k| &t.boxes[k]) }
fn dist(a: &Det, b: &Det) -> f32 { (a.cx() - b.cx()).hypot(a.cy() - b.cy()) }

/// Object center inside the person box grown by 0.2 of the person's height.
fn near(o: &Det, p: &Det) -> bool {
    let m = 0.2 * p.h();
    (p.x1 - m..=p.x2 + m).contains(&o.cx()) && (p.y1 - m..=p.y2 + m).contains(&o.cy())
}

/// One event per carried-object track. Owner = the person next to it most often
/// in at least half of its first half (earlier arrival wins a tie), so a thief who carries it
/// longer afterwards can't take the title. Change = it moves, or its track ends
/// before the clip does, with a non-owner next to it and the owner not.
/// `time` maps a frame index to seconds.
pub fn detect(tracks: &[Track], n_frames: usize, time: impl Fn(usize) -> f64) -> Vec<Custody> {
    let people: Vec<&Track> = tracks.iter().filter(|t| t.cls == PERSON_CLASS).collect();
    let mut out = Vec::new();
    for o in tracks.iter().filter(|t| is_carried(t.cls) && t.boxes.len() >= MIN_SEEN) {
        let n = o.boxes.len();
        let near_at = |p: &Track, k: usize| at(p, o.frame_idxs[k]).is_some_and(|b| near(&o.boxes[k], b));
        let half = n.div_ceil(2);
        let Some((_, owner)) = people.iter()
            .map(|&p| ((0..half).filter(|&k| near_at(p, k)).count(), p))
            .filter(|&(c, _)| c >= 2 && 2 * c >= half)
            .max_by_key(|&(c, p)| (c, Reverse(p.first_frame))) else { continue };
        // The nearest non-owner next to the object at its k-th sighting, if the owner isn't.
        let taker = |k: usize| {
            if near_at(owner, k) { return None; }
            let d = |p: &&Track| dist(&o.boxes[k], at(p, o.frame_idxs[k]).unwrap());
            people.iter().filter(|p| p.id != owner.id && near_at(p, k)).min_by(|a, b| d(a).total_cmp(&d(b)))
        };
        let moved = |k: usize| dist(&o.boxes[k], &o.boxes[k - 1])
            > MOVE * o.boxes[k].h() * (o.frame_idxs[k] - o.frame_idxs[k - 1]) as f32;
        let mut run = 0;
        let moving = (1..n).find_map(|k| {
            run = if moved(k) && taker(k).is_some() { run + 1 } else { 0 };
            (run == HOLD).then(|| (k + 1 - HOLD, taker(k)))
        });
        let gone = || (o.last_frame + MAX_GAP + 1 < n_frames && (n - HOLD..n).all(|k| taker(k).is_some())).then(|| (n - 1, taker(n - 1)));
        if let Some((k, Some(p))) = moving.or_else(gone) {
            out.push(Custody { kind: "custody_change", object: o.id, cls: CARRIED.iter().find(|c| c.0 == o.cls).unwrap().1,
                owner: owner.id, taker: p.id, t: time(o.frame_idxs[k]),
                box_: { let b = &o.boxes[k]; [b.x1, b.y1, b.x2, b.y2] } });
        }
    }
    out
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
            split_from: None, split_by: None, tpl: None }
    }

    // Followed by patch, not detector (#17): a textured bag on a textured floor, seen by the detector in
    // a few frames only, must keep its track (and ID) through the frames it is missed.
    fn noise(x: u32, y: u32, seed: u32) -> u8 {
        ((x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ seed.wrapping_mul(83492791)).wrapping_mul(2654435761) >> 24) as u8
    }
    const BAG_AT: (u32, u32) = (150, 100); // 40x40 top-left
    fn scene(bag: bool) -> image::RgbImage {
        image::RgbImage::from_fn(320, 240, |x, y| {
            let on_bag = bag && (BAG_AT.0..BAG_AT.0 + 40).contains(&x) && (BAG_AT.1..BAG_AT.1 + 40).contains(&y);
            image::Rgb([noise(x, y, on_bag as u32); 3])
        })
    }
    fn bag_det() -> Det { Det { x1: 150.0, y1: 100.0, x2: 190.0, y2: 140.0, score: 0.9, cls: BACKPACK } }
    fn run(n: usize, seen: impl Fn(usize) -> bool, present: impl Fn(usize) -> bool, extra: &[(usize, Vec<Det>)]) -> (Vec<Track>, Vec<Custody>) {
        let imgs: Vec<_> = (0..n).map(|f| scene(present(f))).collect();
        let dets: Vec<Vec<Det>> = (0..n).map(|f| {
            let mut v: Vec<Det> = if seen(f) { vec![bag_det()] } else { vec![] };
            v.extend(extra.iter().filter(|e| e.0 == f).flat_map(|e| e.1.clone()));
            v
        }).collect();
        let tracks = crate::track(&dets, &[], &identity::IdentityConfig::default(), false, &imgs);
        let ev = detect(&tracks, n, T);
        (tracks, ev)
    }

    #[test]
    fn missed_object_keeps_its_track_and_id() {
        let (tracks, _) = run(30, |f| f < 4 || (20..24).contains(&f), |_| true, &[]);
        assert_eq!(tracks.len(), 1, "one bag, not one track per detector run");
        assert_eq!(tracks[0].frame_idxs, (0..30).collect::<Vec<_>>());
    }

    #[test]
    fn followed_object_is_dropped_when_its_patch_is_gone() {
        let (tracks, _) = run(30, |f| f < 4, |f| f < 10, &[]);
        assert_eq!((tracks.len(), tracks[0].last_frame), (1, 9));
    }

    // A box that moved between sightings is a carried bag, not one at rest: its patch is the floor it left
    // behind, which would match for ever. Only a bag seen to stay put is followed.
    #[test]
    fn moving_object_is_not_followed() {
        let moving = |f: usize| Det { x1: 150.0 - 20.0 * f as f32, x2: 190.0 - 20.0 * f as f32, ..bag_det() };
        let imgs: Vec<_> = (0..30).map(|_| scene(true)).collect();
        let dets: Vec<Vec<Det>> = (0..30).map(|f| if f < 4 { vec![moving(f)] } else { vec![] }).collect();
        let tracks = crate::track(&dets, &[], &identity::IdentityConfig::default(), false, &imgs);
        assert_eq!((tracks.len(), tracks[0].last_frame), (1, 3));
    }

    // The patch is the last resort, after both of the tracker's passes: a detection the bag's track can
    // reach by distance (it jumped past its old box) is the same bag, not a second one beside the followed patch.
    #[test]
    fn detection_beats_patch_when_both_could_claim_the_track() {
        let jumped = Det { x1: 195.0, x2: 235.0, ..bag_det() };
        let imgs: Vec<_> = (0..6).map(|_| scene(true)).collect();
        let dets: Vec<Vec<Det>> = (0..6).map(|f| vec![if f == 4 { jumped } else { bag_det() }]).collect();
        let tracks = crate::track(&dets, &[], &identity::IdentityConfig::default(), false, &imgs);
        assert_eq!(tracks.len(), 1, "one bag");
        assert_eq!(tracks[0].boxes[4].x1, 195.0);
    }

    // The owner stands at the bag for frames 0-9, a thief walks up at 20 and the bag is gone from 25; the
    // detector only ever saw it in frames 0-3, so without the patch it ends at 3 with nobody around.
    #[test]
    fn followed_object_that_vanishes_next_to_a_non_owner_is_a_custody_change() {
        let person = |cx: f32| Det { x1: cx - 30.0, y1: 45.0, x2: cx + 30.0, y2: 195.0, score: 0.9, cls: PERSON_CLASS };
        let extra: Vec<(usize, Vec<Det>)> = (0..40).map(|f| (f, if f < 10 { vec![person(150.0)] } else if f >= 20 { vec![person(190.0)] } else { vec![] })).collect();
        let (tracks, ev) = run(40, |f| f < 4, |f| f < 25, &extra);
        let id = |first| tracks.iter().find(|t| t.cls == PERSON_CLASS && t.first_frame == first).unwrap().id;
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert_eq!((ev[0].owner, ev[0].taker), (id(0), id(20)));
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
    fn event_carries_the_objects_box_at_that_moment() {
        // the bag starts moving at frame 15 (center x 560, 40x40)
        assert_eq!(detect(&theft(29), 40, T)[0].box_, [540.0, 580.0, 580.0, 620.0]);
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

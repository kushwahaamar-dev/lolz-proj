# Hand evaluation

What the real hand model does on real pictures and video, and the settings in `src/hands.js` that came from it. Every number comes from the scripts in this folder. The pictures and videos stay out of the repository.

## Data

| Source | Licence | Used for |
|---|---|---|
| ASL-HG (Hugging Face), 10 signers | CC-BY-4.0 | crossed (R), two (U), V, open (B, 5, 4) and every other letter as a negative. 15,000 pictures, each at 4 sizes |
| HaGRID (Hugging Face, via cj-mills), 8,577 pictures | CC-BY-SA-4.0 | V (peace), open (palm, stop), two (two_up) and about 15 negative gestures |
| Wikimedia Commons videos of people signing | CC-BY, CC-BY-SA, public domain, CC0 | 7.7 minutes, 645 hand-seconds: dropouts, left/right labels, jitter |
| Wikimedia Commons pictures of pointing fingers | the same | `aim.z`, 34 labelled pictures |

The model is MediaPipe tasks-vision 1.5.0 with `hand_landmarker.task` (Apache-2.0). Version 0.10.18 gives the same landmarks (median difference 6e-6) and is 12% faster per picture on this Mac, but it cannot run in a module worker without a bundler. 1.5.0 was chosen for that and because it ships its licence files.

ASL-HG pictures are padded onto a 640x480 frame. Hand plus wrist is 0.2, 0.3, 0.45 or 0.7 of the frame height. Each picture is played as a still sequence (30 Hz, 600 ms) through `createHands`, and the pose at the end counts. H, K, P, 2, 3 and HaGRID three are not scored, because the same fingers are a two or a V there.

Odd-numbered signers were the tuning half and even-numbered the held-out half (HaGRID: by picture parity, so the same person can be on both sides). `FOLD=swap` turns this round.

## Poses, held-out half

| Pose | Found | Right | False alarms | Notes |
|---|---|---|---|---|
| crossed | 63.8% | 34.0% | 0.2% | 29.8% of R read as two |
| two | 80.0% | 73.6% | 2.4% (all R) | |
| V (ASL) | 87.4% | 87.0% | 0.3% | |
| V (HaGRID) | 89.1% | 82.8% | 0.0% | |
| open (ASL) | 89.9% | 79.4% | 0.6% | |
| open (HaGRID) | 96.8% | 94.4% | 0.8% | the thumb gate cut OK signs read as open from 19% to under 1% |
| two_up read as two or V (HaGRID) | 90.6% | 86.4% | | |

By size (right, held-out): crossed 1%, 20%, 46%, 65% at 0.2, 0.3, 0.45, 0.7. Open 70%, 81%, 86%, 82%. Found, crossed: 4%, 43%, 99%, 100%.

Swapped fold (tuned on even signers, tested on odd): crossed right 59.8% at the old `enter` of 0.93, false alarms 0.2%. Leave-one-signer-out on the crossing score alone: recall 0.73 to 0.79 at 1.1 to 1.3% false alarms, between 0 and 1 per signer.

**Crossed fingers do not reach 90% recall at under 1% false alarms.** The best case, a large hand (0.7), is 92% at the old setting and 65% at the shipped one. The page should put opening the hand first and treat crossing as an extra.

`CROSS.enter` was 0.93 (1% false alarm point on the tuning half). Under the measured noise, one run in about 1000 let a stretch of heavy jitter read as crossed and the ritual released early, so it is 2 now. That costs recall: right went from 50.8% to 34.0%.

## Video

Over 645 hand-seconds:

- Dropouts (a hand returns near where it was, within 1 s) that were not at the picture edge and in hands moving under 2 hand sizes a second: 29, which is 4.7 a minute. Lengths in ms: 67 (12 of them), 100 (3), 133 (2), 167 (2), 267 (2), 333 (2), then 667, 700, 800, 833, 900, 967. With everything, edges and fast hands included, it is 28 a minute.
- Left/right label changes: 43 per hand-minute. In two-hand frames the labels sit in the wrong left-right order 6.1% of the time and match each other 4.2%.
- Held-still jitter (195 windows of 0.4 s, trend removed): median 0.0085 hand sizes per landmark, 90th percentile 0.018, 99th 0.037, lag-1 autocorrelation 0.10. The old test assumed 0.02.

Settings that follow: `LIMITS.grace` 300 ms (the shortest value that covers 23 of the 29 dropouts; 400 covers the same). The One Euro filter is 0.3 / 1.5 (was 1 / 1) from `test/tune.js` at 0.0085 jitter. Pose debounce stays at 50 ms. The crossed and V measures are smoothed with a 120 ms time constant.

## Ritual under that noise (`test/hands-noise*.test.js`)

`test/hands-noise.js` adds to the scripted hands: jitter per landmark at the measured size, with the size changing by a log-normal factor (spread 0.58) every 500 ms; dropouts at 4.7 a minute with the measured lengths; label swaps at 43 a minute; and the middle finger moved 0.15 knuckle gaps away from the index, because the scripted two-finger hand is closer to crossed than 19 in 20 real ones.

- 100 runs per script, 30 Hz with timing jitter: every script that should fire does so at least 95 times, with dropouts longer than the grace left out (a hand gone longer than that is lost on purpose, see lost-long). With every measured dropout kept, the lowest script succeeds 90 of 100 at grace 400 and 88 to 89 at 200 to 300.
- 1000 runs of each script that must not fire (wrong-pose, lost-long, crossing, early-cross), both views: 0 releases. 1000 runs of each script that should fire: 0 before its release moment.
- With the dropouts of the signing videos, where hands cross and fly about (28 a minute), 2 early releases in 2000 runs of two scripts at the old `enter`; none at the shipped one.

## Left and right

MediaPipe used to name hands as if the picture were a mirror, and its documentation still says so. Version 1.5.0 names them correctly on the camera's own picture. In 7,756 pictures from the videos with one hand of each name in view, the hand called right is on the left of the picture 94% of the time, where a person's right hand is. On palm-side pictures the name agrees with the side the thumb is on in 98% (HaGRID palm, stop, peace, two_up: 2,051 of 2,093; ASL-HG B, U, V, W, 4, 5: 4,465 of 4,520). The page had the names swapped until this was measured, so a person who raised the right hand first was asked for the right hand, and Purple settled on the left one.

A name is still only a hint. When the second hand comes up, the hand further left is the left one. A lone hand changes its name only after the model has disagreed for about 0.4 s. While a hand carries Purple, nothing is renamed.

## Films made of photos of real hands (`films.py`, `films.mjs`)

Played through the real model, `hands.js` and `ritual.js`. No person has been filmed doing this: these are photos moved about by a script.

### Two hands meet (`meet-cut.py`, `meet.html`)

Five HaGRID hands, each with its own mirror image as the other hand, over a photo of a room: raised apart, tips brought together, left hand taken away, right hand opened. 120 films: four leans from nearly upright to lying flat, hand sizes 0.12, 0.2 and 0.28 of the picture height, tips just touching or overlapping. Counted as good when Purple forms and goes when the hand opens.

| | Purple forms | and goes when the hand opens | goes too early |
|---|---|---|---|
| before, with the names swapped | 95 | 35 | 0 |
| before, with the names put right | 95 | 62 | 0 |
| now: sides by position, ghosts dropped, hands seen as one count as touching | 103 | 102 | 0 |

Most of the 17 without Purple are hands cut off at the wrist that the model never finds as a second hand. Where hands touch, it often sees one hand or a wrong finger, so two hands that were closing in and are then seen as one, near where they were, count as touching. A second hand on top of the first, or tiny and beside it, is dropped as a ghost: that catches 152 of 172 ghosts and 13 of 10,446 real pairs, all 13 overlapping in a way real hands cannot.

### One hand closes a V (`close.html`)

60 sets of three HaGRID photos (V from the back, two closed fingers from the back, open palm), each shown in the same place of a phone-shaped picture. In 8 the model finds no hand in one of the photos, and in 7 it does not read the V as one. The other 45 all make Purple and let it go when the hand opens. Three of them used to fail: one closed its fingers no tighter than 0.32 hand sizes, where the limit was 0.3, and in two the pose reader went on calling the closed fingers a V, so Purple came and was dropped a third of a second later. In these photos a V is 0.54 to 1.13 hand sizes wide at the tips and closed fingers 0.11 to 0.39. Closed is now a little over half of the V that was shown (never under 0.3 or over 0.4), and fingers that closed count as closed until they part again.

## Aim

`aim.z` on 33 pictures of fingers pointing in the picture plane (up or sideways) and 1 of a finger at the camera:

| | pointing across, `aim.z` above 0.5 |
|---|---|
| before: index and middle tips averaged | 28 of 33 (85%) |
| straight fingers only | 11 of 33 (33%) |
| and limited by how short the finger looks | 6 of 33 (18%) |

The one picture of a finger pointing at the camera reads -0.85 in all three versions. With one positive there is nothing to tune a threshold on, so `aim.z > 0.5` in `ritual.js` is unchanged. The model's depth can be wrong in sign and size on single pictures. `at-camera` is not safe to rely on until it is checked on more such pictures, or on live video.

## Limits

Ten signers, 5 per half, and Hugging Face sets skew towards studio backgrounds. The pictures are padded crops, not camera frames. The videos are 640 wide signers, not people holding a two-finger pose. No real person was run through the page, no phone, no Safari or Firefox. The aim set has one positive.

## Scripts

`meet-cut.py`, `films.py` / `meet.html` / `close.html`, `films.mjs` (films of photos), `collect.py` / `collect.html` (pictures), `collect_video.py` / `collect-video.html` (video), `score.mjs` (tables above), `tune.mjs` (fits `CROSS`, `STRAIGHT`, `VEE` on the tuning half), `video.mjs` (dropouts, labels, jitter), `aim.mjs` (aim table).

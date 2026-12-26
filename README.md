# Hollow Purple

Unofficial fan work. Hold Blue in one hand and Red in the other, push them together, point, and Hollow Purple erases a path through your own room. It runs in a web page, with your camera, and nothing is installed or sent anywhere.

Try it: https://make-hollow-purple.vercel.app

This is not made by, or connected to, the makers of Jujutsu Kaisen. It uses no official art, footage, voices, music or logos.

## What is in the page

The front page is one sheet of key animation paper. A frame holds two pencil hands that play the whole ritual by themselves, using the same engine the camera uses (`src/script.js` makes the hands, `src/hands.js` cleans them, `src/ritual.js` decides what happens). Next to it lies a time sheet that fills in as the take plays: one row for every 1/24 second, drawing numbers written on twos, a heavy line each second. When Purple lets go it burns a hole through the sheet, and the hole heals in three seconds. Pressing the button burns the whole sheet away and the camera picture is behind it.

How the drawing is made, in `src/page/`:

- `hand-art.js` draws a hand from its 21 landmarks: a graphite keyline, a blue or red pencil along the shadow edge, hatching. Where the other hand's colour is hatched over a hand, the two colours multiply into purple.
- Drawings change on twos (12 a second) and the lines redraw 8 times a second. Both come from one 24 a second counter.
- `forces-art.js` draws Blue as a spiral, Red as rings, Purple as crossed hatching over a graphite heart, and the focus lines (shuchusen) at the impact.
- `burn.js` makes the torn outline of the hole as a CSS `clip-path`, and draws the charred edge.
- `timesheet.js` writes the time sheet from the same take.

During a session the picture is drawn by `src/stage/`, the sound by `src/sound.js`, the hand model by `src/tracker.js` and the saved video by `src/take.js`. `src/main.js` loads them when the person first goes near the button, so the sound can start inside the click. `src/page/demo.js` lets the address replace the hand tracker with a script, so the page can be tried without hands.

## Run it

    npm ci
    python3 -m http.server 8000
    open http://127.0.0.1:8000/

Camera access needs `https`, or `localhost` / `127.0.0.1`.

`vercel.json` holds the headers of the hosted page: the same content security policy as in `index.html`, the camera for this page only, no microphone. `.vercelignore` keeps the tests and measurements off the host.

Useful addresses: `?still=1&step=98` shows one step of the front page drawing with nothing moving (steps are 1/24 s). `?demo=uncross-aside`, `?demo=open-at-camera` and the other names in `SCRIPTS` (src/script.js) make the page see those hands. `?fail=load` and `?fail=detect` make the tracker fail so the failure messages can be seen.

## Check it

    npm test          # engine, hands, hints, stage, sound, take and the vendored-file checks
    npm run check     # tsc, strict, checkJs
    python3 test/requests.py some-room-video.y4m   # real hand model, fake camera: no request may leave for another host
    python3 test/browser-checks.py some-room-video.y4m   # cancel then a late camera grant, and the tracker without OffscreenCanvas

The MediaPipe bundle in `vendor/` is patched so its usage logger is an empty function and no longer posts usage numbers to Google; `vendor/mediapipe/NOTICE` says how. `test/vendor.test.js` fails if the patch is lost, and `test/requests.py` watches the network while sessions start and end.

## Fonts and references

- Zen Kaku Gothic New 400 and 700, SIL Open Font License 1.1, subset to Latin, kana and a few kanji (`fonts/OFL-zen-kaku.txt`).
- Noto Sans CJK JP Black, SIL Open Font License 1.1, subset to the three characters 蒼 赫 茈 (`fonts/OFL-noto-cjk.txt`). Neither Zen Kaku nor Dela Gothic One has 茈.
- The hands are drawn by code, not traced. The pose reference was the public domain American manual alphabet drawings on Wikimedia Commons (Sign language U, V and B, released by wpclipart.com). The layout of the sheet follows real animation paper: the frame line and inner dotted safe area, a round peg hole between two flat slots, a cut box with title, cut and time written as seconds+frames, and a time sheet with 24 rows to the second.

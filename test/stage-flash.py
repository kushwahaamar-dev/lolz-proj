"""Brightness of every frame of a ritual, flashes counted the way the photosensitivity guidance counts them.

python3 test/stage-flash.py
A general flash is a pair of opposite changes in relative luminance of 0.1 or more where the darker side is under 0.8.
Changes slower than half a second are fades and are not counted. Counted on the whole screen and on every third of it (2x2 of a 4x3 grid). The limit is three in any one second.
"""
import sys, json
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go

CASES = [("mirror", "uncross-aside", 1280, 720), ("mirror", "open-at-camera", 1280, 720), ("window", "uncross-away", 390, 844),
         ("window", "open-at-camera", 390, 844), ("mirror", "crossing", 1280, 720)]


def transitions(series, thresh=0.1):
    """Opposite changes of at least `thresh` between local turning points, as (time, direction)."""
    pts = [series[0]]
    for t, v in series[1:]:
        if len(pts) >= 2 and (pts[-1][1] - pts[-2][1]) * (v - pts[-1][1]) > 0:
            pts[-1] = (t, v)
        else:
            pts.append((t, v))
    ev = []
    for (t0, a), (t1, b) in zip(pts, pts[1:]):
        # a change that takes more than half a second is a fade, not a flash
        if abs(b - a) >= thresh and min(a, b) < 0.8 and t1 - t0 <= 500:
            ev.append((t1, 1 if b > a else -1))
    return ev


def worst_second(ev):
    best = 0
    for t0, _ in ev:
        n = sum(1 for t, _ in ev if t0 <= t < t0 + 1000)
        best = max(best, n // 2)
    return best


server = serve()
rows = []
try:
    with sync_playwright() as p:
        for flashes in (True, False):
            for view, script, w, h in CASES:
                b, ctx, pg, errs = open_page(p, w=w, h=h)
                setup(pg, view=view, script=script, pic="/test/out/pics/" + ("cat_cafe.jpg" if view == "mirror" else "cat_sofa.jpg"), quality=2, flashes=flashes)
                data = pg.evaluate("window.__lum()")
                b.close()
                whole = [(d["t"], d["lum"]) for d in data]
                worst = worst_second(transitions(whole))
                # every 2x2 group of the 4x3 grid, a third of the screen
                for r in range(2):
                    for c in range(3):
                        ks = [r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c, (r + 1) * 4 + c + 1]
                        worst = max(worst, worst_second(transitions([(d["t"], sum(d["blocks"][k] for k in ks) / 4) for d in data])))
                step = max(abs(a["lum"] - b2["lum"]) for a, b2 in zip(data, data[1:]))
                red = max(d["red"] for d in data)
                print(f"flashes {'on ' if flashes else 'off'} {view:6} {script:16} flashes (pairs of changes) in worst second {worst}  biggest one-frame change in mean luminance {step:.3f}  max saturated red area {red*100:.1f}%  mean {sum(d['lum'] for d in data)/len(data):.3f} peak {max(d['lum'] for d in data):.3f}")
                rows.append(dict(flashes=flashes, view=view, script=script, worst=worst, step=step, red=red))
finally:
    server.terminate()
json.dump(rows, open("/private/tmp/claude-501/s/572684794412/scratchpad/tmp/gojo-stage/out/flash.json", "w"))

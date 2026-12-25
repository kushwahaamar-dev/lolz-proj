"""GPU time per phase and quality level, from the browser's own GPU timer.

python3 test/stage-perf.py            this Mac's GPU at 1080p and 4K
python3 test/stage-perf.py software   the software renderer at 1080p
Each number is the median of 40 draws of one fixed frame of that phase.
"""
import sys, json
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, GPU, SOFT

soft = len(sys.argv) > 1 and sys.argv[1] == "software"
sizes = [(1920, 1080)] if soft else [(1920, 1080), (3840, 2160)]
FRAMES = {"calling": 2300, "joining": 3600, "key": 4010, "holding": 5200, "released": 6450, "healing": 7900}
server = serve()
try:
    with sync_playwright() as p:
        for w, h in sizes:
            b, ctx, pg, errs = open_page(p, w=w, h=h, args=SOFT if soft else GPU)
            for q in [0, 1, 2, 3]:
                if soft and q in (1, 2): continue
                setup(pg, view="mirror", script="uncross-at-camera", pic="/test/out/pics/cat_cafe.jpg", quality=q)
                row = {}
                for name, ms in FRAMES.items():
                    go(pg, ms, skipDraw=True)
                    n = 10 if soft else 40
                    xs = sorted(pg.evaluate(f"window.__still({n})"))
                    row[name] = round(xs[len(xs) // 2], 2)
                print(f"{'software' if soft else 'gpu'} {w}x{h} quality {q}: median GPU ms {json.dumps(row)}", flush=True)
            b.close()
finally:
    server.terminate()

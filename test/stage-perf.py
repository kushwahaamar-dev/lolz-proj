"""GPU and frame cost per phase and quality level.

python3 test/stage-perf.py [software]
Times come from the stage's own GPU timer query where the browser has one.
"""
import sys, json
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, GPU, SOFT

soft = len(sys.argv) > 1 and sys.argv[1] == "software"
sizes = [(1920, 1080)] if soft else [(1920, 1080), (3840, 2160)]
PHASES = {"calling": (1800, 2200), "joining": (3200, 3700), "holding": (4600, 5600), "released": (6400, 6900), "healing": (7300, 8800)}
server = serve()
try:
    with sync_playwright() as p:
        for w, h in sizes:
            b, ctx, pg, errs = open_page(p, w=w, h=h, args=SOFT if soft else GPU)
            for q in ([0, 3] if soft else [0, 1, 2, 3]):
                setup(pg, view="mirror", script="uncross-at-camera", pic="/test/out/pics/cat_cafe.jpg", quality=q)
                row = {}
                for name, (a, z) in PHASES.items():
                    go(pg, a - 150, skipDraw=True)
                    samples = []
                    n = 0
                    t = a
                    while t < z and n < (40 if soft else 90):
                        go(pg, t)
                        pg.evaluate("new Promise(r => requestAnimationFrame(() => r()))")
                        samples.append(pg.evaluate("window.__stats().gpuMs"))
                        t += 1000 / 60; n += 1
                    row[name] = round(sorted(samples)[len(samples) // 2], 2)
                print(f"{'software' if soft else 'gpu'} {w}x{h} quality {q}: gpu ms median per phase {json.dumps(row)}")
            b.close()
finally:
    server.terminate()

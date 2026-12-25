"""Does quality "auto" find a level that holds the budget? Draws a whole ritual, one step per animation frame, and reports the level it settled on.

python3 test/stage-auto.py
"""
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go

server = serve()
try:
    with sync_playwright() as p:
        for label, kw, view, size in (("4K desktop", dict(w=3840, h=2160), "mirror", None), ("1080p desktop", dict(w=1920, h=1080), "mirror", None),
                                       ("phone 390x844 at 3x", dict(w=390, h=844, dsf=3, mobile=True), "window", None)):
            b, ctx, pg, errs = open_page(p, **kw)
            r = setup(pg, view=view, script="uncross-away" if view == "window" else "uncross-aside", pic="/test/out/pics/cat_cafe.jpg", quality="auto")
            levels = pg.evaluate("window.__run(10600)")
            st = pg.evaluate("window.__stats()")
            print(f"{label}: canvas {r['w']}x{r['h']}, levels over the ritual {levels}, final render {st['width']}x{st['height']}, gpu {st['gpuMs']:.1f} ms, errors {errs[:2]}")
            b.close()
finally:
    server.terminate()

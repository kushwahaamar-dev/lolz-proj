"""Is Blue as strong as Red? Light added to the room around each force, against the same picture with nothing on it.

python3 test/stage-balance.py
"""
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap
from PIL import Image
import numpy as np

server = serve()
try:
    with sync_playwright() as p:
        for pic in ("cat_cafe.jpg", "dog_woman.jpg", "cat_sofa.jpg"):
            b, ctx, pg, errs = open_page(p, w=1280, h=720)
            setup(pg, view="mirror", script="uncross-aside", pic="/test/out/pics/" + pic, quality=3)
            s = go(pg, 2900)
            forced = np.asarray(Image.open(snap(pg, "bal_forces")).convert("RGB"), dtype=float) / 255
            pg.evaluate("window.__empty()")
            bare = np.asarray(Image.open(snap(pg, "bal_bare")).convert("RGB"), dtype=float) / 255
            b.close()
            lum = lambda a: 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
            yy, xx = np.mgrid[0:720, 0:1280]
            out = []
            for name, f in (("blue", s["blue"]), ("red", s["red"])):
                cx, cy, r = f["x"] * 720, f["y"] * 720, f["r"] * 720
                d = np.hypot(xx - cx, yy - cy)
                near = d < 3 * r
                added = np.clip(lum(forced) - lum(bare), 0, None)
                ratio = lum(forced)[near].mean() / max(lum(bare)[near].mean(), 1e-3)
                out.append(f"{name}: peak {lum(forced)[d < r].max():.2f}, mean brightness within 3 radii x{ratio:.2f} of the bare picture, light added {added[near].sum() / 1e3:.0f}k")
            print(pic, "|", " | ".join(out))
finally:
    server.terminate()

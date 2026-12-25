"""Lose the WebGL context in the middle of a ritual, restore it, and check the picture comes back.

python3 test/stage-context.py [engine]
"""
import sys
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap
from PIL import Image, ImageChops

engine = sys.argv[1] if len(sys.argv) > 1 else "chromium"
server = serve()
try:
    with sync_playwright() as p:
        b, ctx, pg, errs = open_page(p, engine=engine, w=960, h=540)
        setup(pg, view="mirror", script="uncross-aside", pic="/test/out/pics/cat_cafe.jpg", quality=2)
        go(pg, 5000)
        before = snap(pg, f"ctx_{engine}_before")
        ok = pg.evaluate("""() => {
          const c = document.getElementById('c'), gl = c.getContext('webgl2'), ext = gl.getExtension('WEBGL_lose_context');
          window.__ext = ext; ext.loseContext();
          return new Promise(r => setTimeout(() => r({ lost: window.__stage().lost, drew: window.__stage().draw(window.__lastScene || {}, null) }), 100));
        }""")
        print("after loseContext:", ok)
        r = pg.evaluate("""() => new Promise(r => { window.__ext.restoreContext(); setTimeout(() => r(window.__stage().lost), 400); })""")
        print("lost after restoreContext:", r)
        go(pg, 5000 + 16)
        again = snap(pg, f"ctx_{engine}_after")
        a, c = Image.open(before).convert("RGB"), Image.open(again).convert("RGB")
        diff = ImageChops.difference(a, c).convert("L")
        mean = sum(diff.getdata()) / (a.width * a.height)
        print(f"{engine}: mean pixel difference before/after the loss and restore (0 to 255): {mean:.2f}, page errors: {errs[:3]}")
        # drawing while lost must not throw
        pg.evaluate("() => { window.__ext.loseContext(); }")
        pg.wait_for_timeout(100)
        res = pg.evaluate("() => { try { return String(window.__stage().draw({ t: 0 }, null)); } catch (e) { return 'threw ' + e.message; } }")
        print("draw while lost returns:", res)
        b.close()
finally:
    server.terminate()

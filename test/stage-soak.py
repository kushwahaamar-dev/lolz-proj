"""Fifty rituals in one page: JS heap and live GL objects at the start and after each tenth ritual.

python3 test/stage-soak.py
"""
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, GPU
import json

COUNT = """
(() => {
  const live = { texture: 0, framebuffer: 0, program: 0, shader: 0, vertexArray: 0, query: 0, buffer: 0 };
  const P = WebGL2RenderingContext.prototype;
  for (const k of Object.keys(live)) {
    const K = k[0].toUpperCase() + k.slice(1);
    const c = P["create" + K], d = P["delete" + K];
    P["create" + K] = function (...a) { live[k]++; return c.apply(this, a); };
    P["delete" + K] = function (...a) { live[k]--; return d.apply(this, a); };
  }
  window.__live = live;
})();
"""

server = serve()
try:
    with sync_playwright() as p:
        bt = p.chromium.launch(headless=True, args=GPU + ["--enable-precise-memory-info", "--js-flags=--expose-gc"])
        ctx = bt.new_context(viewport={"width": 640, "height": 360})
        ctx.add_init_script(COUNT)
        pg = ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        from stage_lib import URL
        pg.goto(URL); pg.wait_for_function("window.__ready === true")
        rows = []
        for i in range(51):
            script = ["uncross-aside", "open-at-camera", "uncross-at-camera", "open-aside"][i % 4]
            setup(pg, view="mirror", script=script, pic="/test/out/pics/cat_cafe.jpg", quality=1, hz=30)
            if i:
                go(pg, 10900, skipDraw=False)
            if i % 10 == 0:
                pg.evaluate("window.gc && window.gc()")
                rows.append((i, pg.evaluate("window.__mem()") / 1e6, pg.evaluate("window.__live")))
        for i, mb, live in rows:
            print(f"after {i:2} rituals: JS heap {mb:6.1f} MB, live GL {json.dumps(live)}")
        print("errors:", errs[:3])
        bt.close()
finally:
    server.terminate()

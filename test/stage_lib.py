"""Shared bits for the stage test drivers: serve the repo, launch a browser, take pictures."""
import subprocess, sys, time, os, json
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("STAGE_OUT", "/private/tmp/claude-501/s/572684794412/scratchpad/tmp/gojo-stage/out")
PORT = 42047
URL = f"http://127.0.0.1:{PORT}/test/stage.html"
GPU = ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]
SOFT = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def serve():
    """Start a static server and return the process. The caller stops it."""
    p = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.6)
    return p


def open_page(p, engine="chromium", w=1920, h=1080, dsf=1, args=None, mobile=False):
    bt = getattr(p, engine)
    kw = {"headless": True}
    if engine == "chromium":
        kw["args"] = args if args is not None else GPU
    b = bt.launch(**kw)
    ctx = b.new_context(viewport={"width": w, "height": h}, device_scale_factor=dsf, is_mobile=mobile, has_touch=mobile)
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type in ("error", "warning") else None)
    pg.goto(URL)
    pg.wait_for_function("window.__ready === true", timeout=20000)
    return b, ctx, pg, errs


def setup(pg, **o):
    return pg.evaluate("o => window.__setup(o)", o)


def go(pg, ms, **o):
    return pg.evaluate("([ms, o]) => window.__to(ms, o)", [ms, o])


def snap(pg, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    pg.screenshot(path=path)
    return path

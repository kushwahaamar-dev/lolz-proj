"""Browser checks that the unit tests cannot make. Needs a fake camera file.
Usage: python3 test/browser-checks.py VIDEO.y4m   (serves the repo itself, on port 42047)
1. Cancel while the browser's camera prompt is open, then allow it late: no camera track may stay live.
2. The same, with a second press of the button in between.
3. Without OffscreenCanvas (the main-thread tracker, which loads its loader from a blob) a session still starts under the CSP."""
import os, subprocess, sys, time
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 42047
video = sys.argv[1]
TRACK = """
window.__tracks = []; window.__gum = 0;
const og = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = async (c) => {
  const n = ++window.__gum, d = (window.__delay || {})[n] || 0;
  if (d) await new Promise((r) => setTimeout(r, d));
  const s = await og(c); s.getTracks().forEach((t) => window.__tracks.push(t)); return s;
};
"""
failed = []
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.6)


def page(p, init=""):
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--use-file-for-fake-video-capture=" + video])
    pg = b.new_context(viewport={"width": 1280, "height": 720}, permissions=["camera"]).new_page()
    pg.add_init_script(TRACK + init)
    msgs = []
    pg.on("console", lambda m: msgs.append(m.text) if m.type == "error" else None)
    pg.goto("http://127.0.0.1:%d/index.html" % PORT)
    pg.hover("#go"); pg.wait_for_timeout(400)
    return b, pg, msgs


def check(name, ok, extra=""):
    print(("ok   " if ok else "FAIL ") + name, extra)
    if not ok: failed.append(name)


try:
    with sync_playwright() as p:
        b, pg, _ = page(p, "window.__delay = { 1: 2500 };")
        pg.click("#go"); pg.wait_for_timeout(300); pg.click("#cancel"); pg.wait_for_timeout(3500)
        states = pg.evaluate("window.__tracks.map(t => t.readyState)")
        check("cancel, then a late camera grant, leaves no live track", states and all(s == "ended" for s in states), str(states))
        b.close()

        b, pg, _ = page(p, "window.__delay = { 1: 2500 };")
        pg.click("#go"); pg.wait_for_timeout(300); pg.click("#cancel"); pg.wait_for_timeout(200)
        pg.click("#go"); pg.wait_for_selector("#desk[hidden]", state="attached", timeout=60000); pg.wait_for_timeout(3000)
        states = pg.evaluate("window.__tracks.map(t => t.readyState)")
        check("cancel, press again: only the second camera stays live", states.count("live") == 1 and states.count("ended") == len(states) - 1, str(states))
        pg.click(".chip.leave"); pg.wait_for_timeout(500)
        check("leaving stops every track", all(s == "ended" for s in pg.evaluate("window.__tracks.map(t => t.readyState)")))
        b.close()

        b, pg, msgs = page(p, "delete window.OffscreenCanvas;")
        pg.click("#go")
        try:
            pg.wait_for_selector("#desk[hidden]", state="attached", timeout=60000)
            pg.wait_for_timeout(1500)
            check("no OffscreenCanvas: a session starts under the CSP", True)
        except Exception:
            check("no OffscreenCanvas: a session starts under the CSP", False, pg.inner_text("#what") + " " + str(msgs[:2]))
        b.close()
finally:
    srv.terminate()
sys.exit(1 if failed else 0)

"""After the page has loaded, no request may leave for any other host, not even when a session ends.
Runs the real hand model under the page's own Content-Security-Policy (no bypass) with a fake camera.
Usage: python3 test/requests.py VIDEO.y4m   (serves the repo itself, on port 42047)"""
import os, subprocess, sys, time
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 42047
video = sys.argv[1]
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.6)
bad, notes = [], []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--use-file-for-fake-video-capture=" + video])
        ctx = b.new_context(viewport={"width": 1280, "height": 720}, permissions=["camera"])
        pg = ctx.new_page()
        pg.on("request", lambda r: bad.append(r.method + " " + r.url) if not r.url.startswith(("http://127.0.0.1:%d/" % PORT, "data:", "blob:")) else None)
        pg.on("console", lambda m: notes.append(m.text) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: notes.append(str(e)))
        pg.goto("http://127.0.0.1:%d/index.html" % PORT)
        pg.hover("#go"); pg.wait_for_timeout(500)
        pg.click("#go")
        pg.wait_for_selector("#desk[hidden]", state="attached", timeout=60000)
        pg.wait_for_timeout(4000)
        pg.click(".chip.leave")
        pg.wait_for_timeout(3000)
        for _ in range(2):
            pg.click("#go"); pg.wait_for_selector("#desk[hidden]", state="attached", timeout=60000)
            pg.wait_for_timeout(2500); pg.click(".chip.leave"); pg.wait_for_timeout(2000)
        b.close()
finally:
    srv.terminate()
print("outside requests:", bad or "none")
policy = [n for n in notes if "Content Security Policy" in n or "Refused" in n]
print("policy violations:", policy or "none")
print("other console lines:", notes[:5])
sys.exit(1 if bad or policy else 0)

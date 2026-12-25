"""python3 test/take-cost.py <width> <height> [seconds] [shader loops]   frame times of a heavy WebGL2 page before, during and after a take (Chromium on this Mac's GPU)."""
import sys, subprocess, time, os, json
from playwright.sync_api import sync_playwright

w, h = int(sys.argv[1]), int(sys.argv[2])
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 6
loops = int(sys.argv[4]) if len(sys.argv) > 4 else 7
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
port = 42055
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(0.6)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1280, "height": 720})
        pg.on("pageerror", lambda e: print("pageerror:", e))
        pg.goto(f"http://127.0.0.1:{port}/test/take-cost.html")
        pg.wait_for_function("window.ready === true", timeout=20000)
        r = pg.evaluate("([w, h, s, o]) => window.cost(w, h, s, o)", [w, h, seconds, loops])
        for k in ("before", "recording", "after"):
            print(f"{k:10s}", json.dumps(r[k]))
        print(f"file {r['fileMB']} MB for {r['seconds']:.1f} s ({r['type']}), canvas {r['size']}")
        b.close()
finally:
    srv.terminate()

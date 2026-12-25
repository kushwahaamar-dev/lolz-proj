"""python3 test/take.py <engine> <out-prefix> [seconds]
Records a take in that browser (fake devices only), plays it back, saves the file for ffprobe and prints the checks."""
import sys, subprocess, time, os, base64, json
from playwright.sync_api import sync_playwright

engine, prefix = sys.argv[1], sys.argv[2]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 3
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
port = 42054
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(0.6)
    with sync_playwright() as p:
        args = ["--autoplay-policy=no-user-gesture-required", "--js-flags=--expose-gc"] if engine == "chromium" else []
        b = getattr(p, engine).launch(headless=True, args=args)
        pg = b.new_page()
        pg.on("pageerror", lambda e: print("pageerror:", e))
        pg.on("console", lambda m: print("console:", m.text) if m.type == "error" else None)
        pg.goto(f"http://127.0.0.1:{port}/test/take-browser.html")
        pg.wait_for_function("window.ready === true", timeout=20000)
        r = pg.evaluate("(s) => window.scenario.basic(s)", seconds)
        ext = "mp4" if r["type"] == "video/mp4" else "webm"
        path = f"{prefix}_{engine}.{ext}"
        open(path, "wb").write(base64.b64decode(r.pop("b64")))
        print(engine, b.version, path)
        print(json.dumps(r, indent=1))
        k = pg.evaluate("() => window.scenario.keeping()")
        print("keeping:", json.dumps(k))
        b.close()
finally:
    srv.terminate()

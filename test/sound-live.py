"""python3 test/sound-live.py [chromium]   plays the start of a scripted run into a live AudioContext and prints what came out and what it cost."""
import sys, subprocess, time, os, json
from playwright.sync_api import sync_playwright

engine = sys.argv[1] if len(sys.argv) > 1 else "chromium"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
port = 42052
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(0.6)
    with sync_playwright() as p:
        b = getattr(p, engine).launch(headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        pg = b.new_page()
        pg.on("console", lambda m: print("console:", m.text))
        pg.on("pageerror", lambda e: print("pageerror:", e))
        pg.goto(f"http://127.0.0.1:{port}/test/sound-browser.html")
        pg.wait_for_function("window.ready === true", timeout=20000)
        r = pg.evaluate("() => window.liveRun('mirror', 'uncross-aside')")
        print(b.version)
        b.close()
    print(f"context after stop: {r['state']}, stream after stop: {'gone' if r['streamAfterStop'] else 'still there'}, tap track: {r['tracksAfterStop']}")
    print(f"peak on the tap stream during the first {r['started']:.1f} s: {r['tapPeak']:.3f}; follow() costs {r['followMicros']:.0f} microseconds a call")
finally:
    srv.terminate()

"""python3 test/sound-browser.py <engine: chromium|webkit|firefox> <view> <script> <out.wav>
Renders one scripted run with that browser's Web Audio (fake devices, no real camera or microphone is opened)."""
import sys, base64, json, subprocess, time, os, struct
import numpy as np
from playwright.sync_api import sync_playwright

engine, view, script, out = sys.argv[1:5]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
port = 42051
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(0.6)
    with sync_playwright() as p:
        b = getattr(p, engine).launch(headless=True)
        pg = b.new_page()
        pg.on("console", lambda m: print("console:", m.text))
        pg.on("pageerror", lambda e: print("pageerror:", e))
        pg.goto(f"http://127.0.0.1:{port}/test/sound-browser.html")
        pg.wait_for_function("window.ready === true", timeout=20000)
        r = pg.evaluate("([v, s]) => window.renderRun(v, s)", [view, script])
        b.close()
    l = np.frombuffer(base64.b64decode(r["left"]), dtype="<f4"); rr = np.frombuffer(base64.b64decode(r["right"]), dtype="<f4")
    x = np.stack([l, rr], 1).astype("<f4")
    hdr = b"RIFF" + struct.pack("<I", 36 + x.nbytes) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 2, r["sr"], r["sr"] * 8, 8, 32) + b"data" + struct.pack("<I", x.nbytes)
    open(out, "wb").write(hdr + x.tobytes())
    json.dump(r["events"], open(out.replace(".wav", ".json"), "w"))
    print(f"{engine}: {r['seconds']:.1f} s of audio in {r['took']:.2f} s ({r['seconds']/r['took']:.0f}x real time), peak {abs(x).max():.3f}")
finally:
    srv.terminate()

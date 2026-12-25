"""Runs the real hand model (MediaPipe tasks-vision, in headless Chromium) over a list of pictures and writes one JSON line each.

python3 -I collect.py SERVER LIST OUT [FROM TO] [DELEGATE]
SERVER serves the vision package (v15/), the model (model/) and the pictures; LIST is a JSON list of {src, scale, full}.
"""
import json, sys
from playwright.sync_api import sync_playwright

server, listfile, out = sys.argv[1:4]
lo, hi = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10**9)
delegate = sys.argv[6] if len(sys.argv) > 6 else "GPU"
n = min(len(json.load(open(listfile))), hi)
args = ["--use-angle=metal", "--enable-gpu"]
with sync_playwright() as p, open(out, "a") as f:
    b = p.chromium.launch(headless=True, args=args)
    for start in range(lo, n, 400):
        pg = b.new_page()
        q = f"root=/v15&module=0&model=/model/hand_landmarker.task&list=/{listfile.split('/')[-1]}&from={start}&to={min(start + 400, n)}&delegate={delegate}"
        pg.goto(f"{server}/collect.html?{q}")
        pg.wait_for_function("document.title==='done'", timeout=600000)
        o = pg.evaluate("window.__out")
        if o.get("error"):
            raise SystemExit(o["error"])
        for r in o["results"]:
            f.write(json.dumps(r) + "\n")
        f.flush()
        pg.close()
        print(start, flush=True)
    b.close()

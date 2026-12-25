"""Runs the real hand model in VIDEO mode over .mjpeg files (made with ffmpeg) and writes one JSON file per video.

python3 -I collect_video.py SERVER OUTDIR PATH_ON_SERVER...
"""
import json, sys, os
from playwright.sync_api import sync_playwright

server, outdir, *paths = sys.argv[1:]
os.makedirs(outdir, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--use-angle=metal", "--enable-gpu"])
    for path in paths:
        pg = b.new_page()
        pg.goto(f"{server}/collect-video.html?root=/v15&model=/model/hand_landmarker.task&file={path}&fps=30")
        pg.wait_for_function("document.title==='done'", timeout=900000)
        o = pg.evaluate("window.__out")
        pg.close()
        if o.get("error"):
            print(path, o["error"]); continue
        json.dump(o, open(os.path.join(outdir, os.path.basename(path).replace(".mjpeg", ".json")), "w"))
        print(path, len(o["frames"]), flush=True)
    b.close()

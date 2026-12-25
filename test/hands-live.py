"""Runs test/hands-live.html in headless Chromium with a fake camera and prints what it measured.

Serve the repository (python3 -m http.server 42043 --bind 127.0.0.1) and give a video for the fake camera (.y4m or .mjpeg),
which must never be the real camera:

    python3 -I test/hands-live.py http://127.0.0.1:42043 camera.y4m "seconds=8"
    ... "seconds=8&fallback=1"       hides Worker, so the model runs on the main thread
    ... "seconds=12&kill=error"      the worker crashes once; the tracker should start a new one
    ... "seconds=12&kill=stall"      the worker stops answering; the tracker should notice and start a new one
"""
import json, sys
from playwright.sync_api import sync_playwright

server, video, query = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
args = [
    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--use-file-for-fake-video-capture=" + video,
    "--autoplay-policy=no-user-gesture-required", "--use-angle=metal", "--enable-gpu",
]
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=args)
    page = browser.new_page()
    page.goto(f"{server}/test/hands-live.html?{query}")
    page.wait_for_function("document.title==='done'", timeout=180000)
    print(json.dumps(page.evaluate("window.__out"), indent=1))
    browser.close()

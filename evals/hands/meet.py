"""Films of two real hands meeting, seen by the real hand model. python3 meet.py CUTS ROOM.jpg OUT_DIR [PART PARTS]
CUTS comes from meet-cut.py. Then: node meet.mjs OUT_DIR"""
import http.server
import json
import os
import sys
import threading
from functools import partial
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cuts, room, out = (os.path.abspath(p) for p in sys.argv[1:4])
part, parts = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
NAMES = ["122", "141", "150", "11", "0"]
scenes = [{"hand": h, "lean": lean, "size": size, "touch": touch}
          for h in NAMES for lean in (10, 35, 60, 85) for size in (.12, .2, .28) for touch in (.45, .25)]
scenes = scenes[part::parts]


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        return cuts + path[5:] if path.startswith("/cuts/") else room if path == "/room.jpg" else super().translate_path(path)

    def log_message(self, *_):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=ROOT))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
    page = browser.new_page()
    page.goto(f"http://127.0.0.1:{server.server_port}/evals/hands/meet.html")
    page.wait_for_function("document.title === 'ready'")
    films = page.evaluate("(a) => window.run(a)", {"cuts": "/cuts", "room": "/room.jpg", "names": NAMES, "scenes": scenes})
    browser.close()
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"meet-{part}.json"), "w") as f:
    json.dump(films, f)
print(len(films), "films")

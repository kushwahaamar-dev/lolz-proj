"""Films made of photos of real hands, seen by the real hand model.
  python3 films.py meet CUTS ROOM.jpg OUT_DIR [PART PARTS]   two hands meet (CUTS comes from meet-cut.py)
  python3 films.py close HAGRID_IMAGES OUT_DIR [PART PARTS]  one hand closes a V
Then: node films.mjs OUT_DIR"""
import http.server
import json
import os
import sys
import threading
from functools import partial
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
which = sys.argv[1]
inputs = 2 if which == "meet" else 1
paths = [os.path.abspath(p) for p in sys.argv[2:3 + inputs]]
part, parts = (int(v) for v in sys.argv[3 + inputs:5 + inputs]) if len(sys.argv) > 4 + inputs else (0, 1)
NAMES = ["122", "141", "150", "11", "0"]
if which == "meet":
    folders = {"/cuts/": paths[0] + "/", "/room.jpg": paths[1]}
    scenes = [{"hand": h, "lean": lean, "size": size, "touch": touch}
              for h in NAMES for lean in (10, 35, 60, 85) for size in (.12, .2, .28) for touch in (.45, .25)][part::parts]
    argument = {"cuts": "/cuts", "room": "/room.jpg", "names": NAMES, "scenes": scenes}
else:
    folders = {"/photos/": paths[0] + "/"}
    argument = scenes = [{"vee": f"peace_inverted_{i}", "two": f"two_up_inverted_{i}", "open": f"palm_{i}", "size": .3 if i % 2 else .22, "lean": 0 if i % 2 else -15}
                         for i in range(60)][part::parts]


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        for prefix, folder in folders.items():
            if path.startswith(prefix):
                return folder + path[len(prefix):]
        return super().translate_path(path)

    def log_message(self, *_):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=ROOT))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
    page = browser.new_page()
    page.goto(f"http://127.0.0.1:{server.server_port}/evals/hands/{which}.html")
    page.wait_for_function("document.title === 'ready'")
    films = page.evaluate("(a) => window.run(a)", argument)
    browser.close()
os.makedirs(paths[-1], exist_ok=True)
with open(os.path.join(paths[-1], f"{which}-{part}.json"), "w") as f:
    json.dump(films, f)
print(len(films), "films")

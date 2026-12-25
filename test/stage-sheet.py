"""Contact sheets: every phase of a scripted ritual over a still picture, in one view and size.

python3 test/stage-sheet.py mirror 1920 1080 dog_woman.jpg uncross-aside [quality]
"""
import sys
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap, OUT
import subprocess, os

view, w, h, pic, script = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
quality = int(sys.argv[6]) if len(sys.argv) > 6 else 3
TIMES = {
    "mirror": [("blue", 1900), ("both", 2900), ("joining", 3650), ("impact", 3990), ("key", 4010), ("purple-born", 4350), ("held", 5000),
               ("ready", 5900), ("release", 6350), ("flying", 6600), ("healing-a", 7600), ("healing-b", 8900)],
    "window": [("blue", 1900), ("both", 2900), ("joining", 3650), ("impact", 3990), ("key", 4010), ("purple-born", 4350), ("held", 5000),
               ("ready", 5900), ("release", 6350), ("flying", 6500), ("landed", 6900), ("healing", 8000)],
}
server = serve()
try:
    with sync_playwright() as p:
        b, ctx, pg, errs = open_page(p, w=w, h=h)
        print(setup(pg, view=view, script=script, pic="/test/out/pics/" + pic, quality=quality))
        files = []
        for name, ms in TIMES[view]:
            go(pg, ms)
            files.append(snap(pg, f"{view}_{script}_{w}x{h}_{name}"))
        print(errs[:5])
        b.close()
finally:
    server.terminate()
print("\n".join(files))

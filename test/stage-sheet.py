"""Contact sheet of every phase of a scripted ritual over a still picture.

python3 test/stage-sheet.py view width height picture script [quality] [out-name]
The times are found from the ritual's own log, so they follow the script.
"""
import sys
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap, OUT
from PIL import Image, ImageDraw

view, w, h, pic, script = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
quality = int(sys.argv[6]) if len(sys.argv) > 6 else 3
name = sys.argv[7] if len(sys.argv) > 7 else f"sheet_{view}_{script}_{w}x{h}"
PHASES = [("blue", "blue", 500), ("red", "red", 500), ("touch", "touch", -350), ("impact", "impact", 40), ("key2", "impact", 130),
          ("purple", "purple", 200), ("held", "purple", 1100), ("ready", "ready", 100), ("release", "release", 25),
          ("flying", "release", 300), ("landed", "landed", 150), ("healing-a", "landed", 1200), ("healing-b", "landed", 2400)]
server = serve()
try:
    with sync_playwright() as p:
        b, ctx, pg, errs = open_page(p, w=w, h=h)
        setup(pg, view=view, script=script, pic="/test/out/pics/" + pic, quality=quality)
        go(pg, 10600, skipDraw=True)
        log = pg.evaluate("window.__log")
        first = {}
        for e in log: first.setdefault(e["what"], e["t"])
        setup(pg, view=view, script=script, quality=quality)
        frames = []
        for label, ev, off in PHASES:
            if ev not in first: continue
            go(pg, first[ev] + off)
            frames.append((label, Image.open(snap(pg, f"{name}_{label}")).convert("RGB")))
        if errs: print(errs[:5])
        b.close()
finally:
    server.terminate()
cols = 5 if view == "window" else 3
cw = 384 if view == "window" else 640
ch = int(cw * h / w)
rows = (len(frames) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cw, rows * ch))
d = ImageDraw.Draw(sheet)
for i, (label, im) in enumerate(frames):
    x, y = (i % cols) * cw, (i // cols) * ch
    sheet.paste(im.resize((cw, ch), Image.LANCZOS), (x, y)); d.text((x + 6, y + 4), label, fill=(255, 255, 0))
import os
out = os.path.join(OUT, name + ".png"); sheet.save(out); print(out, sheet.size, [l for l, _ in frames])

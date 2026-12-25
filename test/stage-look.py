"""A few frames at chosen times, optionally cropped, as one sheet.

python3 test/stage-look.py view pic script w h "ms[:cx,cy,r],ms..." out.png [quality] [cols]
A crop is the centre and half-size in view units (short side 1) around which to cut the frame.
"""
import sys, os
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap, OUT
import subprocess
from PIL import Image

view, pic, script, w, h, spec, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
quality = int(sys.argv[8]) if len(sys.argv) > 8 else 3
cols = int(sys.argv[9]) if len(sys.argv) > 9 else 3
server = serve()
frames = []
try:
    with sync_playwright() as p:
        b, ctx, pg, errs = open_page(p, w=w, h=h)
        setup(pg, view=view, script=script, pic="/test/out/pics/" + pic, quality=quality)
        for item in spec.split(","):
            ms, _, crop = item.partition(":")
            go(pg, float(ms))
            path = snap(pg, "look_tmp")
            im = Image.open(path).convert("RGB")
            if crop:
                cx, cy, r = [float(v) for v in crop.split("/")]
                s = min(w, h)
                box = (int((cx - r) * s), int((cy - r) * s), int((cx + r) * s), int((cy + r) * s))
                im = im.crop(box).resize((640, 640), Image.LANCZOS)
            frames.append((ms, im))
        if errs: print(errs[:5])
        b.close()
finally:
    server.terminate()
cw = max(im.width for _, im in frames) if all(im.width == frames[0][1].width for _, im in frames) else 640
ch = int(cw * frames[0][1].height / frames[0][1].width)
rows = (len(frames) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cw, rows * ch))
from PIL import ImageDraw
d = ImageDraw.Draw(sheet)
for i, (ms, im) in enumerate(frames):
    x, y = (i % cols) * cw, (i // cols) * ch
    sheet.paste(im.resize((cw, ch)), (x, y)); d.text((x + 6, y + 4), ms, fill=(255, 255, 0))
sheet.save(out)
print(out, sheet.size)

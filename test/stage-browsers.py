"""The same frames in Chromium, WebKit and Firefox, side by side, and how far apart they are.

python3 test/stage-browsers.py
"""
from playwright.sync_api import sync_playwright
from stage_lib import serve, open_page, setup, go, snap, OUT
from PIL import Image, ImageChops, ImageDraw
import os

WHEN = [("calling", 2800), ("key", 4010), ("held", 5100), ("flying", 6500), ("healing", 8300)]
server = serve()
shots = {}
try:
    with sync_playwright() as p:
        for engine in ("chromium", "webkit", "firefox"):
            b, ctx, pg, errs = open_page(p, engine=engine, w=960, h=540)
            setup(pg, view="mirror", script="uncross-aside", pic="/test/out/pics/dog_woman.jpg", quality=2)
            for name, ms in WHEN:
                go(pg, ms)
                shots[(engine, name)] = Image.open(snap(pg, f"br_{engine}_{name}")).convert("RGB")
            print(engine, "errors:", [e[:120] for e in errs[:3]])
            b.close()
finally:
    server.terminate()
for name, _ in WHEN:
    base = shots[("chromium", name)]
    for e in ("webkit", "firefox"):
        d = ImageChops.difference(base, shots[(e, name)]).convert("L")
        print(f"{name:8} chromium vs {e:8} mean difference {sum(d.getdata()) / (base.width * base.height):.2f} of 255")
cw, ch = 480, 270
sheet = Image.new("RGB", (cw * len(WHEN), ch * 3))
dr = ImageDraw.Draw(sheet)
for j, e in enumerate(("chromium", "webkit", "firefox")):
    for i, (name, _) in enumerate(WHEN):
        sheet.paste(shots[(e, name)].resize((cw, ch), Image.LANCZOS), (i * cw, j * ch)); dr.text((i * cw + 5, j * ch + 4), f"{e} {name}", fill=(255, 255, 0))
sheet.save(os.path.join(OUT, "browsers.png"))

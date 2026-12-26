"""Cuts hands out of HaGRID pictures with plain backgrounds, for films.py. python3 meet-cut.py HAGRID_IMAGES OUT"""
import sys
import cv2
import numpy as np

images, out = sys.argv[1:3]
# picture: the box the hand and forearm are in, as shares of width and height
TWO_UP = {"122": (.5, .25, .76, .99), "141": (.26, .05, .7, .93), "150": (.34, .25, .72, .80), "11": (.26, .22, .64, .86), "0": (.06, .12, .80, .99)}
PALM = {"133": (.40, .28, .93, .99)}

for prefix, picks in (("two_up", TWO_UP), ("palm", PALM)):
    for name, (x0, y0, x1, y1) in picks.items():
        im = cv2.imread(f"{images}/{prefix}_{name}.jpg")
        h, w = im.shape[:2]
        x0, y0, x1, y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        mask = np.full((h, w), cv2.GC_BGD, np.uint8)
        mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
        cv2.grabCut(im, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_MASK)
        hand = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(hand)
        if count > 1:
            hand = (parts == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        hand = cv2.morphologyEx(hand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        alpha = (cv2.GaussianBlur(hand.astype(np.float32), (3, 3), 0) * 255).astype(np.uint8)
        cv2.imwrite(f"{out}/{'palm' if prefix == 'palm' else name}.png", np.dstack([im, alpha])[y0:y1, x0:x1])

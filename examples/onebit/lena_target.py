"""Hand-built 95x63 1-bit target for the Lena test photo (coordinates placed by eye).
The shapes are drawn deliberately, pixel-art style: B/W skeleton, then lines, then a little hatching.
Output stays in out/ (the photo is not ours to publish)."""
import sys, cv2, numpy as np
W, H = 95, 63
B, Wt = 1, 0

def P(*pts): return np.array(pts, np.int32).reshape(-1, 1, 2)

def target():
    im = np.zeros((H, W), np.uint8)                       # 0 white, 1 black
    fill = lambda *pts: cv2.fillPoly(im, [P(*pts)], B)
    clear = lambda *pts: cv2.fillPoly(im, [P(*pts)], Wt)
    line = lambda pts, c=B: cv2.polylines(im, [P(*pts)], False, c, 1, cv2.LINE_8)
    # --- skeleton: big black masses
    fill((10, 0), (13, 0), (13, 62), (10, 62))                       # dark pole, left background
    fill((80, 0), (95, 0), (95, 8), (86, 22), (78, 42), (74, 62), (60, 62), (62, 52), (66, 40), (68, 24), (72, 14))  # right hair / backdrop
    clear((88, 30), (95, 26), (95, 54), (86, 62), (78, 62), (82, 44))  # mirror rim highlight
    fill((14, 33), (24, 26), (34, 24), (40, 26), (32, 38), (28, 52), (31, 62), (14, 62))  # left hair & feathers
    fill((40, 25), (47, 19), (55, 16), (54, 19), (44, 26))            # shadow under brim
    # --- lines: hat, face, features
    line(((24, 20), (22, 12), (25, 5), (31, 1), (36, 0)))               # rounded crown
    line(((27, 14), (33, 12), (40, 13)))                               # crown band hints
    line(((28, 18), (36, 16), (44, 17)))
    line(((62, 0), (70, 3), (77, 5), (78, 8), (73, 14), (64, 16), (55, 17)))  # brim outer curl
    line(((67, 6), (74, 7)))
    line(((44, 26), (38, 34), (34, 46), (31, 56)))                     # brim edge down-left / face side
    line(((66, 26), (66, 36), (63, 46), (60, 54)))                     # right cheek
    line(((60, 54), (56, 57), (51, 56)))                               # chin
    line(((46, 30), (49, 29), (52, 30)))                               # brows
    line(((58, 30), (61, 29), (64, 30)))
    for x0 in (47, 59):                                                # eyes: lid line + pupil
        line(((x0 - 1, 33), (x0 + 2, 32), (x0 + 5, 33)))
        im[33:35, x0 + 2] = B
    line(((57, 34), (57, 42), (56, 44)))                               # nose bridge shadow
    line(((54, 45), (55, 46), (58, 46), (59, 45)))                     # nostrils
    line(((49, 49), (52, 50), (55, 50), (58, 49)))                     # mouth
    line(((51, 51), (55, 51)), Wt)
    line(((36, 62), (44, 57), (50, 56)))                               # shoulder
    # --- hatching: only the brim's shaded underside and the neck shadow
    for y in range(20, 26):
        for x in range(44, 60):
            if (x + y) % 3 == 0 and im[y, x] == Wt and y > 0.4 * (60 - x) + 14: im[y, x] = B
    for y in range(55, 63):
        for x in range(52, 60):
            if (x + y) % 3 == 0: im[y, x] = B
    return im.astype(bool)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out/lena/target.png"
    t = target()
    cv2.imwrite(out, np.where(t, 0, 255).astype(np.uint8))
    big = cv2.resize(np.where(t, 0, 255).astype(np.uint8), (W * 6, H * 6), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(out.replace(".png", "-x6.png"), big)

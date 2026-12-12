#!/usr/bin/env python3
"""The microphone as a vector layer.
detect(f2, L) on a 2x frame: the mic head is the largest neutral-grey, lighter blob near the face
(below the eyes, within two face-heights); the stand runs straight down from it.
draw(out, mic): head = black rectangle with a 50% checker inside, white ring around; stand = 1-px black
line with white either side, from the head to the bottom of the screen."""
import numpy as np, cv2

W, H = 96, 64
F = 8                                         # 2x pixels per screen pixel


def detect(f2, L=None, chroma=14, min_area=150):
    f2 = np.asarray(f2); lab = cv2.cvtColor(cv2.GaussianBlur(f2, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    grey = (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < chroma) & (lab[..., 0] > 90)
    area = np.zeros(grey.shape, bool)
    if L is not None:                         # near the face: L is in working px, the frame is 2x
        fh = np.linalg.norm(L[152] - L[10]) * 2; c = L[1] * 2
        area[int(max(0, c[1] - 0.3 * fh)):int(c[1] + 2 * fh), int(max(0, c[0] - 1.5 * fh)):int(c[0] + 1.5 * fh)] = True
    else: area[:] = True
    g = cv2.morphologyEx((grey & area).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(g)
    best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < min_area or h < 1.3 * w: continue                         # upright
        if best is None or a > best[4]: best = st[k]
    if best is None: return None
    x, y, w, h, a = best
    return dict(box=(x / F, y / F, (x + w) / F, (y + h) / F), stand=(x + w / 2) / F)


MICS = {2: dict(frame=0, box=(404, 196, 436, 258), stand=420),
        6: dict(frame=0, box=(345, 452, 388, 511), stand=366),
        7: dict(frame=0, box=(355, 192, 376, 240), stand=365),
        5: dict(frame=0, box=(364, 190, 398, 258), stand=381)}      # per shot: 2x px in the shot's first frame


def track(frames2, shot, search=48):
    """Follow the mic marked in MICS through a shot's 2x frames by template matching -> list of mic dicts."""
    M = MICS.get(shot)
    if M is None: return [None] * len(frames2)
    x0, y0, x1, y1 = M["box"]; f0 = np.asarray(frames2[M["frame"]])
    tpl = cv2.cvtColor(f0[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY); out = []; px, py = x0, y0
    for f in frames2:
        g = cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY)
        sx0, sy0 = max(0, px - search), max(0, py - search)
        win = g[sy0:py + (y1 - y0) + search, sx0:px + (x1 - x0) + search]
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED); _, v, _, (mx, my) = cv2.minMaxLoc(r)
        px, py = sx0 + mx, sy0 + my
        out.append(dict(box=(px / F, py / F, (px + x1 - x0) / F, (py + y1 - y0) / F),
                        stand=(M["stand"] - x0 + px) / F, score=float(v)))
    return out


def draw(out, mic, stand=True):
    """Draw onto a 96x64 bool image (True = black)."""
    if mic is None: return out
    x0, y0, x1, y1 = mic["box"]; x0, y0 = int(np.floor(x0)), int(np.floor(y0)); x1, y1 = int(np.ceil(x1)), int(np.ceil(y1))
    sx = int(round(mic["stand"]))
    o = out.copy()
    if stand:
        o[y1:, max(0, sx - 1):sx + 2] = False; o[y1:, sx] = True
    o[max(0, y0 - 1):y1 + 2, max(0, x0 - 1):x1 + 2] = False                  # white ring
    yy, xx = np.indices((y1 - y0 + 1, x1 - x0 + 1))
    body = (xx + yy + x0 + y0) % 2 == 0
    body[[0, -1], :] = True; body[:, [0, -1]] = True                         # black edge
    o[y0:y1 + 1, x0:x1 + 1] = body[:o[y0:y1 + 1, x0:x1 + 1].shape[0], :o[y0:y1 + 1, x0:x1 + 1].shape[1]]
    return o

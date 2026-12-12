#!/usr/bin/env python3
"""Features first: the face's major features are drawn, not found.

Layers, back to front, at 96x64:
  1. figure   hair and jacket as solid shapes (the importance filter, subtle preset)
  2. skin     the face oval cleared to white; shaded skin (darker than the skin median) as a 2x2 checker
  3. outline  the face oval as a black line
  4. features from the landmarks as 1-pixel black strokes: brows, upper eyelids, nose base and
              nostrils, the line between the lips; the hatch is cleared one pixel around them,
              so they never sink into the shading

    python3 examples/rickroll/draw.py SHOT
Writes out/shots/sNN-draw.png (source / filter / drawn) and sNN-draw.gif.
"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM

W, H, K = 96, 64, 4
STROKES = {
    "brow_r": [70, 63, 105, 66, 107], "brow_l": [300, 293, 334, 296, 336],
    "lid_r": [33, 246, 161, 160, 159, 158, 157, 173, 133],
    "lid_l": [263, 466, 388, 387, 386, 385, 384, 398, 362],
    "nose": [98, 97, 2, 326, 327],
    "lips": [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
}
DOTS = [48, 278]                                   # nostril wings
CHECK = (np.indices((H, W)).sum(0) % 2).astype(bool)


def drawn(f, m, L, base, shade=0.04):
    out = base.copy()
    if L is None: return out
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    oval = np.round(FC.oval(L) / K).astype(np.int32)
    fo = np.zeros((H, W), np.uint8); cv2.fillPoly(fo, [oval], 1); fo = fo.astype(bool)
    top = int(L[STROKES["brow_r"] + STROKES["brow_l"], 1].min() / K) - 2   # forehead above this stays hair
    below = np.arange(H)[:, None] >= top
    fo &= below
    v = cv2.resize(cv2.GaussianBlur(g, (0, 0), 3), (W, H), interpolation=cv2.INTER_AREA)
    feat = np.zeros((H, W), np.uint8)
    for idxs in STROKES.values():
        cv2.polylines(feat, [np.round(L[idxs] / K).astype(np.int32)], False, 1, 1, cv2.LINE_8)
    for i in DOTS:
        x, y = np.round(L[i] / K).astype(int); cv2.rectangle(feat, (x, y), (x, y), 1, -1)
    feat = feat.astype(bool)
    halo = cv2.dilate(feat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    shaded = fo & (v < np.median(v[fo]) - shade) & CHECK & ~halo
    out[fo] = False
    out |= shaded
    line = np.zeros((H, W), np.uint8); cv2.polylines(line, [oval], True, 1, 1, cv2.LINE_8)
    out |= (line.astype(bool) & below) | feat
    return out


if __name__ == "__main__":
    shot_no = int(sys.argv[1])
    fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == shot_no); LM = FC.landmarks(fr[idx]); P = IM.PRESETS["subtle"]
    Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
    j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
    base = [IM.render(fr[i], ms[i], Ls[j], P, t)[0] for j, i in enumerate(idx)]
    res = [drawn(fr[i], ms[i], Ls[j], base[j]) for j, i in enumerate(idx)]
    from PIL import Image
    S = 3; tw, th = W * S, H * S
    pick = np.linspace(0, len(idx) - 1, min(4, len(idx))).round().astype(int)
    sheet = Image.new("RGB", (len(pick) * (tw + 6), 3 * (th + 6)), (70, 70, 70))
    bw = lambda x: Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
    for c, j in enumerate(pick):
        sheet.paste(Image.fromarray(fr[idx[j]]).resize((tw, th)), (c * (tw + 6), 0))
        sheet.paste(bw(base[j]), (c * (tw + 6), th + 6)); sheet.paste(bw(res[j]), (c * (tw + 6), 2 * (th + 6)))
    sheet.save(f"out/shots/s{shot_no:02d}-draw.png")
    ims = [bw(x) for x in res]
    ims[0].save(f"out/shots/s{shot_no:02d}-draw.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    print("wrote", f"out/shots/s{shot_no:02d}-draw.png")

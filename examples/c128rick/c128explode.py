"""Exploded colour-sprite diagram: per frame, the picture then every multicolour sprite at its own height, packed
into lanes so none overlap, each in its bounding box (clear pixels pale grey, hidden pixels washed pink).
Usage: python3 c128explode.py 7 10   -> out/c128/explode{n}.png  (needs merge{n}.pkl from c128merge.py)"""
import os, sys, pickle
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
from c128merge import extract

n = int(sys.argv[1]); nf = int(sys.argv[2]) if len(sys.argv) > 2 else 10
raws = pickle.load(open(os.path.join(M.OUT, f"merge{n}.pkl"), "rb"))[:nf]
rows = []
for f, r in enumerate(raws):
    sprs = extract(r); lanes = []
    for s in sorted(sprs, key=lambda s: (s[0][0], s[0][1])):
        x, y, k = s[0][:3]; h = P.SIZES[k][1]
        for L in lanes:
            if all(y + h + 2 <= a or y >= b + 2 for a, b, _ in L if True) and sum(1 for _ in L) >= 0:
                if all(P.SIZES[t[0][2]][0] <= 48 for _, _, t in L): L.append((y, y + h, s)); break
        else: lanes.append([(y, y + h, s)])
    W = 320 + 8 + len(lanes) * 52
    can = np.full((200, W, 3), 255, np.uint8); can[:, :320] = M.PAL[r["img"]]
    pal = lambda own: {1: M.PAL[M.LRED], 2: M.PAL[own], 3: M.PAL[r["s2"]]}
    for li, L in enumerate(lanes):
        ox = 328 + li * 52
        for y, _, (p, code, care, own) in L:
            k = p[2]; w, h, pw, ph = P.SIZES[k]; cm = pal(own)
            for j in range(21):
                for i in range(12):
                    yy = y + j * ph
                    if yy >= 200: continue
                    c = cm[code[j, i]] if code[j, i] else np.array([228, 228, 228])
                    if not care[j, i]: c = np.asarray(c) * 0.35 + np.array([255, 200, 255]) * 0.65
                    can[yy:yy + ph, ox + i * pw:ox + i * pw + pw] = c
            cv2.rectangle(can, (ox - 1, y - 1), (ox + w, min(199, y + h)), (0, 0, 0), 1)
    cv2.putText(can, str(f), (2, 12), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    rows.append(can)
Wm = max(c.shape[1] for c in rows)
sheet = np.vstack([np.pad(c, ((0, 6), (0, Wm - c.shape[1]), (0, 0)), constant_values=255) for c in rows])
out = os.path.join(M.OUT, f"explode{n}.png")
cv2.imwrite(out, cv2.resize(cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print(out, sheet.shape, [len(extract(r)) for r in raws])

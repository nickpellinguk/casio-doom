import sys, math, pickle; sys.path.insert(0, "/tmp/claude-0/e1"); sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import numpy as np; from PIL import Image
import freezone as FZ, ref, conv
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb"))
poses = [tuple(map(float, p.split(","))) for p in sys.argv[2:]]
rows = []
for x, y, ad in poses:
    zi = FZ.zone_at(m, x, y); fl = FZ.height(m[zi]["floor"], x, y)
    rows.append((ref.view(x, y, math.radians(ad), fl + 41), FZ.render(m, sd, rn, x, y, math.radians(ad), fl + 41)))
K = 3; out = np.zeros((len(rows) * (64 * K + 6), 2 * 96 * K + 6), np.uint8) + 110
for r, (t, mm) in enumerate(rows):
    for c, im in enumerate((t, mm)):
        out[r * (64 * K + 6):r * (64 * K + 6) + 64 * K, c * (96 * K + 6):c * (96 * K + 6) + 96 * K] = np.where(im, 255, 0).astype(np.uint8).repeat(K, 0).repeat(K, 1)
Image.fromarray(out).save(sys.argv[1]); print("ok")

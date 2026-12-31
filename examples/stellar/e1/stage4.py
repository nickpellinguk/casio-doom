import sys, math, pickle, random; sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import numpy as np, freezone as FZ, freezoneint as FI
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb"))
fmt = FZ.build_format(m, sd, rn, [{(): set()} for _ in m]); zb, offs = FZ.zone_bytes(sd, fmt["gid"])
rng = random.Random(3); diffs = []; st = []
for n in range(int(sys.argv[1])):
    zi = rng.randrange(len(m)); p = m[zi]["poly"]
    w = [rng.random() for _ in p]; x = sum(a * v[0] for a, v in zip(w, p)) / sum(w); y = sum(a * v[1] for a, v in zip(w, p)) / sum(w)
    a = rng.randrange(1024); px, py = round(16 * x), round(16 * y)
    E = round(16 * FZ.height(m[zi]["floor"], px / 16, py / 16)) + 16 * 41
    f = FZ.render_walk(fmt, zb, offs, zi, px / 16, py / 16, 2 * math.pi * a / 1024, E / 16)
    s = {}; i = FI.render(fmt, zb, offs, zi, px, py, a, E, s)
    diffs.append(int((f != i).sum())); st.append((s["zones"], s["sides"], s["vertices"], s["clips"], s["divides"]))
d = np.array(diffs); r = np.array(st)
print(len(d), "poses: integer vs float walk: differing in", (d > 0).sum(), "; pixels", d.sum(), "(mean %.2f a frame, worst %d)" % (d.mean(), d.max()))
print("per frame: zones %.1f/%d sides %.1f/%d vertices %.1f/%d clips %.1f/%d divides %.1f/%d (mean/max)" % tuple(v for col in r.T for v in (col.mean(), col.max())))

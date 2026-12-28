import sys, math, pickle, random; sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import numpy as np, freezone as FZ
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb"))
fmt = FZ.build_format(m, sd, rn, [{(): set()} for _ in m])
zb, offs = FZ.zone_bytes(sd, fmt["gid"])
print("bytes: vertices", len(fmt["vb"]), "heights", len(fmt["hb"]), "sides", len(fmt["sb"]), "zones", len(zb), "total", len(fmt["vb"]) + len(fmt["hb"]) + len(fmt["sb"]) + len(zb))
rng = random.Random(3); diffs = []; st = []
for n in range(int(sys.argv[1])):
    zi = rng.randrange(len(m)); p = m[zi]["poly"]
    w = [rng.random() for _ in p]; x = sum(a * v[0] for a, v in zip(w, p)) / sum(w); y = sum(a * v[1] for a, v in zip(w, p)) / sum(w)
    ang = rng.uniform(0, 2 * math.pi); eye = FZ.height(m[zi]["floor"], x, y) + 41
    a = FZ.render(m, sd, rn, x, y, ang, eye); s = {}; b = FZ.render_walk(fmt, zb, offs, zi, x, y, ang, eye, s)
    diffs.append(int((a != b).sum())); st.append((s["zones"], s["sides"], s["columns"], s["depth"]))
r = np.array(st); d = np.array(diffs)
print(len(d), "poses: differing in", (d > 0).sum(), "; pixels differing", d.sum(), "(worst", d.max(), ")")
print("per frame: zones entered mean %.1f max %d; sides facing the eye mean %.1f max %d; window columns mean %.0f max %d; depth max %d" %
      (r[:, 0].mean(), r[:, 0].max(), r[:, 1].mean(), r[:, 1].max(), r[:, 2].mean(), r[:, 2].max(), r[:, 3].max()))
for nm, (z, s, c, _) in {"mean": r.mean(0), "worst": r[r[:, 0].argmax()]}.items(): print(nm, "~%dk cycles before edges/fill/vertices" % ((z * 300 + s * 2500 + c * 200) / 1000))

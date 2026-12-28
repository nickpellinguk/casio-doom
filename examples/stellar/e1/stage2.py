import sys, math, pickle, random, time; sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import numpy as np, freezone as FZ
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb"))
t0 = time.time()
trees = [FZ.build_tree(m, sd, zi, spacing=float(sys.argv[1]), rays=int(sys.argv[2])) for zi in range(len(m))]
fmt = FZ.build_format(m, sd, rn, trees)
print("trees built in %.0fs" % (time.time() - t0))
print("vertices", len(fmt["verts"]), "heights", len(fmt["hts"]), "sides", len(fmt["sides"]),
      "| bytes: vertices", len(fmt["vb"]), "heights", len(fmt["hb"]), "sides", len(fmt["sb"]), "trees", sum(map(len, fmt["tb"])),
      "(largest", max(map(len, fmt["tb"])), ", nodes", sum(len(t) for t in trees), ")")
pickle.dump((trees, fmt), open("/tmp/claude-0/e1/stage2.pkl", "wb"))
rng = random.Random(3); bad = 0; tot = 0; worst = 0
for n in range(60):
    zi = rng.randrange(len(m)); p = m[zi]["poly"]
    w = [rng.random() for _ in p]; x = sum(a * v[0] for a, v in zip(w, p)) / sum(w); y = sum(a * v[1] for a, v in zip(w, p)) / sum(w)
    ang = rng.uniform(0, 2 * math.pi); eye = FZ.height(m[zi]["floor"], x, y) + 41
    a = FZ.render(m, sd, rn, x, y, ang, eye); b = FZ.render_bytes(fmt, zi, x, y, ang, eye)
    d = int((a != b).sum()); tot += d; worst = max(worst, d); bad += d > 0
print("60 poses: differing in", bad, "; pixels differing", tot, "(worst", worst, ")")

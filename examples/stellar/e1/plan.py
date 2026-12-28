import sys, math, pickle; sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import freezone as FZ; from PIL import Image, ImageDraw
m, sd, rn = pickle.load(open(sys.argv[2] if len(sys.argv) > 2 else "/tmp/claude-0/e1/free.pkl", "rb"))
xs = [v[0] for z in m for v in z["poly"]]; ys = [v[1] for z in m for v in z["poly"]]
k = 0.9; pad = 30; X0, Y1 = min(xs) - pad / k, max(ys) + pad / k
im = Image.new("RGB", (int((max(xs) - min(xs)) * k + 2 * pad), int((max(ys) - min(ys)) * k + 2 * pad)), "white"); d = ImageDraw.Draw(im)
P = lambda v: ((v[0] - X0) * k, (Y1 - v[1]) * k)
runs = {}
for zi, ss in enumerate(sd):
    for kk, (p, q, far) in enumerate(ss):
        if far is None: runs.setdefault(rn[(zi, kk)], []).append((p, q))
        else: d.line([P(p), P(q)], fill=(185, 185, 185), width=1)
for r, segs in runs.items():
    for p, q in segs: d.line([P(p), P(q)], fill="black", width=3)
    pts = [v for s in segs for v in s]                     # the run's two far ends, along its direction
    (p, q) = segs[0]; dx, dy = q[0] - p[0], q[1] - p[1]; n = math.hypot(dx, dy); dx, dy = dx / n, dy / n
    ts = [(v[0] - p[0]) * dx + (v[1] - p[1]) * dy for v in pts]
    tm = (min(ts) + max(ts)) / 2; c = (p[0] + tm * dx, p[1] + tm * dy)
    nx, ny = -dy, dx                                       # inward: zones are counter-clockwise, so left of the side
    L = 14 / k
    d.line([P(c), P((c[0] + nx * L, c[1] + ny * L))], fill=(220, 30, 30), width=2)
im.save(sys.argv[1]); print(len(runs), "wall runs;", im.size)

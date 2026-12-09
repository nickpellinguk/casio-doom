"""Checks flight.py's solid station model against per-pixel parity of the clipped faces; writes solid-flight.gif."""
import sys, itertools, numpy as np
MODE_ARG = [a for a in sys.argv[1:] if a in ("station", "both")]; sys.argv = ["x"] + MODE_ARG
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import flight as FL, solid as SD
H, W = 64, 96
def reference(o, cols, P):
    """Parity of the clipped projected black faces and the slot, per pixel centre."""
    m = [[cols[j][i] >> 8 for j in range(3)] for i in range(3)]
    V = [[FL.s16(FL.asr(sum(m[i][j] * v[j] for j in range(3)), o.VSH) + p) for i, p in enumerate(P)] for v in o.VERTS]
    vis, _ = FL.faces_visible(o, cols, P)
    front = [c & 16 == 0 for c in map(FL.code, V)]
    img = np.zeros((H, W), np.uint8); ys, xs = np.mgrid[0:H, 0:W]
    loops = []
    for f in range(len(o.FACES)):
        if not (vis[f] and o.BLACK[f]): continue
        loops.append([(a, b) for a, b, f1, f2 in o.EDGES if f in (f1, f2) and f1 != f2])
    for f in range(len(o.FACES)):
        if vis[f]:
            sl = [(a, b) for a, b, f1, f2 in o.EDGES if f1 == f2 == f]
            if sl: loops.append(sl)
    for edges in loops:
        segs = []
        cut = []
        for a, b in edges:
            if not front[a] and not front[b]: continue
            if front[a] and front[b]: segs.append((FL.proj16(V[a]), FL.proj16(V[b]))); continue
            g, bb = (a, b) if front[a] else (b, a)
            c = FL.proj16(FL.near_cut(V[g], V[bb])); segs.append((FL.proj16(V[g]), c)); cut.append(c)
        if len(cut) == 2: segs.append(tuple(cut))
        inside = np.zeros((H, W), bool)
        for (xa, ya), (xb, yb) in segs:
            if ya == yb: continue
            c = ((ya <= ys) & (ys < yb)) | ((yb <= ys) & (ys < ya))
            xi = xa + (ys - ya) * (xb - xa) / (yb - ya)
            inside ^= c & (xi <= xs)
        img ^= inside
    return img
def check(w, name=""):
    keep = SD.line; SD.line = lambda *a: None
    buf = SD.Buf()
    for o, (cols, P, _) in zip(FL.OBJS, w.bodies): FL.draw_solid(buf, o, cols, P)
    SD.line = keep
    got = buf.image(); ref = np.zeros((H, W), np.uint8)
    for o, (cols, P, _) in zip(FL.OBJS, w.bodies): ref ^= reference(o, cols, P)
    d = got != ref
    run = max((max((len(list(g)) for v, g in itertools.groupby(r) if v), default=0) for r in d), default=0)
    return int(d.sum()), run
if __name__ == "__main__":
    worst = 0; ims = []
    w = FL.World()
    for k in range(600):
        w.step(FL.keys_at(k))
        n, r = check(w); worst = max(worst, r)
        if k % 6 == 0: ims.append(w.draw())
    print("600 frames: worst run", worst)
    import math, random
    extra = FL.dock_cases() if FL.DOCKING else []
    rs = random.Random(3)
    for i in range(60):                                # the ship close up: tumbled, near and through the near plane
        w = FL.World()
        w.bodies[0][0] = FL.axes(rs.uniform(0, 6.3), rs.uniform(-1.5, 1.5), rs.uniform(0, 6.3))
        w.bodies[0][1] = [rs.randint(-900, 900), rs.randint(-600, 600), rs.randint(150, 2500)]
        extra.append(w)
    for i, st in enumerate(extra):
        n, r = check(st); worst = max(worst, r)
        if r > 3: print("case", i, n, r)
    w = FL.dock_demo() if FL.DOCKING else FL.World()
    for k in range(98 if FL.DOCKING else 0):
        w.step(0); n, r = check(w); worst = max(worst, r); ims.append(w.draw())
        if r > 3: print("demo", k, n, r)
    print("worst run", worst)
    from PIL import Image
    pics = [Image.fromarray(np.where(x, 30, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in ims]
    pics[0].save(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".gif") else __import__("os").path.join(FL.HERE, f"solid-flight-{FL.MODE}.gif"), save_all=True, append_images=pics[1:], duration=100, loop=0)

import sys, pickle; sys.path.insert(0, "/tmp/claude-0/e1"); sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import zones as ZS, conv, freezone as FZ
SE = conv.SE; R = conv.REGION | set(conv.STAIRS)
sub = [(s, p) for s, p in ZS.subsectors() if s in R]
st = [p for s, p in sub if s in conv.STAIRS]
x0 = min(v[0] for p in st for v in p); x1 = max(v[0] for p in st for v in p)
w = [s for s in R if s not in conv.STAIRS]
# the ramp: floor from the west landing's (35) to the east room's (24) across the steps; ceiling the higher
f0, f1 = SE[35][0], SE[24][0]; cr = max(SE[35][1], SE[24][1])
b = (f1 - f0) / (x1 - x0); ramp = (f0 - b * x0, b, 0.0)
zs = []
for s, p in sub:
    if s in conv.STAIRS: zs.append(dict(poly=p, key="ramp", floor=ramp, ceil=(cr, 0.0, 0.0)))
    else: zs.append(dict(poly=p, key=(SE[s][0], SE[s][1]), floor=(SE[s][0], 0.0, 0.0), ceil=(SE[s][1], 0.0, 0.0)))
zs = [z for z in zs if len(FZ.clean(z["poly"])) >= 3]
m = FZ.merge(zs); sd = FZ.sides(m); rn = FZ.runs(m, sd)
vs = {(round(v[0], 3), round(v[1], 3)) for z in m for v in z["poly"]}
print("subsectors", len(zs), "-> zones", len(m), "; sides", sum(map(len, sd)), "(walls", sum(1 for s in sd for t in s if t[2] is None),
      ", openings", sum(1 for s in sd for t in s if t[2] is not None), "); wall runs", len(set(rn.values())), "; vertices", len(vs))
pickle.dump((m, sd, rn), open("/tmp/claude-0/e1/free.pkl", "wb"))

import sys, pickle; sys.path.insert(0, "/home/user/casio-doom/examples/stellar"); import freezone as FZ
m, sd, rn = pickle.load(open(sys.argv[1], "rb"))
def mv(v): return (496.0, v[1]) if 497 <= v[0] <= 512.5 and -3340 <= v[1] <= -3120 else v
zs = []
for z in m:
    p = FZ.clean([mv(v) for v in z["poly"]])
    if len(p) >= 3 and FZ.area(p) > 1.0:
        assert FZ.convex(p), p
        zs.append(dict(z, poly=p))
zs = FZ.merge(zs); s2 = FZ.sides(zs); r2 = FZ.runs(zs, s2)
print("zones", len(zs), "sides", sum(map(len, s2)), "(walls", sum(1 for s in s2 for t in s if t[2] is None), ", openings", sum(1 for s in s2 for t in s if t[2] is not None), "); panels", len(set(r2.values())))
pickle.dump((zs, s2, r2), open(sys.argv[2], "wb"))

import sys, pickle; sys.path.insert(0, "/home/user/casio-doom/examples/stellar"); import freezone as FZ
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb")); tol = float(sys.argv[1])
z2, nm = FZ.simplify(m, sd, tol); z2 = FZ.merge(z2); s2 = FZ.sides(z2); r2 = FZ.runs(z2, s2)
print("tol", tol, ": moved", nm, "vertices; zones", len(z2), "sides", sum(map(len, s2)), "(walls", sum(1 for s in s2 for t in s if t[2] is None),
      ", openings", sum(1 for s in s2 for t in s if t[2] is not None), "); panels", len(set(r2.values())))
pickle.dump((z2, s2, r2), open(sys.argv[2], "wb"))

#!/usr/bin/env python3
"""A ladder of stores for the worst window (zone 7's chain, openings 38-40): what each rung stores, what it removes
from the worst frame (pose 238, native profile), and how many distinct stores zone 7 needs (validity) and their
bytes.

Rungs:
  0  nothing (today)
  1  reached set: the sides a ray through the window meets (freezonechain; measured: 8% off pose 238)
  2  window tree: the visits behind the window, each (zone, its entry span lines by identity)
  3  + stretch pieces: per drawn side and span, the cuts (crossing pairs by identity)
  4  face list: each face (side, kind, top line, bottom line) - drawing only
Speed: pose 238's profile groups assigned to what removes them (LOG and EXP split by their callers); rung 4 adds
face setup (2,000 cycles a face). Projection and drawing are kept at every rung.
Stores: per eye the union over 8 headings of the items the symbolic program (freezonestore, near clip) shows
behind the window (visits tagged with its openings): a view-independent, conservative store. Counted on grids of
zone 7 (8 / 4 / 2 units): distinct stores and bytes (3 bytes an item; delta-coded against the previous distinct
store in grid order, 2 bytes a cell).

    python3 examples/stellar/freezoneladder.py
"""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import numpy as np
import freezonestore as S, freezonenative as F, freezoneprof as FP, freezonecells as C, freezone as FZ

ZONE, WIN, POSE = 7, {38, 39, 40}, 238
KEEP = {"VERT (vertex transform)", "MUL", "PROJX/PROJY", "SDVX", "near/guard clip", "frame setup",
        "frame setup (QSQ table init)", "EDGE", "RT/BT (bitmap toggles)", "FINISH (integrate, LCD)", "FACE", "creases",
        "WCORN", "E2_u", "E2_f", "E2_x", "PC_x"}
R2 = {"walk", "ZJOIN", "child windows", "PUSHI", "DRAWSIDE/DRAWPORTAL (setup, L/S pass)"}
R3 = {"spans (stretches, intervals)", "spans (values)", "spans (tests)", "spans (scans)", "spans (choices)", "PIECE0",
      "PIECE", "SCMP", "TIE", "ADIF", "CRLIST", "CRACC", "CROSS2", "CRDOT", "EVALX", "EVALX0"}
R4 = {"SIDE (record, face, near test, projection)", "SDREST", "EREC", "OWNL"}
DECIDE_CALLERS = {"DEPTH", "EVALX", "EVALX0", "CROSS2", "CRDOT", "OWNL"}
RUNG3_CALLERS = {"DEPTH", "EVALX", "EVALX0", "CROSS2", "CRDOT"}


def speed():
    d = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))[POSE]
    g = {}
    for n, c in d["fine"].items(): k = FP.group(n); g[k] = g.get(k, 0) + c
    frame = d["frame"]
    def callers(fn):                                        # LOG / EXP cycles by caller, in proportion to calls
        cl = d["calls"].get(fn, {}); tot = sum(cl.values()) or 1
        return {c: g.get(fn, 0) * n / tot for c, n in cl.items()}
    lx = {}
    for fn in ("LOG", "EXP"):
        for c, v in callers(fn).items(): lx[c] = lx.get(c, 0) + v
    r3_log = sum(v for c, v in lx.items() if c in RUNG3_CALLERS)
    r4_log = sum(v for c, v in lx.items() if c in DECIDE_CALLERS - RUNG3_CALLERS)
    unk = {k for k in g if k not in KEEP | R2 | R3 | R4 | {"LOG", "EXP"}}
    s2 = sum(g.get(k, 0) for k in R2); s3 = sum(g.get(k, 0) for k in R3) + r3_log; s4 = sum(g.get(k, 0) for k in R4) + r4_log
    r1 = 0.08 * frame
    faces = 42 * 2000
    rows = [("0 nothing", frame), ("1 reached set", frame - r1), ("2 + window tree", frame - r1 - s2),
            ("3 + stretch pieces", frame - r1 - s2 - s3), ("4 face list", frame - r1 - s2 - s3 - s4 + faces)]
    # (rung 1's 8% is taken from side work, which rung 4 removes in full: correct the double count)
    rows[4] = ("4 face list", frame - s2 - s3 - s4 - min(r1, 0) + faces - (r1 if False else 0))
    rows[4] = ("4 face list", sum(g.get(k, 0) for k in KEEP) + sum(v for c, v in lx.items() if c not in DECIDE_CALLERS) + faces
               + sum(g.get(k, 0) for k in unk))
    print(f"pose {POSE}: {frame:,} cycles; unassigned groups: {sorted(unk) or 'none'}")
    for name, c in rows: print(f"  rung {name:20s} {c:10,.0f}  ({frame / c:.2f}x)")
    return rows


def items(fmt, zb, offs, px, py, E):
    """The union over 8 headings of each rung's items behind the window."""
    r2, r3, r4 = set(), set(), set()
    for a in range(0, 1024, 128):
        S.TAGS = []
        _, prog = S.render(fmt, zb, offs, ZONE, px, py, a, E)
        tags = S.TAGS; S.TAGS = None
        for (zi, entry, sv), t in zip(prog, tags):
            if not t or not t <= WIN: continue
            ent = frozenset((T, B) for T, B, _ in entry)
            for T, B in ent: r2.add((zi, T, B))
            for g, o, sts in sv:
                if o != "drawn": continue
                for rec in sts:
                    if len(rec) == 2 and rec[1] == "miss": continue
                    si = rec[0][1]; T, B = entry[si][0], entry[si][1]
                    for r in rec[1:]:
                        if r[0] == "cuts": r3.add((zi, g, T, B, r[1]))
                        elif r[0] == "wall" and r[3]: r4.add((g, "W", r[1], r[2]))
                        elif r[0] == "open":
                            for x in r[1:]:
                                if x[0] in ("lintel", "step"): r4.add((g, x[0], x[1], x[2]))
    return frozenset(r2), frozenset(r2 | r3), frozenset(r4)


def stores():
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for z_, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(z_, i)] = t[2] is None
    vt = C.Vert()
    fl = zones[ZONE]["floor"]; fl = fl[0] if isinstance(fl, (tuple, list)) else fl
    E = 16 * fl + 16 * 41
    for h in (8.0, 4.0, 2.0):
        pts = vt.grid(ZONE, h); seqs = ([], [], [])
        for x, y in pts:
            for i, it in enumerate(items(fmt, zb, offs, round(16 * x), round(16 * y), E)): seqs[i].append(it)
        out = [f"h = {h:3.1f}: {len(pts)} eyes;"]
        for name, seq in zip(("2 window tree", "3 + pieces", "4 face list"), seqs):
            ds = set(seq); prev = None; seen = set(); dl = 0
            for p in seq:
                if p in seen: continue
                seen.add(p); dl += 2 + 3 * (len(p) if prev is None else len(p ^ prev)); prev = p
            out.append(f"{name}: {len(ds):5d} stores, mean {np.mean([len(p) for p in ds]):4.0f} items, {dl:8,} B delta")
        print("  ".join(out), flush=True)


if __name__ == "__main__" and not sys.argv[1:]:
    speed()
    stores()


def coarse(h=4.0, cells=(64, 32, 16)):
    """Conservative stores: per square cell (side c), the union of its eyes' items; against each eye's exact
    items: the overhead (items a frame processes beyond its own) and the bytes (3 an item, 2 a cell)."""
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for z_, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(z_, i)] = t[2] is None
    vt = C.Vert()
    fl = zones[ZONE]["floor"]; fl = fl[0] if isinstance(fl, (tuple, list)) else fl
    E = 16 * fl + 16 * 41
    pts = vt.grid(ZONE, h); its = [items(fmt, zb, offs, round(16 * x), round(16 * y), E) for x, y in pts]
    for c in cells:
        key = [(int(x // c), int(y // c)) for x, y in pts]
        out = [f"cells {c:2d}: {len(set(key)):3d} cells;"]
        for i, name in enumerate(("2 window tree", "3 + pieces", "4 face list")):
            un = {}
            for k, it in zip(key, its): un[k] = un.get(k, frozenset()) | it[i]
            over = np.mean([len(un[k]) / max(1, len(it[i])) for k, it in zip(key, its)])
            by = sum(2 + 3 * len(v) for v in un.values())
            out.append(f"{name}: {by:7,} B, a frame processes {over:.2f}x its own items")
        print("  ".join(out), flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["coarse"]:
    coarse()

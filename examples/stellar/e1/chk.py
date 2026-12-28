import os, sys; os.environ["RAMPS"] = "1"; os.environ["LEVEL_CELLS"] = "/tmp/claude-0/e1/cells.pkl"
sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import dungeon as D, zonewalk as ZW, zoneportal as ZP
print("zones", len(ZW.ZONES), "sides", sum(len(s) for s in ZP.SIDES))
bad = 0
for z in range(len(ZW.ZONES)):
    for sd in ZP.SIDES[z]:
        ax, pos, a0, a1, sgn, far = sd
        P0 = ZP.side_pt(sd, 0); (wr, op) = ZP.faces(z, far, P0); fl, ce = ZP.heights(z, P0)
        hs = {fl, ce} | {v for f in wr for v in f} | (set(op) if op else set())
        if far is not None: hs |= set(ZP.heights(far, P0))
        if len(hs) > 4:
            bad += 1
            if bad < 6: print("zone", z, ZW.ZONES[z], D.CELLS[ZW.ZONES[z][:2]], "far", far, far is not None and D.CELLS[ZW.ZONES[far][:2]], sorted(hs))
print("sides over 4 heights", bad)

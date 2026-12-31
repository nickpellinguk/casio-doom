import os, sys; os.environ["RAMPS"] = "1"; os.environ["LEVEL_CELLS"] = "/tmp/claude-0/e1/cells.pkl"
sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
src = open("/home/user/casio-doom/examples/stellar/zonepolyflat.py").read()
src = src.replace("    assert len(hs) <= 4\n", "    if len(hs) > 4: BAD.append((z, s, [M.HEIGHTS[k] / 256 for k in hs]))\n")
src = src.replace("SIDEB = [side_bytes(z, s) for (z, s) in GID]", "BAD = []\nSIDEB = [side_bytes(z, s) for (z, s) in GID]\nprint(len(BAD), 'bad sides');\nimport zonewalk as ZW2, dungeon as D2\nfor z, s, h in BAD[:8]: print(z, ZW2.ZONES[z], D2.CELLS[ZW2.ZONES[z][:2]], ZP.SIDES[z][s], h)\nraise SystemExit")
g = {"__name__": "zpf", "__file__": "/home/user/casio-doom/examples/stellar/zonepolyflat.py"}
exec(compile(src, "zpf", "exec"), g)

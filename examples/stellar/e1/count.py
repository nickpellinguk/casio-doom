import os, sys, pickle; sys.path.insert(0, "/tmp/claude-0/e1"); import conv
pickle.dump(conv.cells(), open(sys.argv[1], "wb"))
os.environ["RAMPS"] = "1"; os.environ["LEVEL_CELLS"] = sys.argv[1]
sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import zonewalk as ZW, zoneportal as ZP
print("CS", conv.CS, "cells", len(ZW.CELLS), "zones", len(ZW.ZONES), "sides", sum(len(s) for s in ZP.SIDES))

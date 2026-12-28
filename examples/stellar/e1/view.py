import os, sys; os.environ["RAMPS"] = "1"; os.environ["LEVEL_CELLS"] = "/tmp/claude-0/e1/cells64.pkl"
sys.path.insert(0, "/home/user/casio-doom/examples/stellar"); sys.path.insert(0, "/tmp/claude-0/e1"); import importlib.util as IU; s0 = IU.spec_from_file_location("zoneint", "/tmp/claude-0/e1/zoneint.py"); m0 = IU.module_from_spec(s0); sys.modules["zoneint"] = m0; s0.loader.exec_module(m0); sp = IU.spec_from_file_location("zonepolyflat", "/tmp/claude-0/e1/zonepolyflat.py"); m = IU.module_from_spec(sp); sys.modules["zonepolyflat"] = m; sp.loader.exec_module(m); sp2 = IU.spec_from_file_location("zonestep", "/tmp/claude-0/e1/zonestep.py"); m2 = IU.module_from_spec(sp2); sys.modules["zonestep"] = m2; sp2.loader.exec_module(m2)
import numpy as np; from PIL import Image
import dungeon as D, zonewalk as ZW
print("zones", len(ZW.ZONES))
import zonestep as S, conv
SEC = S.sectors()
x, z = conv.start(); fl = D.CELLS[(int(x), int(z))][0]
out = []
for a in (0, 128, 256, 768):                      # north, NE, east, west (1024 a turn)
    on = S.render(round(256 * x), round(256 * z), a, round(256 * (fl + 41 / conv.CS)), SEC)
    out.append(np.where(on, 255, 0).astype(np.uint8).repeat(4, 0).repeat(4, 1))
im = np.zeros((2 * 256 + 8, 2 * 384 + 8), np.uint8) + 90
for k, o in enumerate(out): im[(k // 2) * 264:(k // 2) * 264 + 256, (k % 2) * 392:(k % 2) * 392 + 384] = o
Image.fromarray(im).save(sys.argv[1])

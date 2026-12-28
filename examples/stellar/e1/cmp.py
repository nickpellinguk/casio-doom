import os, sys; os.environ["RAMPS"] = "1"; os.environ["LEVEL_CELLS"] = "/tmp/claude-0/e1/cells64.pkl"
sys.path.insert(0, "/tmp/claude-0/e1")
import importlib.util as IU
for nm in ("zoneint", "zonepolyflat", "zonestep"):
    sp = IU.spec_from_file_location(nm, "/tmp/claude-0/e1/%s.py" % nm); m = IU.module_from_spec(sp); sys.modules[nm] = m
    sys.path.insert(1, "/home/user/casio-doom/examples/stellar")
    if nm == "zoneint": sp.loader.exec_module(m)
sys.modules["zonepolyflat"].__spec__.loader.exec_module(sys.modules["zonepolyflat"]); sys.modules["zonestep"].__spec__.loader.exec_module(sys.modules["zonestep"])
import numpy as np, math; from PIL import Image
import dungeon as D, conv, ref
S = sys.modules["zonestep"]; SEC = S.sectors(); CS = conv.CS
poses = [tuple(map(float, p.split(","))) for p in sys.argv[2:]]      # doom x, y, angle (deg, 0 north, clockwise)
rows = []
for x, y, ad in poses:
    cx, cz = (x - conv.X0) / CS, (y - conv.Y0) / CS
    sec = conv.sec_at(x, y); fl = conv.SE[sec][0]
    a = round(ad / 360 * 1024) % 1024
    mine = S.render(round(256 * cx), round(256 * cz), a, round(256 * ((fl + 41 - conv.BASE) / CS)), SEC)
    theirs = ref.view(x, y, math.radians(ad), fl + 41)
    rows.append((theirs, ~mine))
K = 3; out = np.zeros((len(rows) * (64 * K + 6), 2 * 96 * K + 6), np.uint8) + 110
for r, (t, m) in enumerate(rows):
    for c, im in enumerate((t, m)):
        out[r * (64 * K + 6):r * (64 * K + 6) + 64 * K, c * (96 * K + 6):c * (96 * K + 6) + 96 * K] = np.where(im, 255, 0).astype(np.uint8).repeat(K, 0).repeat(K, 1)
Image.fromarray(out).save(sys.argv[1]); print("ok")

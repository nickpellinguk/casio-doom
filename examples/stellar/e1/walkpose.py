import sys, math, pickle; sys.path.insert(0, "/home/user/casio-doom/examples/stellar")
import numpy as np, freezone as FZ, freezoneint as FI
from PIL import Image
m, sd, rn = pickle.load(open("/tmp/claude-0/e1/free.pkl", "rb"))
fmt = FZ.build_format(m, sd, rn, [{(): set()} for _ in m]); zb, offs = FZ.zone_bytes(sd, fmt["gid"])
WAY = [(1056, -3420), (900, -3250), (620, -3250), (420, -3250), (360, -3232), (60, -3232), (0, -3310), (-30, -3232), (0, -3150), (90, -3232), (360, -3232), (420, -3250),
       (760, -3250), (1100, -3150), (1250, -3150), (1260, -3000), (1300, -2900), (1300, -2700), (1430, -2490)]
x, y, a = 1056.0, -3616.0, 0                     # a: 1/1024 turn, 0 north, clockwise
STEP, TURN = 12.0, 10
POSES = []; BLOCK = []; frames = []; pal = [16, 16, 16, 235, 235, 235] + [0] * 762
def shot():
    px, py = round(16 * x), round(16 * y); z = FZ.zone_at(m, px / 16, py / 16)
    E = round(16 * FZ.height(m[z]["floor"], px / 16, py / 16)) + 16 * 41
    POSES.append((px, py, a, z, E))
    img = FI.render(fmt, zb, offs, z, px, py, a, E).astype(np.uint8).repeat(4, 0).repeat(4, 1)
    im = Image.fromarray(img, "P"); im.putpalette(pal); frames.append(im)
for _ in range(6): shot()
for wx, wy in WAY:
    for _ in range(400):
        dx, dy = wx - x, wy - y
        if math.hypot(dx, dy) < STEP: break
        want = round(math.atan2(dx, dy) / (2 * math.pi) * 1024) % 1024; d = (want - a + 512) % 1024 - 512
        a = (a + max(-TURN, min(TURN, d))) % 1024
        if abs(d) < 96:
            nx, ny = x + STEP * math.sin(2 * math.pi * a / 1024), y + STEP * math.cos(2 * math.pi * a / 1024)
            if FZ.zone_at(m, nx, ny) is not None: x, y = nx, ny
            else: BLOCK.append((round(nx), round(ny)))
        shot()
for _ in range(10): shot()
frames[0].save(sys.argv[1], save_all=True, append_images=frames[1:], duration=80, loop=0)
print(len(frames), "frames; blocked moves", len(BLOCK), BLOCK[:5])

import json; json.dump(POSES, open('/tmp/claude-0/e1/poses.json', 'w'))

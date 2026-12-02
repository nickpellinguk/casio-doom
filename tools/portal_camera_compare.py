#!/usr/bin/env python3
"""Compare the portal model's two ways of finding the far view, against exact (float) geometry.

legs:   distance to the portal + an exit ray from the other portal, joined with the log-add table G
camera: the near cast run again from the eye carried through the portal (portalmodel.eye_through)
Writes out/portal_camera_compare.png: per pose, legs | camera | differences (red)."""
import math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portalmodel as PM, logcast as LC
from PIL import Image

T = PM.tables(); PM._init(); K = PM.K
POSES = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (200, 200, 400), (40, 128, 384), (60, 128, 400), (138, 228, 442)]


def both(cx, cz, yaw):
    r = {}
    for v in (False, True):
        PM.VIRTUAL = v; c = PM.frame(cx, cz, yaw, T); r[v] = (c, PM.image(c, PM.avatar(cx, cz, yaw, T)))
    PM.VIRTUAL = False
    return r


def exact(cx, cz, yaw, i, which):
    a = (yaw + i - PM.MID) % PM.NA; a2 = (a + PM.NA // 4 if which == 'A' else a - PM.NA // 4) % PM.NA
    ex, ez = PM.eye_through(which, cx, cz); th = a2 * LC.STEP; dx, dz = math.sin(th), math.cos(th)
    ts = [((256 - ex) / dx if dx > 0 else -ex / dx, 'x')] if abs(dx) > 1e-9 else []
    ts += [((256 - ez) / dz if dz > 0 else -ez / dz, 'z')] if abs(dz) > 1e-9 else []
    t, side = min(ts); u = ez + t * dz if side == 'x' else ex + t * dx
    return 2 ** (T["LC"][i] / K) / t, PM.par(math.floor(u))


if __name__ == "__main__":
    random.seed(1); poses = POSES + [(random.randint(8, 248), random.randint(8, 248), random.randrange(512)) for _ in range(400)]
    seam = {False: 0, True: 0}; herr = {False: 0.0, True: 0.0}; px = []; ncol = 0
    sheet = Image.new("RGB", (3 * 292, len(POSES) * 196), (255, 255, 255))
    for n, (cx, cz, yaw) in enumerate(poses):
        r = both(cx, cz, yaw)
        if not any(c[2] for c in r[False][0]): continue
        px.append(sum(r[False][1][y][x] != r[True][1][y][x] for y in range(64) for x in range(96)))
        for i, (c0, c1) in enumerate(zip(r[False][0], r[True][0])):
            if not c0[2] or c0[2][1:3] == c1[2][1:3]: continue
            h, s = exact(cx, cz, yaw, i, c0[2][3]); ncol += 1
            for v, c in ((False, c0), (True, c1)): seam[v] += c[2][2] == s; herr[v] += abs(c[2][1] - h)
        if n < len(POSES):
            i0, i1 = r[False][1], r[True][1]
            for k, img in enumerate((i0, i1)):
                im = Image.new("L", (96, 64)); im.putdata([40 if v else 220 for row in img for v in row])
                sheet.paste(im.resize((288, 192), Image.NEAREST).convert("RGB"), (k * 292, n * 196))
            im = Image.new("RGB", (96, 64))
            im.putdata([(230, 40, 40) if i0[y][x] != i1[y][x] else ((40, 40, 40) if i1[y][x] else (220, 220, 220))
                        for y in range(64) for x in range(96)])
            sheet.paste(im.resize((288, 192), Image.NEAREST), (2 * 292, n * 196))
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
    sheet.save(os.path.join(root, "out", "portal_camera_compare.png")); px.sort()
    print(f"{len(px)} poses with a portal: pixels changed median {px[len(px) // 2]}, max {px[-1]} (of 6,144)")
    print(f"{ncol} far columns differ; seam matches exact geometry: legs {seam[False]}, camera {seam[True]};"
          f" total height error: legs {herr[False]:.1f}, camera {herr[True]:.1f}")

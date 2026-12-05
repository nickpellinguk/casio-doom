#!/usr/bin/env python3
"""Offline face culling per (map cell, view): the views native.AK are exact angles.

A face is dropped for a cell and view only if, for every position in the cell, the native
renderer would reject it anyway: both corners behind the near plane, or both corners in front
and beyond the same screen edge (the quick side reject). Dropping it can't change a pixel."""
import zones as Z, zfix as M, native as N


def _cz(ex, ey, px, py, ang):
    (r0, r1), (f0, f1) = M.trig(ang)
    return (ex * 256 - px) * r0 + (ey * 256 - py) * r1, (ex * 256 - px) * f0 + (ey * 256 - py) * f1   # 16 c, 16 z


def culled(cx, cy, ang, f):
    # c and z are linear in the position, so their extremes over the cell are at its corners
    ps = [(x, y) for x in (cx * 256, cx * 256 + 255) for y in (cy * 256, cy * 256 + 255)]
    a, b = M.face_info(f)
    if all((_cz(*e, px, py, ang)[1] >> 4) < M.NEAR for e in (a, b) for px, py in ps):
        return True
    # side: z >= 0 and sg*c - (z>>1) - (z>>2) - 3 >= 0, bounded below by sg*C/16 - 1 - 0.75 Z/16 - 3
    for sg in (1, -1):
        if all(Zv >= 0 and sg * C / 16 - 1 - 0.75 * Zv / 16 - 3 > 0
               for e in (a, b) for px, py in ps for C, Zv in [_cz(*e, px, py, ang)]):
            return True
    return False


def masks(entries):
    """{(cx, cy): [VIEWS x 5 bytes]}: bit i of a view's mask = keep list entry i of the cell's zone."""
    out = {}
    for zi, (x0, y0, x1, y1) in enumerate(Z.ZONES):
        n = len(entries[zi]); assert n <= 40
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                vs = []
                for k in range(N.VIEWS):
                    m = sum(1 << i for i, (f, sd) in enumerate(entries[zi]) if not culled(cx, cy, N.AK[k], f))
                    vs.append(m.to_bytes(5, "little"))
                out[(cx, cy)] = vs
    return out


if __name__ == "__main__":
    lists = [Z.build_zone(z) for z in Z.ZONES]
    straddle = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    entries = M.face_list_entries(lists, straddle)
    ms = masks(entries)
    tot = sum(len(entries[zi]) * N.VIEWS * (z[2] - z[0] + 1) * (z[3] - z[1] + 1) for zi, z in enumerate(Z.ZONES))
    kept = sum(bin(int.from_bytes(b, "little")).count("1") for vs in ms.values() for b in vs)
    print(f"{len(ms)} cells; entries kept {kept}/{tot} ({100 * kept / tot:.0f}%)")

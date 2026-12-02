#!/usr/bin/env python3
"""Offline face culling per (zone, 16-step angle sector), conservative and exact.

A face is dropped from a zone's list for a sector only if, for every position in the zone and
every angle in the sector, the native renderer would reject it anyway: both corners behind the
near plane, or both corners in front and beyond the same screen edge (the quick reject)."""
import zones as Z, zfix as M

SECT = 16


def _cz(ex, ey, px, py, ang):
    (r0, r1), (f0, f1) = M.trig(ang)
    C = (ex * 256 - px) * r0 + (ey * 256 - py) * r1
    Zv = (ex * 256 - px) * f0 + (ey * 256 - py) * f1
    return C, Zv                                     # c = C >> 4, z = Z >> 4


def culled(zone, sector, f):
    x0, y0, x1, y1 = zone
    ps = [(x, y) for x in (x0 * 256, x1 * 256 + 255) for y in (y0 * 256, y1 * 256 + 255)]
    a, b = M.face_info(f)
    angs = range(sector * SECT, sector * SECT + SECT)
    # near: z < NEAR everywhere for both corners (z linear in position: extremes at the rect corners)
    if all((_cz(*e, px, py, g)[1] >> 4) < M.NEAR for e in (a, b) for px, py in ps for g in angs):
        return True
    # quick reject: z >= 0 and sg*c - (z>>1) - (z>>2) > 2; bounded below by sg*C/16 - 1 - 0.75 Z/16
    for sg in (1, -1):
        ok = True
        for e in (a, b):
            for g in angs:
                for px, py in ps:
                    C, Zv = _cz(*e, px, py, g)
                    if Zv < 0 or sg * C / 16 - 1 - 0.75 * Zv / 16 <= 3: ok = False; break
                if not ok: break
            if not ok: break
        if ok: return True
    return False


def sector_entries(entries):
    """[zone][sector] -> the zone's (face, straddle) list with culled faces removed (order kept)."""
    return [[[(f, sd) for f, sd in entries[zi] if not culled(z, s, f)] for s in range(256 // SECT)]
            for zi, z in enumerate(Z.ZONES)]


if __name__ == "__main__":
    lists = [Z.build_zone(z) for z in Z.ZONES]
    straddle = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    entries = M.face_list_entries(lists, straddle)
    se = sector_entries(entries)
    full = sum(len(e) for e in entries) * 16; kept = sum(len(l) for z in se for l in z)
    print(f"entries kept {kept}/{full} ({100 * kept / full:.0f}%)")
    print("unique bytes", sum(len(l) + 0 for l in {tuple(l) for z in se for l in z}))

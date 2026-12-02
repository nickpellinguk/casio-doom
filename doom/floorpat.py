#!/usr/bin/env python3
"""Row-pattern floor (Python model): each (dir, row, depth phase) row is a precomputed bit string from
period start 0, 95 + one period pixels long; per frame a row is that string shifted by shrink[f0].
Checks pixel-exactness against floorsh.floor_int and reports the table size."""
import floorsh as S, zfloor as FZ, zfix as M, zones as Z

W, H, HOR = 95, 63, 31


def patterns():
    T = S.IT = S.IT or S.int_tables(); P = {}
    for cd in (0, 1):
        for y in range(S.Y0, H):
            rt = T[cd]["rows"][y]; sh = rt["SH"]; n = W + rt["PER"] // 2 + 2
            for ph in range(32):
                bits = [0] * n; runs = T[cd]["sl"][ph]; st = 0
                while runs and (st >> 1) < n:
                    x = st >> 1
                    for g, l in runs:
                        x += sh[g]
                        for xx in range(x, x + sh[l] + 1):
                            if xx < n: bits[xx] = 1
                        x += sh[l]
                    st += rt["PER"]
                P[cd, y, ph] = bits
    return P


def floor_pat(img, cols, px, py, k, P):
    T = S.IT; cd, (ca, cb, cr, cs) = FZ.view_consts(k)
    pf = ((px * ca + py * cb) >> 12) & 0xFFFF; pr = ((px * cr + py * cs) >> 12) & 0xFFFF
    wb = [FZ.wall_bottom(c) for c in cols]
    for y in range(HOR + 1, S.Y0):
        for x in range(W):
            if y >= wb[x]: img[y][x] = FZ.GREYROW[y % 4][x % 4]
    for y in range(S.Y0, H):
        rt = T[cd]["rows"][y]
        bits = P[cd, y, ((pf + rt["DR"]) & 0xFF) >> 3]; s = rt["SH"][((pr + rt["U0"]) & 0xFF) >> 3]
        for x in range(W):
            if bits[x + s] and y >= wb[x]: img[y][x] = 0


if __name__ == "__main__":
    P = patterns()
    lists = [Z.build_zone(z) for z in Z.ZONES]
    stt = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    E = M.face_list_entries(lists, stt); Z.STRADDLE[:] = stt
    ok = True
    for (x, y, k) in [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6)]:
        px, py = round(x * 256), round(y * 256); cols = M.frame_simple(px, py, FZ.AK[k], E)
        a = M.to_image(cols); S.floor_int(a, cols, px, py, k)
        b = M.to_image(cols); floor_pat(b, cols, px, py, k, P)
        d = sum(a[r][c] != b[r][c] for r in range(H) for c in range(W)); ok &= d == 0
        print(f"({x}, {y}, {30 * k}): diffs {d}")
    # every sideways phase too, on a blank frame
    bad = 0
    for k in range(12):
        for px in range(0, 4096, 37):
            cols = [None] * W; a = M.to_image(cols); b = M.to_image(cols)
            S.floor_int(a, cols, px, 900, k); floor_pat(b, cols, px, 900, k, P)
            bad += a != b
    print("sweep mismatching frames:", bad)
    u = {bytes(v) for v in P.values()}
    print(f"unique patterns {len(u)}, {sum((len(v) + 7) // 8 for v in u)} bytes; all exact: {ok and not bad}")

#!/usr/bin/env python3
"""Option A prototype: build the floor as row bit-masks, then transpose 8 rows at a time into
LCD column bytes and AND with a per-column wall mask (no per-pixel wall test, no per-pixel RMW).
Checks pixel-exactness against floorsh.floor_int and counts the work units."""
import floorsh as S, zfloor as FZ, zfix as M, zones as Z

W, H, HOR, Y0 = 95, 63, 31, 39
NB = (W + 7) // 8                                  # 12 row bytes (bit 7 = leftmost x)


def row_masks(px, py, k, st):
    if S.IT is None: S.IT = S.int_tables()
    cd, (ca, cb, cr, cs) = FZ.view_consts(k); T = S.IT[cd]
    pf = ((px * ca + py * cb) >> 12) & 0xFFFF; pr = ((px * cr + py * cs) >> 12) & 0xFFFF
    rows = {}
    for y in range(Y0, H):
        m = [0] * NB; rows[y] = m
        rt = T["rows"][y]; sh = rt["SH"]
        runs = T["sl"][((pf + rt["DR"]) & 0xFF) >> 3]
        if not runs: continue
        start = -2 * sh[((pr + rt["U0"]) & 0xFF) >> 3]; done = False
        while start < 2 * W and not done:
            x = (start >> 1) + 64
            for gap, ln in runs:
                x += sh[gap]
                if x >= 64 + W: done = True; break
                a, b = max(x, 64) - 64, min(x + sh[ln], 64 + W - 1) - 64
                if a <= b:                         # set bits a..b: edge masks + whole bytes
                    st["runs"] += 1
                    ba, bb = a >> 3, b >> 3
                    for i in range(ba, bb + 1):
                        lo = a - i * 8 if i == ba else 0; hi = b - i * 8 if i == bb else 7
                        m[i] |= (0xFF >> lo) & (0xFF << (7 - hi)) & 0xFF
                        st["rowbytes"] += 1
                x += sh[ln]
            start += rt["PER"]
    return rows


def floor_band(img, cols, px, py, k, st):
    wb = [FZ.wall_bottom(c) for c in cols]
    for y in range(HOR + 1, Y0):                   # grey rows unchanged from floor_int
        for x in range(W):
            if y >= wb[x]: img[y][x] = FZ.GREYROW[y % 4][x % 4]
    rows = row_masks(px, py, k, st)
    for band in range(Y0 >> 3, (H + 7) >> 3):      # LCD bands that hold floor rows
        ys = [y for y in range(band * 8, band * 8 + 8) if Y0 <= y < H]
        if not any(any(rows[y]) for y in ys): st["empty_bands"] += 1; continue
        for i in range(NB):                        # one 8x8 transpose per row byte
            if not any(rows[y][i] for y in ys): st["skip_tr"] += 1; continue
            st["transposes"] += 1
            for x in range(i * 8, min(W, i * 8 + 8)):
                col = 0
                for y in ys:
                    if rows[y][i] >> (7 - (x - i * 8)) & 1: col |= 1 << (y - band * 8)
                wm = (0xFF << max(0, wb[x] - band * 8)) & 0xFF if wb[x] < band * 8 + 8 else 0
                col &= wm; st["colbytes"] += 1
                for y in ys:
                    if col >> (y - band * 8) & 1: img[y][x] = 0
    return img


if __name__ == "__main__":
    lists = [Z.build_zone(z) for z in Z.ZONES]
    stt = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    E = M.face_list_entries(lists, stt); Z.STRADDLE[:] = stt
    views = [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6)]
    for (x, y, k) in views:
        px, py = round(x * 256), round(y * 256)
        cols = M.frame_simple(px, py, FZ.AK[k], E)
        ref = M.to_image(cols); S.floor_int(ref, cols, px, py, k)
        new = M.to_image(cols); st = dict(runs=0, rowbytes=0, transposes=0, skip_tr=0, colbytes=0, empty_bands=0)
        floor_band(new, cols, px, py, k, st)
        lit = sum(1 for yy in range(Y0, H) for xx in range(W) if ref[yy][xx] == 0 and new[yy][xx] == 0)
        print(f"({x},{y},{30*k:3}) exact={ref == new} {st} lit={lit}")

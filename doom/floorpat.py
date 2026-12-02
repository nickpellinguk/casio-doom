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


# ---------------------------------------------------------------- native tables
# Per (dir, row): a block = [pattern offset for each slice id] + the row's patterns, overlap-merged.
# Pattern bits are stored INVERTED (0 = lit), bit i of byte b = pixel 8b + i (LSB leftmost).
# A row fetches 13 bytes at offset + (s >> 3) and shifts right by s & 7 (s = shrink[f0]).

def slice_ids():
    T = S.IT = S.IT or S.int_tables(); ids = {}
    for cd in (0, 1):
        u = []
        for ph in range(32):
            sl = tuple(T[cd]["sl"][ph])
            if sl not in u: u.append(sl)
        ids[cd] = [u.index(tuple(T[cd]["sl"][ph])) for ph in range(32)], u
    return ids


def _bits(cd, y, runs, n):
    rt = S.IT[cd]["rows"][y]; sh = rt["SH"]; bits = [0] * n; st = 0
    while runs and (st >> 1) < n:
        x = st >> 1
        for g, l in runs:
            x += sh[g]
            for xx in range(x, x + sh[l] + 1):
                if xx < n: bits[xx] = 1
            x += sh[l]
        st += rt["PER"]
    return bits


def _pack(bits):
    nb = (len(bits) + 7) // 8; v = [0] * nb; m = [0] * nb
    for i, b in enumerate(bits): v[i >> 3] |= (1 - b) << (i & 7); m[i >> 3] |= 1 << (i & 7)
    return v, m


def _fits(av, am, o, bv, bm):
    return all(((av[o + i] ^ bv[i]) & am[o + i] & bm[i]) == 0 for i in range(len(bv)))


def _merge(items):
    items = [it for i, it in enumerate(items)
             if not any(j != i and (len(o[0]) > len(it[0]) or (len(o[0]) == len(it[0]) and j < i)) and
                        any(_fits(*o, k, *it) for k in range(len(o[0]) - len(it[0]) + 1)) for j, o in enumerate(items))]
    while len(items) > 1:
        best = (0, 0, 1)
        for i, (av, am) in enumerate(items):
            for j, (bv, bm) in enumerate(items):
                if i == j: continue
                for k in range(min(len(av), len(bv)), best[0], -1):
                    if _fits(av, am, len(av) - k, bv[:k], bm[:k]): best = (k, i, j); break
        k, i, j = best
        if k == 0: break
        (av, am), (bv, bm) = items[i], items[j]; v, m = av[:], am[:]
        for t in range(k):
            p = len(av) - k + t; v[p] |= bv[t] & bm[t]; m[p] |= bm[t]
        items = [it for t, it in enumerate(items) if t not in (i, j)] + [(v + bv[k:], m + bm[k:])]
    return items


def row_blocks():
    """{(cd, y): bytes} and the per-direction slice map."""
    ids = slice_ids(); out = {}
    for cd in (0, 1):
        _, sls = ids[cd]
        for y in range(S.Y0, H):
            n = S.IT[cd]["rows"][y]["SH"][31] + 96
            pats = [_pack(_bits(cd, y, list(sl), n)) for sl in sls]
            pieces = _merge([(v[:], m[:]) for v, m in pats])
            body = []; bm = []
            for v, m in pieces: body += v; bm += m
            hdr = len(sls); offs = []
            for v, m in pats:
                o = next(k for k in range(len(body) - len(v) + 1) if _fits(body, bm, k, v, m)); offs.append(hdr + o)
            blk = bytes(offs) + bytes(b | (~m & 0xFF) for b, m in zip(body, bm))       # don't-care bits: 1 (unlit)
            assert max(offs) + (S.IT[cd]["rows"][y]["SH"][31] >> 3) + 13 <= 256 + 13 and max(offs) + (S.IT[cd]["rows"][y]["SH"][31] >> 3) <= 255
            out[cd, y] = blk
    return out, ids


def floor_blocks_model(img, cols, px, py, k, blocks, ids):
    """Floor exactly as the native code computes it from the tables (for checking the tables)."""
    T = S.IT; cd, (ca, cb, cr, cs) = FZ.view_consts(k)
    pf = ((px * ca + py * cb) >> 12) & 0xFFFF; pr = ((px * cr + py * cs) >> 12) & 0xFFFF
    wb = [FZ.wall_bottom(c) for c in cols]
    for y in range(HOR + 1, S.Y0):
        for x in range(W):
            if y >= wb[x]: img[y][x] = FZ.GREYROW[y % 4][x % 4]
    for y in range(S.Y0, H):
        rt = T[cd]["rows"][y]; blk = blocks[cd, y] + bytes(16)
        sid = ids[cd][0][((pf + rt["DR"]) & 0xFF) >> 3]; s = rt["SH"][((pr + rt["U0"]) & 0xFF) >> 3]
        o = blk[sid] + (s >> 3); v = int.from_bytes(blk[o:o + 13], "little") >> (s & 7)
        for x in range(W):
            if not (v >> x) & 1 and y >= wb[x]: img[y][x] = 0


def check_blocks():
    blocks, ids = row_blocks()
    lists = [Z.build_zone(z) for z in Z.ZONES]
    stt = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    E = M.face_list_entries(lists, stt); Z.STRADDLE[:] = stt
    bad = 0
    for (x, y, k) in [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6)]:
        px, py = round(x * 256), round(y * 256); cols = M.frame_simple(px, py, FZ.AK[k], E)
        a = M.to_image(cols); S.floor_int(a, cols, px, py, k)
        b = M.to_image(cols); floor_blocks_model(b, cols, px, py, k, blocks, ids); bad += a != b
    for k in range(12):
        for px in range(0, 4096, 37):
            cols = [None] * W; a = M.to_image(cols); b = M.to_image(cols)
            S.floor_int(a, cols, px, 900, k); floor_blocks_model(b, cols, px, 900, k, blocks, ids); bad += a != b
    print(f"blocks: {sum(len(b) for b in blocks.values())} bytes, slices {len(ids[0][1])}/{len(ids[1][1])}; mismatching frames {bad}")

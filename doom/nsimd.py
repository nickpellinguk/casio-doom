#!/usr/bin/env python3
"""Phase 2 as block (SIMD-in-time) passes: a cost and range model.

The NM-320 is cheap at whole-run operations (ldm 46, an 8-byte addm/andm/orm/xrm 38, stm 8 + 4n) and at
single-byte table loads with the offset in a bank-0 register (ld_ro 18), and expensive at everything
else (about 10 cycles an instruction). So the column pass is built from those alone:

  lanes      4 columns of 16-bit log values per 8-register run; a broadcast operand (the face's constant
             x4) applied by one addm0 / subm0, borrow-free by bias
  lookups    two-level tables: a lane's high byte is the table page, its low byte the offset, so a lookup
             is movrr (page) + ld_ro (18): 28 cycles, no shifting or clamping
  heights    e = LD[x] - K (subm0), then h = HTAB[e]: 4 lookups
  texels     a = LS[x] + la (addm0), then offlo = EXPLO[a] (the low byte of the along offset, all a texel
             needs); al = offlo + p (or + ~p for the other sign: ~(~p + off) = p - off, and the texel
             index ((p - off) & $F8) ^ $F8 = (~p + off) & $F8), guard bytes take the carries; andm $F8,
             orm the band, then type = TMAP[parity][index]: 4 lookups
  runs       per face run (the axis is fixed, so no per-lane select); run starts are cast columns, so only
             a face id per column is filled; a run's sign flip splits it
Output is bit-exact with nspan.spec without flat far walls (every non-grey column textured).
"""
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nspan as S, nwalls as NW, rcast as RCS, zfix as M, ninterp as I

W = S.W
# instruction costs (cycles), from docs/nm320-reference.md
LDM8, OP8, ST4, LDRO, INS = 46, 38, 24, 18, 10
LOOK = INS + LDRO                                   # page (movrr) + ld_ro
LOOP = 2 * INS                                      # count down, jump
H4 = LDM8 + OP8 + 4 * LOOK + ST4 + LOOP             # heights, 4 columns
X4 = LDM8 + OP8 + 4 * LOOK + OP8 + OP8 + LDM8 + OP8 + 4 * LOOK + ST4 + LOOP   # texels, 4 columns
SCAN8 = LDM8 + LDM8 + OP8 + OP8 + INS               # find run ends: FA[x] ^ FA[x+1] for 8, all zero?
C_BOUND = 8 * INS                                   # a block with a boundary: find it in the byte
C_RUN = 12 * INS + 3 * 4 * 2 * INS                  # a run's set-up: face, K / la / p, the 3 broadcasts (8 moves each)
C_STREAM = 4 * 6 * INS                              # point 4 streams (LD, LS, band, out) at the run's first column
C_FILL = 4 * INS                                    # span fill: one face-id byte per column (st_ro with its page)
C_SPLIT = 5 * INS                                   # the sign-flip column check per run


def runs(face, T):
    out = []; x = 0
    while x < W:
        f = face[x]; axis = f[0]
        sg = lambda c: T[c][7] if axis == 0 else T[c][6]
        b = x
        while b + 1 < W and face[b + 1] == f and sg(b + 1) == sg(x): b += 1
        out.append((x, b, f)); x = b + 1
    return out


def frame(px, py, k, ZM):
    T, face = I.faces(px, py, k, ZM)
    rs = runs(face, T)
    want = S.spec(px, py, k, ZM)
    cyc = W * C_FILL + (W + 7) // 8 * SCAN8
    erange, arange = set(), set()
    for a, b, f in rs:
        n = b - a + 1; g = (n + 3) // 4
        cyc += C_RUN + C_STREAM + C_SPLIT + C_BOUND + g * H4
        hs = [want[c][1] for c in range(a, b + 1)]
        if max(hs) >= M.GREY_BELOW: cyc += g * X4          # a run all grey skips its texels
        axis, s, D = f
        la = (NW.lgi(D) + S.BIAS) & 0xFFFF
        for c in range(a, b + 1):
            ldx, ldy, lsx, lsy = T[c][:4]
            L = (la + (ldx if axis == 0 else ldy)) & 0xFFFF
            e = (S.LKH + S.BIAS - L) & 0xFFFF; e -= 0x10000 if e & 0x8000 else 0
            av = (la - S.BIAS + (lsx if axis == 0 else lsy)) & 0xFFFF; av -= 0x10000 if av & 0x8000 else 0
            erange.add(e >> 8); arange.add(av >> 8)
    old = sum(I.OLD["grey" if h < M.GREY_BELOW else "flat" if h < S.HFLAT else "tex"] for _, h in want)
    return cyc, old, len(rs), erange, arange


def compare(n=30, seed=5):
    _, ZM = S.data_blobs(); rnd = random.Random(seed)
    opens = [c for c in range(144) if ZM[c] != 0xFF]
    res = []; er, ar = set(), set()
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            cyc, old, nr, e, a = frame(px, py, k, ZM); res.append((cyc, old, nr, (px, py, k))); er |= e; ar |= a
    f = len(res); news = sorted(res); olds = sorted(r[1] for r in res)
    print(f"per 4 columns: heights {H4}, texels {X4} cycles ({(H4 + X4) / 4:.0f} a textured column)")
    print(f"phase 2: today median {olds[f // 2]}, worst {olds[-1]} -> block passes median {news[f // 2][0]}, "
          f"95% {news[int(f * .95)][0]}, worst {news[-1][0]} ({news[-1][2]} runs at {news[-1][3]})")
    print(f"runs per frame: median {sorted(r[2] for r in res)[f // 2]}, max {max(r[2] for r in res)}")
    print(f"table pages needed: height e int part {min(er)}..{max(er)}, along log int part {min(ar)}..{max(ar)}")


if __name__ == "__main__":
    compare()

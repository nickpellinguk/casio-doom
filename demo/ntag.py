"""The tag scene (the trench-coat writer painting the wild style piece), natively: data and twin.

Layers, as in the model:
  wall + piece   a background buffer in RAM (BG): bricks at the scene's first frame, then each frame's
                 changes (runs of bytes, measured from the model's piece) applied in order.  The sparkles
                 are left out of the changes and drawn as sprites, which saves a quarter of the stream.
  sparkles       5 run-length sprites, each on when (g div 3 + j) mod 3 = 0 once the piece shines
  writer         body (3 kick heights) + arm (8 reach angles x 3 heights), run-length sprites; the arm
                 sprite re-inks the body under its halo, so the pair equals one stamp of the whole figure
  mist           16 points stepped along hand -> nozzle in 8.8 fixed point (step = delta x 16), plus a
                 little noise from 16-entry tables
  1985           4 kick heights once the piece is done
Every frame copies BG to the screen buffer and draws the rest on top.
The spec differs from the model in: whole-pixel positions, 8 arm angles, the mist's points spaced
evenly instead of at random, the writer leaving the screen 1 frame early (column -12),
and the finished piece not bobbing on the kick.
"""
import math
import numpy as np
import euro as E, wildstyle as WS, nbreak as BR

FPB = E.FPB
NFR = 32 * FPB
PX, PY = 24, 6
NARM = 8
BGRAM = 0x4400                                   # the background buffer (1024 bytes)
NX = [0, 1, -1, 0, 1, 0, -1, 1, 0, -1, 0, 1, -1, 0, 1, -1]
NY = [1, -1, 0, 2, -2, 1, 0, -1, 2, 0, -1, 1, -2, 0, 1, -1]
NONE = 255


def body_only(d, x, y):
    S = E.SS
    E.poly(d, E.COAT, x, y)
    d.rectangle([(x - 4) * S, (y + 5) * S, (x + 4) * S, (y + 12) * S], fill=1)
    for h in E.HAT: E.poly(d, h, x, y)
    d.rectangle([(x - 1) * S, (y + 7) * S, (x + 5) * S, (y + 8) * S], fill=0)
    d.line([(x * S, (y + 15) * S), ((x + 2) * S, (y + 30) * S)], fill=0, width=S)
    d.line([((x - 7) * S, (y + 22) * S), ((x + 8) * S, (y + 22) * S)], fill=0, width=S)


def reach_of(q): return -0.7 + 2.1 * q / (NARM - 1)


def writer_sprites():
    bodies, arms = [], []
    for h in range(3):
        im, d = E.canvas(); body_only(d, 48, 24 - h); body = E.down(im).astype(bool)
        bodies.append(BR.rle_planes(*BR.stamped(body.astype(np.uint8), 0, 0), 48))
        for q in range(NARM):
            im, d = E.canvas(); E.tagger(d, 48, 24 - h, 0, reach_of(q)); full = E.down(im).astype(bool)
            arm = full & ~body
            t, _ = BR.stamped(arm.astype(np.uint8), 0, 0)
            fp = np.zeros_like(t); fp[:, 32:32 + E.W] = full
            arms.append(BR.rle_planes(t, fp & t, 48))
    return bodies, arms


def sparkle_sprites():
    rng = np.random.default_rng(7); out = []
    for j in range(5):
        cx, cy = rng.integers(4, WS.PW - 4), rng.integers(2, WS.PH - 6)
        t = np.zeros((E.H, E.W + 64), bool); ink = np.zeros_like(t)
        for k in range(-3, 4):
            for (x, y) in ((cx + k, cy), (cx, cy + k)):
                if 0 <= x < WS.PW and 0 <= y < WS.PH:
                    t[y + PY, x + PX + 32] = True; ink[y + PY, x + PX + 32] = abs(k) < 3
        for (x, y) in ((cx - 1, cy - 1), (cx + 1, cy + 1), (cx - 1, cy + 1), (cx + 1, cy - 1)):
            t[y + PY, x + PX + 32] = True; ink[y + PY, x + PX + 32] = False
        out.append(BR.rle_planes(t, ink, 0))
    return out


def year_sprites():
    bm = E.text("1985", 9)
    return [BR.rle_planes(*BR.stamped(bm, 4, 48 - v, 1), 0) for v in range(4)]


def lcd(px):
    """64 x 96 screen -> 1024-byte buffer (bands of 128, column c at 8 + c)."""
    buf = bytearray(1024)
    for b in range(8): buf[128 * b + 8:128 * b + 104] = bytes(BR.pack_band(px, b))
    return buf


def wall(g):
    px = np.zeros((E.H, E.W), np.uint8); E.bricks(px, 0.0)
    t = g / FPB - 2
    if t > 0:
        ink, paint, tip = WS.piece(t, g, sparkles=False)
        ys, xs = np.nonzero(paint); Y, X = ys + PY, xs + PX
        ok = (Y >= 0) & (Y < E.H) & (X < E.W)
        px[Y[ok], X[ok]] = ink[ys[ok], xs[ok]]
    return px


def bricks_pattern():
    """8 bands x 12 bytes: the wall repeats every 12 columns."""
    px = np.zeros((E.H, E.W), np.uint8); E.bricks(px, 0.0)
    return b"".join(bytes(BR.pack_band(px[:, :12], b)) for b in range(8))


def deltas():
    """Stream: for g = 1 .. NFR-1, [nruns] then runs [offset lo, offset hi, n, bytes]."""
    prev = lcd(wall(0)); out = bytearray()
    for g in range(1, NFR):
        cur = lcd(wall(g))
        d = [i for i in range(1024) if cur[i] != prev[i]]
        runs = []
        for i in d:
            if runs and i - runs[-1][1] <= 4 and i - runs[-1][0] < 250: runs[-1][1] = i
            else: runs.append([i, i])
        assert len(runs) < 256
        out.append(len(runs))
        for s, e in runs: out += bytes([s & 0xFF, s >> 8, e - s + 1]) + cur[s:e + 1]
        prev = cur
    return bytes(out)


def frame_tables():
    """Per g: writer column + 32 (NONE: off screen), arm angle, mist (hand x, y, nozzle x, y; NONE),
    sparkle bits.  Per kick age: writer height, 1985 height."""
    col, aq, spk = bytearray(NFR), bytearray(NFR), bytearray(NFR)
    mist = [bytearray([NONE] * NFR) for _ in range(4)]
    rng = np.random.default_rng(7); sp = [(rng.integers(4, WS.PW - 4), rng.integers(2, WS.PH - 6)) for _ in range(5)]
    for g in range(NFR):
        _, _, kick, _, _ = E.env(g)
        beats = g / FPB; t = beats - 2
        tip = WS.piece(t, g, sparkles=False)[2] if t > 0 else None
        if tip is None or not (0 < t < 20):
            tip = (8 + (g * 7) % 60, 6 + 22 * abs(math.sin(g * 0.3)))
        nx, ny = tip[0] + PX, tip[1] + PY
        gx = min(12, -12 + beats * 12) if t < 21 else 12 - (beats - 23) * 8
        gxi = round(gx)
        reach = max(-0.7, min(1.4, math.atan2(-(ny - 38), max(1, nx - gx - 4)))) if t < 21 else -0.6
        q = max(0, min(NARM - 1, round((reach + 0.7) / 2.1 * (NARM - 1))))
        col[g] = gxi + 32 if gxi >= -12 else NONE
        aq[g] = q
        if 0 < t < 21:
            h = round(2 * kick)
            r = reach_of(q); sh = (gxi + 4, 24 - h + 14)
            hand = (round(sh[0] + 9 * math.cos(r) + 3), round(sh[1] - 9 * math.sin(r) - 3))
            for k, v in enumerate((hand[0], hand[1], round(nx), round(ny))): mist[k][g] = v & 0xFF
        if t >= 20:
            spk[g] = sum(1 << j for j in range(5) if (g // 3 + j) % 3 == 0)
    ages = 17
    bh = bytes(round(2 * (math.exp(-a / 3) if a < 12 else 0)) for a in range(ages))
    yv = bytes(round(3 * (math.exp(-a / 3) if a < 12 else 0)) for a in range(ages))
    return dict(col=col, aq=aq, spk=spk, mhx=mist[0], mhy=mist[1], mnx=mist[2], mny=mist[3], bh=bh, yv=yv)


def row_tables():
    lo = bytes(((y >> 3) & 1) * 128 + 8 for y in range(64))
    hi = bytes(0x40 + (y >> 4) for y in range(64))
    bit = bytes(1 << BR.bit(y & 7) for y in range(64))
    return lo, hi, bit


class Data:
    def __init__(self):
        self.bodies, self.arms = writer_sprites()
        self.sparkles = sparkle_sprites(); self.years = year_sprites()
        self.bricks = bricks_pattern(); self.deltas = deltas(); self.t = frame_tables()
        self.rows = row_tables()


# ------------------------------------------------------------------ twin
class State:
    def __init__(self): self.bg = bytearray(1024); self.p = 0


def twin(buf, D, S, g, kage):
    t = D.t
    if g == 0:
        S.bg = bytearray(1024)
        for b in range(8):
            for r in range(8): S.bg[128 * b + 8 + 12 * r:128 * b + 20 + 12 * r] = D.bricks[12 * b:12 * b + 12]
        S.p = 0
    else:
        s = D.deltas; n = s[S.p]; S.p += 1
        for _ in range(n):
            off = s[S.p] | s[S.p + 1] << 8; ln = s[S.p + 2]; S.p += 3
            S.bg[off:off + ln] = s[S.p:S.p + ln]; S.p += ln
    buf[:] = S.bg
    for j in range(5):
        if t["spk"][g] >> j & 1: BR.rblit(buf, D.sparkles[j], 0)
    if t["col"][g] != NONE:
        h = t["bh"][kage]; a = t["col"][g] - 32
        BR.rblit(buf, D.bodies[h], a); BR.rblit(buf, D.arms[h * NARM + t["aq"][g]], a)
    if t["mhx"][g] != NONE:
        hx, hy, nx, ny = (t[k][g] for k in ("mhx", "mhy", "mnx", "mny"))
        X, Y = hx * 256 + 128, hy * 256 + 128
        sx, sy = (((nx - hx + 128) & 255) - 128) * 16 & 0xFFFF, (((ny - hy + 128) & 255) - 128) * 16 & 0xFFFF
        lo, hi, bit = D.rows
        for i in range(16):
            X = (X + sx) & 0xFFFF; Y = (Y + sy) & 0xFFFF
            x = ((X >> 8) + NX[(g + i) & 15]) & 255; y = ((Y >> 8) + NY[(g + i) & 15]) & 255
            if x < 96 and y < 64:
                buf[((hi[y] << 8 | lo[y]) + x) - 0x4000] |= bit[y]
    if g >= 162:
        BR.rblit(buf, D.years[t["yv"][kage]], 0)

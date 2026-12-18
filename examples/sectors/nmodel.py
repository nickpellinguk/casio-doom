"""The integer model of the native sectors renderer and game: exactly what the NM-320 code computes.

Simplifications against model.py, for speed: the view always faces along a grid axis (turns snap 90
degrees) and the player stays centred across their lane, moving only forward and back in 1/16 cell
steps. Heights, depths and positions are in 1/16 cell.

Per column (x = 95 down to 0) a ray steps through the map, each step taking the nearer of
  - the next forward boundary, DK[k] = 16 (k + 1) - ff, the same for every column, and
  - the next side boundary, CJ[i][j] (a ROM table: i = |column - 47.5| - 0.5, j = boundaries out),
moving to the next cell by adding stepF or stepL to its index (y * 16 + x). A height h at depth t
projects to row 32 -/+ EXP[L(|h - eye|) + LT[t]] (log domain: one add, two lookups; L of each
sector's heights is found once per frame).

The column is a 64-bit mask (bit r = row r white) built by XORing GE[y] (rows y..63 set):
  - a span starting at row 0 that is white: GE[0];
  - at each boundary row r between two spans: GE[r - 1] (a one-pixel line at the bottom of the upper
    span, and the colour change), plus GE[r] when both spans have the same colour;
  - block courses and door slats: GE[r - 1] ^ GE[r] at their rows;
  - when the column's back wall is a different face from the next column's: GE[a] ^ GE[b] over it.
"""
import math, os
import numpy as np

W, H = 96, 64
HOR = 32
F = (W / 2) / math.tan(math.radians(36))
K, OFF = 40, 55
NJ = 8                                     # side boundaries in the CJ table
MAXT = 255

L = [0] + [round(K * math.log(a)) for a in range(1, 256)]
LT = [255] + [max(0, min(255, round(K * math.log(F / t)) + OFF)) for t in range(1, 256)]
EXP = [round(math.exp((s - OFF) / K)) for s in range(256)]
EXP = [min(v, 255) for v in EXP]
CJ = [[min(MAXT, round(16 * (j + 0.5) * F / (i + 0.5))) for j in range(NJ)] for i in range(48)]
GE = [sum(1 << r for r in range(y, 64)) for y in range(65)]
ALL = (1 << 64) - 1

# ---------------------------------------------------------------- the level (16 x 16)
# sector types: floor, ceiling, dark, door (heights in 1/16 cell)
SECT = {
    "a": (0, 21, 0, 0), "1": (2, 23, 0, 0), "2": (4, 26, 0, 0), "3": (6, 28, 0, 0), "4": (8, 30, 0, 0),
    "t": (8, 22, 1, 0), "u": (4, 18, 1, 0), "D": (4, 4, 0, 1), "c": (4, 22, 0, 0), "p": (-4 + 0, 22, 0, 0),
}
DOOR_TOP = 18
COURSES = list(range(-16, 49, 8))          # block seams every half cell
SLAT = 3                                   # door slats every 3/16 above its bottom edge
MAP = [
    "################",
    "################",
    "##########ccc###",
    "#4tttuuuuDcpc###",
    "#3########ccc###",
    "#2##############",
    "#1##############",
    "#a##############",
    "#a##############",
    "#a##############",
] + ["################"] * 6
TYPES = sorted(SECT)
CELL = bytes((TYPES.index(c) + 1) if c in SECT else 0 for row in MAP for c in row)
STEP_F = [1, 16, -1, -16]                  # facing east, south, west, north
STEP_R = [16, -1, -16, 1]                  # the cell to the right of the facing
EYE = 9


class Game:
    def __init__(self):
        self.idx = 9 * 16 + 1                # the start cell
        self.face = 3                        # north
        self.ff = 8                          # forward offset in the cell, 0..15
        self.door = 0                        # door rise, 0..DOOR_TOP - floor
        self.eye = self.floor(self.idx) + EYE

    def sect(self, idx):
        c = CELL[idx & 0xFF]
        if not c: return None
        f, ce, dark, door = SECT[TYPES[c - 1]]
        if door: ce = f + self.door
        return f, ce, dark, door

    def floor(self, idx): return self.sect(idx)[0]

    def passable(self, idx):
        s = self.sect(idx)
        return s is not None and s[1] - s[0] >= 12

    def step(self, keys):
        """keys: set of 'up', 'down', 'left', 'right' (turns are taps)."""
        if "left" in keys: self.face = (self.face - 1) % 4; self.ff = 8
        if "right" in keys: self.face = (self.face + 1) % 4; self.ff = 8
        sf = STEP_F[self.face]
        if "up" in keys:
            self.ff += 2
            if self.ff >= 16:
                if self.passable(self.idx + sf): self.idx = (self.idx + sf) & 0xFF; self.ff -= 16
                else: self.ff = 11
            elif self.ff > 11 and not self.passable(self.idx + sf): self.ff = 11
        if "down" in keys:
            self.ff -= 2
            if self.ff < 0:
                if self.passable(self.idx - sf): self.idx = (self.idx - sf) & 0xFF; self.ff += 16
                else: self.ff = 5
            elif self.ff < 5 and not self.passable(self.idx - sf): self.ff = 5
        # doors: open (and stay open) once the player is next to one
        for d in (1, -1, 16, -16):
            s = self.sect(self.idx + d)
            if s and s[3] and self.door < DOOR_TOP - s[0]: self.door += 1
        tgt = self.floor(self.idx) + EYE
        if self.eye != tgt: self.eye += (tgt - self.eye + (1 if tgt > self.eye else 0)) // 2

    def render(self):
        """64 x 96 array, 1 = white."""
        eye = self.eye
        def lh(h):                                       # (log, sign): sign 1 = below the eye (rows below horizon)
            a = h - eye
            return (L[min(abs(a), 255)], 0 if a > 0 else (1 if a < 0 else 2))
        def row(lsg, t):
            lg, sg = lsg
            if sg == 2: return HOR
            s = lg + LT[t]
            off = 255 if s > 255 else EXP[s]
            return min(64, HOR + off) if sg else max(0, HOR - off)
        dk = [16 * (k + 1) - self.ff for k in range(16)]
        sf, sr = STEP_F[self.face], STEP_R[self.face]
        courses = [lh(h) for h in COURSES]
        cols = []
        prev_face = None
        for x in range(W - 1, -1, -1):
            i = x - 48 if x >= 48 else 47 - x
            sl = sr if x >= 48 else -sr
            bits = 0
            yt, yb = 0, 64
            top = None; bot = None                       # (colour, id) of the last top span, the last bottom span
            def boundary(r, up, lo):
                nonlocal bits
                if r <= 0 or r >= 64: return
                bits ^= GE[r - 1]
                if up[0] == lo[0]: bits ^= GE[r]
            def span_top(a, b, col, sid):
                nonlocal bits, top, yt
                if b <= a: return
                if top is None:
                    if col: bits ^= GE[0]
                else: boundary(a, top, (col, sid))
                top = (col, sid); yt = b
            def span_bot(a, b, col, sid):
                nonlocal bits, bot, yb
                if b <= a: return
                if bot is not None: boundary(b, (col, sid), bot)
                if a == 0 and col: bits ^= GE[0]
                bot = (col, sid); yb = a
            cur_idx = self.idx; cur = self.sect(cur_idx)
            kf, j = 0, 0
            face = (0,); wall = None
            for _ in range(40):
                df = dk[kf] if kf < 16 else MAXT
                dl = CJ[i][j] if j < NJ else MAXT
                if dl < df: t = dl; nidx = (cur_idx + sl) & 0xFF; j += 1; side = 1
                else: t = df; nidx = (cur_idx + sf) & 0xFF; kf += 1; side = 0
                if t >= MAXT: break
                t = max(t, 1)
                a = max(row(lh(cur[0]), t), yt)
                span_bot(a, yb, 0, ("F", cur_idx))
                b = min(row(lh(cur[1]), t), yb)
                span_top(yt, b, 0, ("C", cur_idx))
                if yt >= yb: break
                nxt = self.sect(nidx)
                fid = (nidx, side)
                wcol = 0 if cur[2] else 1
                if nxt is None:
                    a0, b0 = yt, yb
                    span_top(yt, yb, wcol, ("W", nidx, side))
                    wall = (a0, b0, fid, t, wcol, 1)
                    break
                if nxt[0] > cur[0]:
                    a = max(row(lh(nxt[0]), t), yt)
                    span_bot(a, yb, wcol, ("R", nidx, side))
                if nxt[1] < cur[1]:
                    b = min(row(lh(nxt[1]), t), yb)
                    if nxt[3]:
                        a0 = yt; span_top(yt, b, 1, ("D", nidx, side)); bits = slats(bits, a0, b, nxt[0] + self.door, lh, row, t)
                    else:
                        a0 = yt; span_top(yt, b, wcol, ("L", nidx, side)); bits = course_lines(bits, a0, b, courses, row, t)
                if yt >= yb: break
                cur_idx, cur = nidx, nxt
            if yt < yb:                                   # nothing more in reach: black
                span_top(yt, yb, 0, ("X",))
            if top is not None and bot is not None:
                boundary(yt, top, bot)
            if wall is not None:
                a0, b0, fid, t, wcol, _ = wall
                bits = course_lines(bits, a0, b0, courses, row, t)
                if prev_face is not None and prev_face != fid:
                    bits ^= GE[a0] ^ GE[b0]
                prev_face = fid
            else:
                prev_face = None
            cols.append(bits & ALL)
        cols.reverse()
        img = np.array([[(c >> r) & 1 for c in cols] for r in range(64)], np.uint8)
        return img


def course_lines(bits, a, b, courses, row, t):
    for lc in courses:
        r = row(lc, t)
        if a < r < b: bits ^= GE[r - 1] ^ GE[r]
    return bits


def slats(bits, a, b, base, lh, row, t):
    h = base + SLAT
    for _ in range(8):
        r = row(lh(h), t)
        if a <= r < b: bits ^= GE[r] ^ GE[r + 1] if r < 63 else GE[r]
        h += SLAT
    return bits


def tour_keys():
    """The scripted walk as key sets per frame."""
    k = [set()] * 3
    k += [{"up"}] * 44                     # up the corridor and the stairs to the landing
    k += [{"right"}] + [set()] * 3         # face east
    k += [{"up"}] * 52                     # along the dark crawl to the door (it starts to rise)
    k += [set()] * 12                      # the door finishes rising
    k += [{"up"}] * 18                     # into the chamber
    k += [set()] * 4 + [{"left"}] + [set()] * 4 + [{"right"}] + [set()] * 3 + [{"right"}] + [set()] * 4 + [{"left"}] + [set()] * 3
    return k


def frames():
    g = Game()
    for keys in tour_keys():
        g.step(keys)
        yield g.render()


if __name__ == "__main__":
    from PIL import Image
    here = os.path.dirname(os.path.abspath(__file__))
    fs = list(frames())
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(here, "nwalk.gif"), save_all=True, append_images=big[1:], duration=125, loop=0)
    pick = np.linspace(0, len(fs) - 1, 12).astype(int)
    sh = np.ones((3 * (H + 2), 4 * (W + 2)), np.uint8)
    for k, i in enumerate(pick):
        r, c = divmod(k, 4); sh[r * (H + 2):r * (H + 2) + H, c * (W + 2):c * (W + 2) + W] = fs[i]
    Image.fromarray(np.where(sh, 215, 35).astype(np.uint8)).resize((sh.shape[1] * 2, sh.shape[0] * 2), Image.NEAREST).save(
        os.path.join(here, "nsheet.png"))
    print(len(fs), "frames")

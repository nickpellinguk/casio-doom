"""The 'full fat' C64 Rick (c128layers.py / c128mcb.py screens) as hardware data for a C64 with a 1 MB REU.

Stage 1, this file: each frame's planner output (out/c128/L/hw{shot}.pkl) -> the bytes the VIC-II reads:
    bitmap (8000), screen RAM (1000: hires ink/paper, or multicolour 01/10), colour RAM (multicolour 11),
    sprites: 63-byte shapes with x, y, size, colour(s), multicolour/expand/priority, and a hardware slot (0-7)
    each, so that no slot is wanted by two sprites at once (a re-used slot keeps SLACK lines clear, or carries
    straight on below itself: the same x and size, the planner's 'continued' band sprites).
    Hires (black, in front) sprites take the lowest slots: where two sprites overlap the lower number wins.
render() draws those bytes back as an ideal VIC-II would (no timing): it must give the planner's picture.

    python3 c64pack.py [shot ...]      -> out/c64/hw{shot}.pkl, and the check against out/c128/L/frames{shot}.npy
"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P

LDIR = os.path.join(M.OUT, "L")
OUT = os.path.join(M.ROOT, "out", "c64")
SLACK = P.SLACK
SHOTS = list(range(1, 12))
MULTI = {8, 9, 10}


class Sprite:
    def __init__(self, x, y, w, h, xexp, yexp, mc, colour, data, behind, cont=False):
        self.x, self.y, self.xexp, self.yexp, self.mc = x, y, xexp, yexp, mc
        self.h = h                                                  # lines it covers on screen (42 if Y-expanded)
        self.colour, self.data, self.behind, self.cont = colour, data, behind, cont
        self.slot = None

    @property
    def end(self):                                                  # first line after it
        return self.y + self.h


def mc_sprite(p, own, s2, mc):
    """A colour (multicolour) pick -> Sprite: fat-pixel codes from the planner's colour layer."""
    x, y, k = p[:3]; w, h, pw, ph = P.SIZES[k]
    rows = h // ph; data = bytearray(63)
    vis = P.segs(p)[0][1] - y                                       # lines shown (a re-used slot's last are blank)
    for r in range(21):
        for j in range(12):
            yy, xx = y + r * ph, x + j * pw
            if r >= rows or r * ph >= vis or yy >= 200 or xx >= 320: continue
            c = mc[yy, xx]
            code = 0 if c < 0 else 1 if c == M.LRED else 3 if c == s2 else 2
            if c >= 0 and code == 2 and c != own: raise ValueError(f"colour {c} not in sprite ({own}, {s2})")
            data[r * 3 + j // 4] |= code << (6 - 2 * (j % 4))
    return Sprite(x, y, w, vis, k in (1, 3), k in (2, 3), True, own, bytes(data), True, cont=bool(p[3]))


def hires_sprite(x, y, hs):
    data = bytearray(63)
    for r in range(21):
        for j in range(24):
            if y + r < 200 and x + j < 320 and hs[y + r, x + j]: data[r * 3 + j // 8] |= 0x80 >> (j % 8)
    return Sprite(x, y, 24, 21, False, False, False, M.BLACK, bytes(data), False)


def slots(spr):
    """Hardware slots: hires first into the lowest free, then colour sprites; a continued band sprite takes the
    slot of the one above it. -> number of sprites that found no slot (should be 0)."""
    free_at = [-99] * 8; last = [None] * 8; lost = 0
    order = sorted(spr, key=lambda s: (s.y, s.mc, s.x))
    for s in order:
        cands = []
        for k in range(8):
            prev = last[k]
            if prev is not None and s.mc and prev.mc and prev.x == s.x and prev.xexp == s.xexp and prev.end == s.y:
                cands = [k]; break                                   # straight on below one at the same x
            if free_at[k] + SLACK <= s.y: cands.append(k)
        if not cands: lost += 1; continue
        k = cands[0] if not s.mc else cands[-1] if not s.cont else cands[0]
        s.slot = k; free_at[k] = s.end; last[k] = s
    return lost


def same_colour_below(spr, mc1, mc2):
    """A colour sprite straight on below another in its slot keeps that one's own colour (there is no time to change
    the colour register between them): its own-colour pixels take the nearest of the three it then has."""
    L = P.LAB; n = 0
    by = {}
    for s in sorted(spr, key=lambda s: s.y): by.setdefault(s.slot, []).append(s)
    for ss in by.values():
        for p, s in zip(ss, ss[1:]):
            if not (s.mc and p.mc and p.end == s.y and s.colour != p.colour): continue
            old, s.colour = s.colour, p.colour; n += 1
            best = min((1, 2, 3), key=lambda c: np.linalg.norm(L[(mc1, s.colour, mc2)[c - 1]] - L[old]))
            d = bytearray(s.data)
            for i, b in enumerate(d):
                v = 0
                for j in range(4):
                    c = (b >> (6 - 2 * j)) & 3
                    v |= (best if c == 2 else c) << (6 - 2 * j)
                d[i] = v
            s.data = bytes(d)
    return n


def pack(n):
    hw = pickle.load(open(os.path.join(LDIR, f"hw{n}.pkl"), "rb"))
    out = []
    for raw in hw["raw"]:
        f = {}
        if hw["kind"] == "hires":
            bits, ink, paper = raw["bits"], raw["ink"], raw["paper"]
            bm = np.packbits(bits.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3), axis=-1)[..., 0]   # 25x40x8
            f["bitmap"] = bm.astype(np.uint8)
            f["screen"] = (ink[::8, ::8] << 4 | paper[::8, ::8]).astype(np.uint8)
            f["colram"] = None; f["mode"] = "hires"; f["bg"] = M.BLACK
            spr = [hires_sprite(x, y, raw["hs"]) for x, y in raw["hpicks"]]
            spr += [mc_sprite(p, o, raw["s2"], raw["mc"]) for p, o in zip(raw["picks"], raw["owns"])]
            f["mc1"], f["mc2"] = M.LRED, raw["s2"]
        else:
            fat = raw["fat"]; bm = np.zeros((25, 40, 8), np.uint8)
            sc = np.zeros((25, 40), np.uint8); cr = np.zeros((25, 40), np.uint8)
            for cy in range(25):
                for cx in range(40):
                    c = fat[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4]
                    have = [int(v) for v in np.unique(c) if v != M.BLACK]
                    assert len(have) <= 3, (cy, cx, have)
                    have += [M.BLACK] * (3 - len(have))
                    lut = {M.BLACK: 0, have[0]: 1, have[1]: 2, have[2]: 3}
                    code = np.vectorize(lambda v: lut[int(v)])(c)
                    bm[cy, cx] = code[:, 0] << 6 | code[:, 1] << 4 | code[:, 2] << 2 | code[:, 3]
                    sc[cy, cx] = have[0] << 4 | have[1]; cr[cy, cx] = have[2]
            f["bitmap"], f["screen"], f["colram"], f["mode"], f["bg"] = bm, sc, cr, "multi", M.BLACK
            spr = [hires_sprite(x, y, raw["hs"]) for x, y in raw["hpicks"]]
            f["mc1"], f["mc2"] = M.LRED, M.GREY
        f["lost"] = slots(spr); f["sprites"] = [s for s in spr if s.slot is not None]
        f["recoloured"] = same_colour_below(f["sprites"], f["mc1"], f["mc2"])
        f["want"] = raw["img"]
        out.append(f)
    return out


def render(f):
    """The frame as an ideal VIC-II draws it from the packed bytes."""
    bm, sc = f["bitmap"], f["screen"]
    img = np.zeros((200, 320), int); fg = np.zeros((200, 320), bool)
    bits = np.unpackbits(bm, axis=-1)                               # 25x40x64 -> rows of 8 bits
    for cy in range(25):
        for cx in range(40):
            b = bits[cy, cx].reshape(8, 8)
            if f["mode"] == "hires":
                v = np.where(b, sc[cy, cx] >> 4, sc[cy, cx] & 15); g = b.astype(bool)
            else:
                code = b[:, 0::2] * 2 + b[:, 1::2]
                pal = np.array([f["bg"], sc[cy, cx] >> 4, sc[cy, cx] & 15, f["colram"][cy, cx]])
                v = np.repeat(pal[code], 2, 1); g = np.repeat(code >= 2, 2, 1)
            img[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = v; fg[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = g
    top = np.full((200, 320), 99)                                   # winning slot per pixel
    col = np.full((200, 320), -1); beh = np.zeros((200, 320), bool)
    for s in sorted(f["sprites"], key=lambda s: -s.slot):          # lower slot drawn last: it wins
        ph = 2 if s.yexp else 1; pw = (2 if s.xexp else 1) * (2 if s.mc else 1)
        for r in range(21):
            row = int.from_bytes(s.data[r * 3:r * 3 + 3], "big")
            for j in range(12 if s.mc else 24):
                code = (row >> (22 - 2 * j)) & 3 if s.mc else (row >> (23 - j)) & 1
                if not code: continue
                c = s.colour if not s.mc else (f["mc1"], s.colour, f["mc2"])[code - 1]
                y0, x0 = s.y + r * ph, s.x + j * pw
                ys, xs = slice(y0, min(200, y0 + ph)), slice(x0, min(320, x0 + pw))
                col[ys, xs] = c; beh[ys, xs] = s.behind; top[ys, xs] = s.slot
    show = (col >= 0) & ~(beh & fg)
    return np.where(show, col, img)


def main():
    os.makedirs(OUT, exist_ok=True)
    for n in [int(a) for a in sys.argv[1:]] or SHOTS:
        fr = pack(n); errs = []
        for f in fr:
            errs.append(float((render(f) != f["want"]).mean()))
        print(f"shot {n:2d}: {len(fr)} frames, sprites per frame {min(len(f['sprites']) for f in fr)}-"
              f"{max(len(f['sprites']) for f in fr)}, no slot {sum(f['lost'] for f in fr)}, "
              f"pixels off vs the planner {100 * max(errs):.2f}% worst", flush=True)
        pickle.dump(fr, open(os.path.join(OUT, f"hw{n}.pkl"), "wb"))


if __name__ == "__main__":
    main()

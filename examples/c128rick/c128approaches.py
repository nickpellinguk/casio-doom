"""Five ways of putting one shot on the C128, from bitmap-heavy to sprite-heavy, each measured for size (whole
frames, and deltas from frame to frame) and accuracy (mean Lab difference from the target picture: his colours
over the shot's backdrop).  Usage: python3 c128approaches.py 7

  bitmap    hires bitmap only: two colours a cell, no sprites
  mcbitmap  multicolour bitmap (black + three a cell, wide pixels) with black hires sprites in front
  bm+mc     hires bitmap with multicolour sprites behind it (no hires sprites)
  layered   the current method: hires bitmap, hires sprites in front, multicolour behind (Y-doubled)
  sprites   the backdrop's bitmap never changes; he is all sprites, in front (hires black over multicolour)

Writes out/c128/approaches{n}.png (two frames, each approach) and prints a table."""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly
from c128delta import runs_cost, sprite_bytes

HDR = 4


def lab(img):
    return cv2.GaussianBlur(cv2.cvtColor(M.PAL[img].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.0)


def hires_bytes(bits, ink, paper):
    b = bits.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3)
    bm = (b * (1 << np.arange(7, -1, -1))).sum(-1).astype(np.uint8).ravel()
    return dict(bitmap=bm, screen=((ink[::8, ::8] << 4) | paper[::8, ::8]).astype(np.uint8).ravel())


def nearest_of(v, have):
    return min(have, key=lambda h: np.linalg.norm(P.LAB[h] - P.LAB[v]))


def a_bitmap(ref, want, bg):
    """Each cell's best two colours (of its four commonest, black always a candidate) for the whole picture."""
    cl = ref.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3).reshape(25, 40, 64)
    out = np.zeros_like(cl); ink = np.zeros((25, 40), int); pap = np.zeros((25, 40), int)
    for cy in range(25):
        for cx in range(40):
            c = cl[cy, cx]; cnt = np.bincount(c, minlength=16)
            cand = list(dict.fromkeys([int(k) for k in np.argsort(-cnt)[:4] if cnt[k]] + [M.BLACK]))
            best = None
            for i, a in enumerate(cand):
                for b in cand[i:]:
                    m = [nearest_of(int(v), (a, b)) for v in range(16)]
                    e = sum(cnt[v] * np.linalg.norm(P.LAB[m[v]] - P.LAB[v]) for v in range(16) if cnt[v])
                    if best is None or e < best[0]: best = (e, a, b, m)
            _, a, b, m = best; out[cy, cx] = np.array(m)[c]; ink[cy, cx] = a; pap[cy, cx] = b
    img = out.reshape(25, 40, 8, 8).transpose(0, 2, 1, 3).reshape(200, 320)
    bits = img == np.repeat(np.repeat(ink, 8, 0), 8, 1)
    return img, dict(**hires_bytes(bits, np.repeat(np.repeat(ink, 8, 0), 8, 1), np.repeat(np.repeat(pap, 8, 0), 8, 1)),
                     sprites=[])


def a_bm_hires(ref, want, bg):
    """Hires bitmap for the colour, black hires sprites for his outline and lines: the cells' two colours go to
    real colours wherever the sprites can give the black."""
    hneed0 = want == M.BLACK
    hs, hp, _ = Ly.hires_layer(hneed0, np.zeros(264, int))
    fill = ref.copy()                                                  # where a sprite gives the black, the cell
    blk = hs & hneed0                                                  # sees the colour round it instead
    if blk.any():
        near = cv2.dilate(np.where(blk, 0, fill + 1).astype(np.uint8), np.ones((3, 3), np.uint8)) - 1
        for _ in range(4):
            fill = np.where(blk & (fill == M.BLACK), near, fill).clip(0, 15)
            near = cv2.dilate(fill.astype(np.uint8) + 1, np.ones((3, 3), np.uint8)) - 1
    img, by = a_bitmap(fill, want, bg)
    img = np.where(hs, M.BLACK, img)
    by["sprites"] = sprite_bytes(dict(hpicks=hp, hs=hs, picks=[], mc=np.full((200, 320), -1), s2=0))
    return img, by


def a_overlay(ref, want, bg):
    """Stored: a colour-only hires bitmap (his black taken out), a 1-bit black overlay for the whole screen and
    the sprites' positions. The player merges: a cell left with one colour takes black as its other colour (in
    the bitmap); black over a two-colour cell is an overlap, turned into hires sprites at run time."""
    blk = want == M.BLACK
    fill = ref.copy(); near = fill
    for _ in range(6):                                                 # black filled from the colours round it
        nb = cv2.dilate(np.where(blk & (fill == M.BLACK), 0, fill + 1).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(int) - 1
        fill = np.where(blk & (fill == M.BLACK) & (nb >= 0), nb, fill).astype(int)
    col, by = a_bitmap(fill, want, bg)
    cc = col.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3).reshape(25, 40, 64)
    one = np.array([[len(np.unique(cc[y, x])) == 1 for x in range(40)] for y in range(25)])
    onep = np.repeat(np.repeat(one, 8, 0), 8, 1)
    shown = np.where(blk & onep, M.BLACK, col)                         # black taken into one-colour cells
    hneed = blk & ~onep
    hs, hp, _ = Ly.hires_layer(hneed, np.zeros(264, int))
    img = np.where(hs, M.BLACK, shown)
    ov = np.packbits(blk, axis=1).ravel()                              # 8000 bytes, 1 bit a pixel
    pos = np.array([v for x, y in hp for v in (x & 255, (x >> 8) | (y << 1) & 255)], np.uint8)
    return img, dict(bitmap=by["bitmap"], screen=by["screen"], overlay=ov, positions=pos, sprites=[])


def bg4(bg):
    """The hires backdrop in wide pixels: both ink blue, both paper white, mixed (the checker) light blue."""
    a, b = bg[:, 0::2], bg[:, 1::2]
    w = np.where(a & b, M.BG_INK, np.where(~a & ~b, M.BG_PAPER, 14))
    return np.repeat(w, 2, 1)


def colour_detail(shown, want, count, most=40, gain_min=40):
    """Hires sprites of any one colour in the slots left: each greedily where it puts back the most colour
    difference (Lab distance between what shows and what he should be, over pixels of its colour)."""
    Ls, Lw = lab(shown), lab(np.where(want >= 0, want, shown))
    err = np.where(want >= 0, np.linalg.norm(Ls - Lw, axis=-1), 0)
    img = shown.copy(); out = []; count = count.copy()
    for _ in range(most):
        best = None
        full = np.array([(count[max(0, y - Ly.SLACK):y + 21 + Ly.SLACK] >= 8).any() for y in range(180)])
        for c in np.unique(want[(want >= 0) & (err > 0)]):
            g0 = np.where((want == c) & (img != c), err, 0)
            I = np.pad(g0, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            g = I[21:, 24:] - I[:-21, 24:] - I[21:, :-24] + I[:-21, :-24]; g[full] = 0
            y, x = np.unravel_index(g.argmax(), g.shape)
            if best is None or g[y, x] > best[0]: best = (g[y, x], int(x), int(y), int(c))
        if best is None or best[0] < gain_min: break
        _, x, y, c = best
        m = (want[y:y + 21, x:x + 24] == c) & (img[y:y + 21, x:x + 24] != c)
        img[y:y + 21, x:x + 24][m] = c; err[y:y + 21, x:x + 24][m] = 0
        count[max(0, y - Ly.SLACK):y + 21 + Ly.SLACK] += 1
        mm = np.zeros((21, 24), bool); mm[:m.shape[0], :m.shape[1]] = m
        out.append((("c", x, y, 0, c), np.packbits(mm, axis=1).ravel()))
    return img, out


def a_mc4hires(ref, want, bg, static={}):
    """Backdrop in four-colour mode (static), his colour in the same bitmap, detail by hires sprites: black outline
    first, then sprites of other single colours wherever slots are left."""
    if "b" not in static: static["b"] = bg4(bg)
    return a_mcbitmap(np.where(want >= 0, want, static["b"]), want, bg, detail=True)


HEAD = [None]                                                          # this frame's head (hair + face), dilated


def a_mchead(ref, want, bg, static={}):
    """Plain four-colour Rick on the four-colour backdrop; hires sprites (black, then single colours) only on
    his head and face."""
    if "b" not in static: static["b"] = bg4(bg)
    return a_mcbitmap(np.where(want >= 0, want, static["b"]), want, bg, detail=True, only=HEAD[0])


def a_mcbitmap(ref, want, bg, detail=False, only=None):
    a, b = ref[:, 0::2], ref[:, 1::2]
    w = np.where(a == b, a, np.where(a == M.BLACK, b, np.where(b == M.BLACK, a, a)))
    out = w.copy(); cols = np.zeros((25, 40, 3), int)
    for cy in range(25):
        for cx in range(40):
            c = w[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4]
            cnt = np.bincount(c.ravel(), minlength=16); cnt[M.BLACK] = 0
            have = [M.BLACK] + [int(k) for k in np.argsort(-cnt)[:3] if cnt[k]]
            lut = np.array([nearest_of(v, have) for v in range(16)])
            out[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4] = lut[c]; cols[cy, cx, :len(have) - 1] = have[1:]
    shown = np.repeat(out, 2, 1)
    hneed = (want == M.BLACK) & (shown != M.BLACK)
    if only is not None: hneed &= only
    hs, hp, cnt = Ly.hires_layer(hneed, np.zeros(264, int))
    img = np.where(hs, M.BLACK, shown); extra = []
    if detail: img, extra = colour_detail(img, want if only is None else np.where(only, want, -1), cnt)
    code = np.zeros((200, 160), np.uint8)                              # 2 bits a wide pixel: which of the four
    for cy in range(25):
        for cx in range(40):
            hv = [M.BLACK] + list(cols[cy, cx])
            blk = out[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4]
            code[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4] = np.array([[hv.index(v) if v in hv else 0 for v in r] for r in blk])
    cb = code.reshape(25, 8, 40, 4).transpose(0, 2, 1, 3)
    bm = ((cb[..., 0] << 6) | (cb[..., 1] << 4) | (cb[..., 2] << 2) | cb[..., 3]).astype(np.uint8).ravel()
    sc = ((cols[..., 0] << 4) | cols[..., 1]).astype(np.uint8).ravel(); cr = cols[..., 2].astype(np.uint8).ravel()
    sp = sprite_bytes(dict(hpicks=hp, hs=hs, picks=[], mc=np.full((200, 320), -1), s2=0)) + extra
    return img, dict(bitmap=bm, screen=sc, colour=cr, sprites=sp)


def a_layered(ref, want, bg, ydouble=2.0, hires=True):
    Ly.YDOUBLE_DE = ydouble
    keep = Ly.hires_layer
    if not hires: Ly.hires_layer = lambda need, count, gain_min=6, most=40: (np.zeros((200, 320), bool), [], count)
    try:
        img, *_ = Ly.frame(bg, want)
    finally:
        Ly.hires_layer = keep
    r = Ly.frame.raw
    return img, dict(**hires_bytes(r["bits"], r["ink"], r["paper"]), sprites=sprite_bytes(r))


def a_sprites(ref, want, bg, static={}):
    """Backdrop bitmap fixed for the shot; he is drawn by sprites in front of it."""
    if "b" not in static:
        static["b"] = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    bits, ink, paper = static["b"]
    under = np.where(bits, ink, paper)
    fig = want >= 0; hneed = want == M.BLACK
    hs1, hp1, taken = Ly.hires_layer(hneed, np.zeros(264, int), most=24)
    resid = fig & ~hs1; rw = np.where(resid, want, -1)
    o2 = (rw >= 0) & (rw != M.LRED); s2 = int(np.bincount(rw[o2], minlength=16).argmax()) if o2.any() else M.GREY
    picks, mct = Ly.mc_plan(rw, resid, hneed, taken)
    hs2, hp2, _ = Ly.hires_layer(hneed & ~hs1, mct + taken)
    hs = hs1 | hs2; hp = hp1 + hp2
    mc = Ly.mc_layer(want, resid, picks, s2)
    img = np.where(mc >= 0, mc, under); img = np.where(hs, M.BLACK, img)
    return img, dict(**hires_bytes(bits, ink, paper),
                     sprites=sprite_bytes(dict(hpicks=hp, hs=hs, picks=picks, mc=mc, s2=s2)))


APPROACHES = [("bitmap", a_bitmap), ("bm+hires", a_bm_hires), ("overlay", a_overlay), ("mcbitmap", a_mcbitmap), ("mc4+hires", a_mc4hires), ("mc4+head", a_mchead), ("bm+mc", lambda r, w, b: a_layered(r, w, b, 0, False)),
              ("layered", a_layered), ("sprites", a_sprites)]


def main():
    n = int(sys.argv[1])
    global APPROACHES
    if len(sys.argv) > 2: APPROACHES = [a for a in APPROACHES if a[0] in sys.argv[2].split(",")]
    frames, cls, bg, hb = P.prepare(n)
    under = np.where(bg, M.BG_INK, M.BG_PAPER)
    res = {k: dict(whole=0, delta=0, parts={}, de=[], defig=[], spr=0) for k, _ in APPROACHES}
    prev = {}; shots = {}
    for fi, (i, c) in enumerate(zip(frames, cls)):
        HEAD[0] = cv2.dilate(np.isin(c, (1, 3)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        want = P.target(i, c, hb); ref = np.where(want >= 0, want, under); L0 = lab(ref); fig = want >= 0
        for name, fn in APPROACHES:
            img, by = fn(ref, want, bg)
            d = np.linalg.norm(lab(img) - L0, axis=-1)
            R = res[name]; R["de"].append(d.mean()); R["defig"].append(d[fig].mean()); R["spr"] += len(by["sprites"])
            whole = sum(len(v) for k, v in by.items() if k != "sprites") + len(by["sprites"]) * (63 + HDR)
            R["whole"] += whole
            p = prev.get(name)
            for k, v in by.items():
                if k == "sprites":
                    if p is None: cost = len(v) * (63 + HDR)
                    else:
                        cost = 0
                        for key, b in v:
                            kind = [pb for pk, pb in p["sprites"] if pk[0] == key[0]]
                            cost += min([runs_cost(pb, b) for pb in kind] + [63]) + HDR
                elif p is None or len(p[k]) != len(v): cost = len(v)
                else: cost = runs_cost(p[k], v)
                R["parts"][k] = R["parts"].get(k, 0) + cost; R["delta"] += cost
            prev[name] = by
            if fi in (4, 20): shots.setdefault(name, []).append(img)
        print(f"frame {i} done", flush=True)
    print(f"\nshot {n}, {len(frames)} frames")
    print(f"{'approach':10} {'whole KB':>9} {'delta KB':>9}  {'(parts)':40} {'sprites/frame':>13} {'dE all':>7} {'dE Rick':>8}")
    for name, _ in APPROACHES:
        R = res[name]; parts = ", ".join(f"{k} {v / 1024:.0f}" for k, v in R["parts"].items())
        print(f"{name:10} {R['whole'] / 1024:9.0f} {R['delta'] / 1024:9.0f}  {parts:40} {R['spr'] / len(frames):13.1f} "
              f"{np.mean(R['de']):7.2f} {np.mean(R['defig']):8.2f}")
    rows = [np.hstack([M.PAL[im] for im in shots[name]]) for name, _ in APPROACHES]
    sheet = np.vstack(rows)[..., ::-1].astype(np.uint8)
    for j, (name, _) in enumerate(APPROACHES):
        cv2.putText(sheet, name, (4, j * 200 + 16), 0, 0.5, (0, 255, 255), 1)
    cv2.imwrite(os.path.join(M.OUT, f"approaches{n}.png"), cv2.resize(sheet, (1280, 400 * len(APPROACHES)), interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()

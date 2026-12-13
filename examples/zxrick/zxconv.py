#!/usr/bin/env python3
"""First pass: the rickroll clip as ZX Spectrum screens (256 x 192 bitmap, 8 x 8 colour attributes), 12.5 fps.

Per 8x8 cell every BRIGHT / INK / PAPER combination is tried (2 x 36, solid cells included): each pixel
is projected onto the segment between paper and ink, and the cell's error is the weighted distance from
its pixels to that segment plus NOISE x the dither's variance (pale pairs far apart cost more). The best pair wins, except that a cell takes the attribute most of its 4 neighbours have, and keeps last frame's attribute while that
is within HYST of the best (fewer attribute changes, less flicker; reset at shot cuts). Pixels are then
ordered-dithered (Bayer 4x4) between the two colours: no error diffusion.

    python3 examples/zxrick/zxconv.py [--static]   -> out/zx/rick.scrs (6912-byte SCR frames), out/zx/preview.gif

--mono (with --static): the figure in pure black and white, no shading, outlined.
--static: each shot's background is zxbg.py's plate converted once; a frame's cells clear of the (dilated)
figure matte copy it exactly, the rest are converted from the frame with the figure over the plate.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "examples", "rickroll"))
import numpy as np, cv2
import zxscreen as Z

N = 129                       # 10.3 s at 12.5 fps
STATIC = "--static" in sys.argv     # one static background per shot (zxbg.py plates), figure cells over it
HYST = 1.15
W8 = np.array([0.299, 0.587, 0.114]) * 3          # luma-weighted RGB distance
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


SWITCH = float(os.environ.get("SWITCH", 0.7))
SAT, NOISE = float(os.environ.get("SAT", 1.2)), float(os.environ.get("NOISE", 0.35))


def lin(rgb):                 # colours compared in gamma space (0-1): dither ratios then follow perceived tone
    return rgb / 255.0


def prep(f):                  # a little more saturation: the Spectrum's colours are all fully saturated
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV).astype(float); hsv[..., 1] = np.clip(hsv[..., 1] * SAT, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


CANDS = [(b, i, p) for b in (0, 1) for i in range(8) for p in range(i, 8)]
CL = lin(Z.PALETTE.astype(float))                  # 16 x 3, index bright * 8 + colour


PAIRS = {}            # art direction: the arcade shots as blue ink on white paper


def bg_convert(plate, K=1, clip=3.0, noise=0.15, pairs=None):
    """A shot's static background: local contrast raised (CLAHE on L), then at most K attribute pairs for the
    whole plate (greedy, by total cell error), each cell taking the best of them."""
    lab = cv2.cvtColor(plate, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    global NOISE
    keep, NOISE = NOISE, noise
    err, T = cell_errors(img); NOISE = keep
    chosen = [CANDS.index(p) for p in pairs] if pairs else []
    for _ in range(0 if pairs else K):
        rest = [k for k in range(len(CANDS)) if k not in chosen]
        cur = err[chosen].min(0) if chosen else np.full(err.shape[1:], np.inf)
        k = min(rest, key=lambda k: np.minimum(cur, err[k]).sum()); chosen.append(k)
    best = np.full(err.shape[1:], chosen[0])                     # the shot's main pair, others only where much better
    for k in chosen[1:]: best = np.where(err[k] < SWITCH * err[best, *np.indices(best.shape)], k, best)
    t = np.take_along_axis(T, best[None, ..., None], 0)[0]
    if FLAT:                                                     # no dither: a flat two-tone cut, specks smoothed away
        th, _ = cv2.threshold((t * 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = (t * 255 > th).reshape(24, 32, 8, 8).transpose(0, 2, 1, 3).reshape(192, 256)
        ink = cv2.medianBlur(ink.astype(np.uint8) * 255, 5) > 127
    else:
        ink = (t > np.tile(BAYER, (2, 2)).reshape(64)).reshape(24, 32, 8, 8).transpose(0, 2, 1, 3).reshape(192, 256)
    return ink, best


def lattice_bg(plate, hole, every=2, split=150):
    """Art-directed backdrop for the projected stained-glass lattice: per window (left/right of `split`), the slope of
    its leading across and along is fitted on the visible plate, its lines found as peaks of the dark-line profile
    along those directions, the spacing continued past the ends (into the hole behind the figure), and redrawn as
    clean 1-pixel lines inside the lattice area; vertical leading thinned to every `every`th line."""
    g = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(float)
    D = cv2.GaussianBlur(g, (0, 0), 1.5) - g
    yy, xx = np.indices(g.shape).astype(float)
    E = cv2.GaussianBlur(np.maximum(D, 0), (0, 0), 6); E = E / E.max() * 255
    te, _ = cv2.threshold(E[~hole].astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    win = cv2.morphologyEx(((E > te * 0.8) & ~hole).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    area = cv2.morphologyEx((win | hole).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0

    def prof(u, sel):
        b = np.round(u[sel]).astype(int); lo = b.min(); n = np.bincount(b - lo)
        p = np.bincount(b - lo, weights=D[sel]) / np.maximum(n, 1); p[n < 20] = 0
        return lo, p

    def lines(u, sel, step):
        lo, p = prof(u, sel)
        c = [lo + i for i in range(1, len(p) - 1) if p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] > 0.6]
        if len(c) > 2:
            d = np.median(np.diff(c))
            c = [c[0] - d * k for k in range(30, 0, -1)] + c + [c[-1] + d * k for k in range(1, 30)]
        return c[::step]

    ink = np.zeros(g.shape, bool)
    for side in (xx < split, xx >= split):
        sel = win & side
        sh = max(np.linspace(-0.1, 0.1, 41), key=lambda s: prof(yy - s * xx, sel)[1].std())
        sv = max(np.linspace(-0.3, 0.3, 61), key=lambda s: prof(xx - s * yy, sel)[1].std())
        U, V = yy - sh * xx, xx - sv * yy
        for c in lines(U, sel, 1): ink |= (np.abs(U - c) < 0.5) & area & side
        for c in lines(V, sel, every): ink |= (np.abs(V - c) < 0.5) & area & side
    return ink


def line_bg(plate, hole, gap=3):
    """Art-directed backdrop from the plate itself, one colour: large dark areas solid, fine dark detail (leading,
    edges) thinned to single-pixel lines; nothing inside the hole behind the figure (nor a few pixels round it)."""
    from skimage.morphology import skeletonize, remove_small_objects
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY)).astype(float)
    S = cv2.GaussianBlur(g, (0, 0), 4)
    t, _ = cv2.threshold(S[~hole].astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    solid = cv2.morphologyEx((S < t - 8).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    fine = remove_small_objects(skeletonize(cv2.GaussianBlur(g, (0, 0), 2) - g > 3), max_size=6, connectivity=2)
    hi = os.path.join(ROOT, "out", "zx", f"fine{line_bg.shot}.npy")
    if os.path.exists(hi):                                       # traced on the 4K original (zxbg.fine_lines)
        fine = np.load(hi); solid = np.load(hi.replace("fine", "solid"))
    near = cv2.dilate(hole.astype(np.uint8), np.ones((2 * gap + 1,) * 2, np.uint8)) > 0
    far = cv2.dilate(hole.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0   # no frame slivers against the figure
    solid = cv2.morphologyEx((solid & ~far).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    solid = remove_small_objects(solid, max_size=80, connectivity=1)              # nor patchy bits where the light is dim
    if line_bg.shot in EDGE_SOLIDS:                                # only solids reaching the screen edge (props, not ghosts)
        n_, lab = cv2.connectedComponents(solid.astype(np.uint8))
        edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
        solid = np.isin(lab, list(edge))
    yy, xx = np.indices(solid.shape)
    tint = (yy % 2 == 0) & ((xx + yy // 2) % 4 == 0) if line_bg.shot in TINT else False   # 1 in 8
    solid &= (xx + yy) % 2 == 0                                   # the window frames as a fixed 50% checker
    sw = getattr(line_bg, "swept", None)
    if line_bg.shot in EDGE_SOLIDS and sw is not None: fine = fine & ~sw   # no ghosts of the moving foot or its shadow
    return (solid | fine | tint) & ~near


def tint_bg(plate, hole):
    """A plain backdrop: only the blue-grey dot tint (moving props, e.g. a stand in a panning shot, drawn per frame)."""
    yy, xx = np.indices(hole.shape)
    return (yy % 2 == 0) & ((xx + yy // 2) % 4 == 0)


BESPOKE = {1: line_bg, 2: line_bg, 3: line_bg, 4: tint_bg, 5: line_bg, 6: line_bg, 7: line_bg, 8: line_bg, 9: line_bg, 10: line_bg, 11: line_bg}
PAPER = {}          # paper colour per bespoke shot (7 white unless given; 5 cyan was tried for shot 3, too strong)
TINT = {3, 4}          # bespoke shots whose white gets a sparse blue dot screen: a blue-grey cast
FREE = {8: ((0, 1, 2, 6), 23, 29), 9: ((0, 1, 2, 6), None, None)}   # shot: (colours allowed, first and end cell columns) of the full-colour backdrop right of the
# brickwork (which resumes right of the end column), down to the cell row where the figure first reaches that column


def colour_bg(plate, cols=(0, 1, 2, 6)):
    """Spectrum-style colour for cells free of the figure, without error diffusion: the plate is flattened
    into smooth tone regions, then each 8x8 cell picks the ink/paper pair whose fixed mixes (solid paper,
    25% dots, 50% checker, 75% dots, solid ink) best match it. Each pixel takes the nearest mix and the
    mix map is median-cleaned, so areas come out as flat colours and even ordered patterns."""
    f = cv2.medianBlur(cv2.bilateralFilter(prep(plate), 9, 40, 9), 7)
    X = lin(f.astype(float))                                           # 192 x 256 x 3
    yy, xx = np.mgrid[:192, :256]
    pats = [np.zeros((192, 256), bool), (yy % 2 == 0) & (xx % 2 == 0), (xx + yy) % 2 == 0,
            ~((yy % 2 == 1) & (xx % 2 == 1)), np.ones((192, 256), bool)]
    T = np.array([0, .25, .5, .75, 1])
    ink = np.zeros((192, 256), bool); best = np.zeros((24, 32), int); lev = np.zeros((192, 256), np.uint8)
    for cy in range(24):
        for cx in range(32):
            c = X[cy*8:cy*8+8, cx*8:cx*8+8].reshape(-1, 3)
            bestE = None
            for j, (br, i, pp) in enumerate(CANDS):
                if i not in cols or pp not in cols or {i, pp} in ({1, 6}, {1, 2}): continue   # blue+yellow mixes to grey, blue+red to purple
                ci, cp = CL[br*8+i], CL[br*8+pp]
                mix = cp[None] + T[:, None] * (ci - cp)[None]              # 5 x 3
                d = ((c[:, None] - mix[None]) ** 2).sum(-1)                # 64 x 5
                e = d.min(1).sum()
                if bestE is None or e < bestE: bestE, bj, bl = e, j, d.argmin(1)
            best[cy, cx] = bj; lev[cy*8:cy*8+8, cx*8:cx*8+8] = bl.reshape(8, 8)
    lev = cv2.medianBlur(lev, 5)
    for k in range(5): ink |= (lev == k) & pats[k]
    return ink, best
EDGE_SOLIDS = {3}   # the floor shadow of the moving foot stays out of the static screen
NO_SKIN = {3}       # no skin on screen: class maps only mislead (trouser creases taken for a face)
FIG_SKIN = {11}     # 4K-drawn figures whose skin still gets detail lines and the shadow dot screen (large faces)

# Props drawn as their own layer over the figure, per shot: a microphone (head box x0, y0, x1, y1 and stand x0, x1
# down from the head), in 256x192 screen pixels, fixed for the shot.
MIC = {2: ((135, 76, 146, 97), (139, 140))}


MICS = {}   # per-frame mic heads traced on 4K (zxbg.mic_track_hi): frame -> (x0, y0, x1, y1)


def mic_layer(n, k=None):
    """(shape, black) masks of shot n's microphone (frame k's, if tracked): a rounded head, outlined, its grille a
    centre line and dots, on a stand; or None."""
    if k in MICS:
        x0, y0, x1, y1 = (int(round(v)) for v in MICS[k]); c = (x0 + x1) // 2; s0, s1 = c - 1, c
    elif n in MIC: (x0, y0, x1, y1), (s0, s1) = MIC[n]
    else: return None
    yy, xx = np.indices((192, 256))
    head = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    head &= ~(((xx == x0) | (xx == x1)) & ((yy == y0) | (yy == y1)))           # round the corners
    stand = (xx >= s0) & (xx <= s1) & (yy > y1)
    shape = head | stand
    rim = head & ~(cv2.erode(head.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    q = 6 if x1 - x0 > 20 else 4                                     # diamond mesh, coarser on a big head
    grille = head & ((((xx - x0) + (yy - y0)) % q == 0) | (((xx - x0) - (yy - y0)) % q == 0))
    return shape, rim | grille | stand
   # shots whose background is drawn by hand-tuned rules, as blue ink on white

FLAT = True   # static backgrounds as flat two-tone shapes rather than dithered
MONO = "--mono" in sys.argv

SHADE_CELLS = False   # shadow as plain-white (non-BRIGHT) cells instead
HAIR_LIGHT = 88   # hair: only pixels brighter than this percentile (and inside it) are highlights
DET = 8   # how far below its surroundings a skin pixel must be to draw as a line


def mono(frame, fig, figcell, ink, best, static, cls=None):
    """The figure as pure 1-bit (no shading): local contrast raised, black below the figure's Otsu threshold,
    a black outline along its edge and a 1-pixel white gap outside it. Its cells become black (or a forced background pair's ink) on white (BRIGHT as the shot's background mostly is); their background pixels keep the
    static screen's pattern, its darker colour as black."""
    L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
    thr, _ = cv2.threshold(L[fig].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) if fig.any() else (128, None)
    black = (L < thr) & fig
    if getattr(mono, "fig", None) is not None: black = (mono.fig[0] | mono.fig[1]) & fig
    if cls is not None:                                                # skin: detail lines only, shading as dim white cells
        skin = np.isin(cls, (2, 3)) & fig
        G = L.astype(float)
        det = (G < cv2.GaussianBlur(G, (0, 0), 2.5) - DET) & skin
        n_, lab, stt, _ = cv2.connectedComponentsWithStats(det.astype(np.uint8), connectivity=8)
        det &= stt[lab, cv2.CC_STAT_AREA] >= 4                         # no specks
        if getattr(mono, "face", None) is not None: det = mono.face & skin   # traced on 4K (zxbg.face_lines_hi)
        black = np.where(skin, det, black)
        if getattr(mono, "fig", None) is not None:                     # light (blonde) hair: its 4K strands only, no fill
            black = np.where((cls == 1) & fig, mono.fig[1], black)
        hair = (cls == 1) & fig                                        # hair on its own threshold: dark with highlights,
        if hair.sum() > 30 and getattr(mono, 'fig', None) is None:                                            # whatever the jacket does to the figure's
            th, _ = cv2.threshold(L[hair].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            hi = (L > np.percentile(L[hair], HAIR_LIGHT)) & (cv2.erode(hair.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            black = np.where(hair, ~hi, black)                        # dark, a few highlights well inside (never at its edge)
        hand = (cls == 2) & fig                                        # hands over clothes: outlined in black
        k3 = np.ones((3, 3), np.uint8)
        black |= hand & ~(cv2.erode(hand.astype(np.uint8), k3) > 0) & (cv2.dilate((cls == 4).astype(np.uint8), k3) > 0)
        S = cv2.GaussianBlur(G, (0, 0), 4.0)
        st_, _ = cv2.threshold(S[skin].astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) if skin.sum() > 64 else (0, None)
        shade = skin & (S < st_)
        yy, xx = np.indices(L.shape)
        black |= shade & ~det & (yy % 2 == 0) & ((xx + yy // 2) % 2 == 0)   # shadow: 1-in-8 dot screen
    edge = fig & ~(cv2.erode(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    st_ink, st_best = static
    a = np.array([[CANDS[st_best[y, x]] for x in range(32)] for y in range(24)])           # 24 x 32 x (b, i, p)
    lum = lambda idx: (Z.PALETTE[idx].astype(float) @ [0.299, 0.587, 0.114])
    ink_dark = lum(a[..., 0] * 8 + a[..., 1]) < lum(a[..., 0] * 8 + a[..., 2])
    dark = np.repeat(np.repeat(ink_dark, 8, 0), 8, 1)
    bg_black = np.where(dark, st_ink, ~st_ink)
    fc = np.repeat(np.repeat(figcell, 8, 0), 8, 1)
    gap = (cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~fig       # white gap outside the outline
    fg = black | edge
    blk = lambda m: m.reshape(24, 8, 32, 8).transpose(0, 2, 1, 3).reshape(24, 32, 64)
    nfg = blk(fg).sum(-1)
    coloured = a[..., 1] != 0                                          # static pair whose ink isn't black (e.g. blue)
    keep = figcell & coloured & (nfg == 0)                             # nothing black to draw: keep the static colours
    whiten = np.repeat(np.repeat(figcell & coloured & ~keep & ~mono.tint, 8, 0), 8, 1)   # black/white cells: background goes white
    ink = np.where(fc, np.where(fig | gap, fg, np.where(whiten, False, bg_black)), ink)
    br = int(np.bincount(a[..., 0].ravel(), minlength=2).argmax())    # the background's BRIGHT: whites match
    bri = np.full((24, 32), br)
    if cls is not None:                                                # skin cells: lit bright white, shadow plain white
        cs = lambda m: m.reshape(24, 8, 32, 8).transpose(0, 2, 1, 3).reshape(24, 32, 64).sum(-1)
        ns = cs(skin); face = ns >= 16
        if SHADE_CELLS: bri[face] = np.where(cs(shade)[face] * 2 >= ns[face], 0, 1)
    pap = int(np.bincount(a[..., 2].ravel(), minlength=8).argmax())   # the background's paper: figure cells share it
    att = np.vectorize(lambda b: CANDS.index((int(b), 0, pap)))(bri)
    return ink, np.where(keep, st_best, np.where(figcell, att, best))


def cell_errors(frame):
    c = lin(prep(frame).astype(float)).reshape(24, 8, 32, 8, 3).transpose(0, 2, 1, 3, 4).reshape(24, 32, 64, 3)
    err = np.empty((len(CANDS), 24, 32)); T = []
    for k, (b, i, p) in enumerate(CANDS):
        P, I = CL[8 * b + p], CL[8 * b + i]; d = I - P; dd = (d * d * W8).sum()
        t = np.clip((((c - P) * d * W8).sum(-1) / dd), 0, 1) if dd > 0 else np.zeros(c.shape[:3])
        r = c - (P + t[..., None] * d)
        err[k] = (r * r * W8).sum((-1, -2)) + NOISE * dd * (t * (1 - t)).sum(-1)
        T.append(t)
    return err, np.array(T)


def convert(frame, prev_attr, cut, static=None, figcell=None):
    """frame: 192 x 256 x 3 sRGB -> (bitmap bool 192 x 256, attr 24 x 32 as (bright, ink, paper))."""
    c = lin(prep(frame).astype(float)).reshape(24, 8, 32, 8, 3).transpose(0, 2, 1, 3, 4).reshape(24, 32, 64, 3)
    err = np.empty((len(CANDS), 24, 32)); T = []
    for k, (b, i, p) in enumerate(CANDS):
        P, I = CL[8 * b + p], CL[8 * b + i]; d = I - P; dd = (d * d * W8).sum()
        t = np.clip((((c - P) * d * W8).sum(-1) / dd), 0, 1) if dd > 0 else np.zeros(c.shape[:3])
        r = c - (P + t[..., None] * d)
        err[k] = (r * r * W8).sum((-1, -2)) + NOISE * dd * (t * (1 - t)).sum(-1)   # + dither noise
        T.append(t)
    best = err.argmin(0)
    emin = err.min(0); yy, xx = np.indices((24, 32))
    for _ in range(2):                                   # a cell takes its neighbours' attribute when nearly as good
        nb = np.stack([np.roll(best, s_, a_) for s_, a_ in ((1, 0), (-1, 0), (1, 1), (-1, 1))])
        cnt = (nb[:, None] == nb[None]).sum(0); mode = np.take_along_axis(nb, cnt.argmax(0)[None], 0)[0]
        ok = (cnt.max(0) >= 3) & (err[mode, yy, xx] <= HYST * emin)
        best = np.where(ok, mode, best)
    if prev_attr is not None and not cut:
        keep = err[prev_attr, np.arange(24)[:, None], np.arange(32)] <= HYST * err.min(0)
        best = np.where(keep, prev_attr, best)
    if static is not None: best = np.where(figcell, best, static[1])
    t = np.take_along_axis(np.array(T), best[None, ..., None], 0)[0]           # 24 x 32 x 64
    th = np.tile(BAYER, (2, 2)).reshape(64)
    ink = (t > th).reshape(24, 32, 8, 8).transpose(0, 2, 1, 3).reshape(192, 256)
    if static is not None:                                           # background cells: the static screen exactly
        fc = np.repeat(np.repeat(figcell, 8, 0), 8, 1); ink = np.where(fc, ink, static[0])
    return ink, best


def main():
    src = np.load(os.path.join(ROOT, "out", "zx", "src512.npy"), mmap_mode="r")[:N]
    fr = np.array([cv2.resize(np.asarray(f), (256, 192), interpolation=cv2.INTER_AREA) for f in src])
    import layers as LY
    shot = LY.cuts(fr); cut = np.r_[True, np.diff(shot) > 0]
    print(f"{N} frames, {shot[-1] + 1} shots, cuts at {list(np.flatnonzero(cut))}")
    z = np.load(os.path.join(ROOT, "out", "zx", "plates.npz")) if STATIC else None
    ms = np.load(os.path.join(ROOT, "out", "zx", "mattes.npy"))[:N] if STATIC else None
    CLS = np.load(os.path.join(ROOT, "out", "zx", "classes.npy"))[:N] if STATIC else None
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "mic*.npz")):
        h = np.load(p); MICS.update(zip(h["frames"].tolist(), h["heads"]))
    FACES = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "face*.npz")):
        h = np.load(p); FACES.update(zip(h["frames"].tolist(), h["lines"]))
    FIGS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "figure*.npz")):
        h = np.load(p); FIGS.update(zip(h["frames"].tolist(), zip(h["dark"], h["lines"])))
    SHADOWS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "shadows*.npz")):
        h = np.load(p); SHADOWS.update(zip(h["frames"].tolist(), h["shadows"]))
    PERSONS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "person*.npz")):
        h = np.load(p); PERSONS.update(zip(h["frames"].tolist(), h["hands"]))
    HAIRS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "hair*.npz")):
        h = np.load(p); HAIRS.update(zip(h["frames"].tolist(), h["hands"]))
    HANDS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "hands*.npz")):
        h = np.load(p); HANDS.update(zip(h["frames"].tolist(), h["hands"]))
    STANDS = {}
    for p in __import__("glob").glob(os.path.join(ROOT, "out", "zx", "edge*.npz")):
        h = np.load(p)                                                   # figure edge and stand traced on 4K (zxbg.edge_figure_hi)
        for j, fno in enumerate(h["frames"].tolist()):
            ms[fno] = h["mattes"][j]; STANDS[fno] = h["stands"][j]
    if STATIC:
        import zxbg
        for n in range(shot[-1] + 1):
            idx = np.flatnonzero(shot == n)
            if n and len(idx) > 2: ms[idx] = zxbg.fix_heads(ms[idx])
    statics = {}
    out, prev, imgs, changes = bytearray(), None, [], []
    for k, f in enumerate(fr):
        st = fc = None
        if STATIC:
            n = shot[k]
            if n not in statics:
                pl = cv2.resize(z["plates"][n], (256, 192), interpolation=cv2.INTER_AREA)
                if n in BESPOKE:
                    hole = cv2.resize(z["holes"][n].astype(np.uint8), (256, 192)) > 0
                    line_bg.shot = n
                    fr_n = np.flatnonzero(shot == n)
                    line_bg.swept = cv2.dilate(np.any([cv2.resize(ms[j].astype(np.uint8), (256, 192), interpolation=cv2.INTER_AREA) > 0
                                                       for j in fr_n] + [SHADOWS[j] for j in fr_n if j in SHADOWS], 0).astype(np.uint8),
                                               np.ones((9, 9), np.uint8)) > 0
                    statics[n] = ((BESPOKE[n](pl, hole), np.full((24, 32), CANDS.index((0, 1, PAPER.get(n, 7))))), pl)
                    if n in FREE:                                        # cells the figure never reaches: full colour, any attributes
                        fr_n = np.flatnonzero(shot == n)
                        U = np.any([(PERSONS[j] if j in PERSONS else cv2.resize(ms[j].astype(np.uint8), (256, 192), interpolation=cv2.INTER_AREA) > 0)
                                    for j in fr_n], 0)
                        cols, X, X2 = FREE[n]
                        Ur = U.reshape(24, 8, 32, 8).any((1, 3))
                        hit = np.flatnonzero(Ur[:, X:X2].any(1)) if X is not None else []; Y = hit[0] if len(hit) else 24
                        Uc = np.ones((24, 32), bool); Uc[:Y, X:X2] = False   # sharp edge on cell boundaries
                        if X is None:                                    # the lit arch openings: warm cells clear of the figure
                            hv = cv2.cvtColor(pl, cv2.COLOR_RGB2HSV).astype(int)   # orange lamplight, above the wet floor
                            warm = ((hv[..., 0] >= 5) & (hv[..., 0] <= 30) & (hv[..., 1] > 80) & (hv[..., 2] > 60)).reshape(24, 8, 32, 8).mean((1, 3)) > 0.4
                            warm[20:] = False
                            Uc = ~(warm & ~(cv2.dilate(Ur.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
                        global SWITCH
                        sw, SWITCH = SWITCH, 1.0
                        fi, fb = colour_bg(pl, cols)
                        SWITCH = sw
                        (bi, bb), _ = statics[n]
                        free = np.repeat(np.repeat(~Uc, 8, 0), 8, 1)
                        statics[n] = ((np.where(free, fi, bi), np.where(~Uc, fb, bb)), pl)
                else:
                    if n == 0: pl[:] = 0                                 # the fade-in: black
                    statics[n] = (bg_convert(pl, pairs=PAIRS.get(n)), pl)
            (st_ink, st_best), pl = statics[n]; st = (st_ink, st_best)
            m = cv2.resize(ms[k].astype(np.uint8), (256, 192), interpolation=cv2.INTER_AREA) > 0
            if k in PERSONS:
                m = PERSONS[k].copy()
                if k in FIGS:                                            # small figure: no thin spurs into the arches
                    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0                        # the 4K person outline replaces the (head-fixed) matte
            if k in HAIRS: m = m | HAIRS[k]                              # the matte can miss lit hair: the 4K hair is figure
            sh = SHADOWS.get(k)
            if sh is not None:                                           # cast shadows are not the figure (zxbg.shadows_hi)
                m = m & ~sh
            m0 = m; m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            fc = m.reshape(24, 8, 32, 8).any((1, 3)) if n else np.zeros((24, 32), bool)
            f0 = f; f = np.where(m[..., None], f, pl)                    # figure over the plate
        mic = mic_layer(shot[k], k) if STATIC else None
        if mic is not None: fc = fc | (cv2.dilate(mic[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).reshape(24, 8, 32, 8).any((1, 3))
        ink, best = convert(f, prev, cut[k], st, fc)
        mic = mic_layer(n, k) if STATIC else None
        if mic is not None:                                              # the mic's cells (and its white rim) join the figure's
            halo = cv2.dilate(mic[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fc = fc | halo.reshape(24, 8, 32, 8).any((1, 3))
        cls = CLS[k] if STATIC and shot[k] not in NO_SKIN else None
        if STATIC and k in HANDS:                                        # hands traced on the 4K original (zxbg.hands_hi)
            from skimage.morphology import remove_small_objects
            cls = cls.copy(); cls[remove_small_objects(HANDS[k], max_size=15) & (cls != 3)] = 2
        mono.face = FACES.get(k) if STATIC else None
        mono.fig = FIGS.get(k) if STATIC else None                       # the whole figure drawn from 4K (zxbg.figure_hi)
        if mono.fig is not None and n not in FIG_SKIN: cls = None
        mono.tint = STATIC and n in TINT                                 # its dots carry on, black, in the figure's cells
        if STATIC and k in HAIRS and cls is not None:                    # hair traced on 4K (zxbg.hands_hi, cls=1)
            cls = cls.copy(); cls[HAIRS[k] & (cls != 3)] = 1
        if MONO and STATIC and n: ink, best = mono(f0, m0 | (mic[0] if mic is not None else False), fc, ink, best, st, cls)   # the mic counts as figure: its cells go black on white
        if STATIC and MONO and SHADOWS.get(k) is not None:              # shadows as their own layer: a 50% checker that
            sh = SHADOWS[k] & ~m0                                        # joins the shoe (no white gap between)
            yy, xx = np.indices(sh.shape)
            ink = np.where(sh, (xx + yy) % 2 == 0, ink)
        if STATIC and k in STANDS:                                      # the stand: per frame, blue on the backdrop
            ink = np.where(STANDS[k] & ~np.repeat(np.repeat(fc, 8, 0), 8, 1), True, ink)
        if mic is not None and MONO:
            hand = cv2.dilate(((cls == 2) & (np.indices(cls.shape)[0] > (MICS[k][3] if k in MICS else MIC[n][0][3]))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ink = np.where(halo & ~hand, mic[1], ink)                    # mic on top, one white pixel all round; the hand over the stand
            mc = (mic[0] & ~hand).reshape(24, 8, 32, 8).any((1, 3))     # its cells take the figure's black-on-white
            fa = best[fc & (np.array(CANDS)[best][..., 1] == 0)]
            if mc.any() and fa.size: best = np.where(mc, np.bincount(fa).argmax(), best)
        attr = np.array([[Z.attr_byte(*CANDS[best[y, x]]) for x in range(32)] for y in range(24)], np.uint8)
        scr = Z.pack(ink, attr)
        if shot[k] == 0: prev = best; continue                          # the blank fade-in frame is dropped
        out += scr
        if prev is not None: changes.append((best != prev).sum())
        if k and cut[k] and changes: changes.pop()
        prev = best; imgs.append(Z.render(scr))
    os.makedirs(os.path.join(ROOT, "out", "zx"), exist_ok=True)
    open(os.path.join(ROOT, "out", "zx", "rick.scrs"), "wb").write(out)
    np.save(os.path.join(ROOT, "out", "zx", "shots.npy"), shot[shot > 0])
    print(f"wrote {len(out) // 6912} screens; attribute cells changed per frame: mean {np.mean(changes):.0f} of 768")
    from PIL import Image
    ims = [Image.fromarray(i).resize((512, 384), Image.NEAREST) for i in imgs]
    ims[0].save(os.path.join(ROOT, "out", "zx", "preview.gif"), save_all=True, append_images=ims[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()

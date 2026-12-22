"""Reduce a full-resolution CLD drawing to 95x63.
  coverage  - fraction of each Casio cell covered by line ink, thresholded (the naive way).
  centre    - thin the CLD lines to centre lines at full resolution, mark a Casio pixel if enough centre-line
              samples fall in it, then thin again so strokes are 1 px.
  coarse    - rerun CLD with filter sizes scaled to Casio pixels (sigma_c, sigma_m x ~2.5), so only strokes that
              matter at 95x63 survive, then reduce by centre lines."""
import sys, cv2, numpy as np
from skimage.morphology import skeletonize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, cld as CL
W, H = 95, 63

def cells(mask, frac):
    h, w = mask.shape
    ys = (np.arange(h) * H // h); xs = (np.arange(w) * W // w)
    acc = np.zeros((H, W)); cnt = np.zeros((H, W))
    np.add.at(acc, (ys[:, None].repeat(w, 1), xs[None, :].repeat(h, 0)), mask)
    np.add.at(cnt, (ys[:, None].repeat(w, 1), xs[None, :].repeat(h, 0)), 1)
    return acc / cnt >= frac

def centre(line, k):
    sk = skeletonize(line)
    h, w = sk.shape; ys, xs = np.nonzero(sk)
    hits = np.zeros((H, W), int); np.add.at(hits, (ys * H // h, xs * W // w), 1)
    out = skeletonize(hits >= k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    return np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 3])

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    c = C.crop_aspect(rgb).astype(np.float32) / 255
    g = np.asarray(G.norm(G.mag_lin(c)), np.float32) * 255
    fine = CL.cld(g, iters=3)
    coarse = CL.cld(g, iters=3, sc=2.5, sm=7.0)
    S = 4
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    bw = lambda b: cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    big = lambda b: cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    tiles = [(src, "colour 95x63"), (big(fine), "CLD full res (fine)"), (big(coarse), "CLD full res (Casio-scaled filters)"),
             (bw(cells(fine, 0.30)), "coverage >= 30%"), (bw(centre(fine, 3)), "fine, centre lines"),
             (bw(centre(coarse, 3)), "Casio-scaled, centre lines")]
    lab = [cv2.putText(cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)), n, (4, 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA) for t, n in tiles]
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(lab[:3]), np.hstack(lab[3:])]))

COVER = 0.30

DARK, TEXTURE = 65.0, 0.075

def texture(g):
    """Fine-scale texture: |grey - blur(sigma 1)|, pooled (sigma 3, median 5 to ignore isolated edges),
    as Weber contrast against the local mean. On Lena: dark band ~0.04-0.055, hair ~0.10-0.12."""
    m = cv2.GaussianBlur(g, (0, 0), 5)
    f = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    f = cv2.medianBlur(cv2.GaussianBlur(f, (0, 0), 3).astype(np.float32), 5) / (m + 10)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)

def dark_mass(g, dark=DARK, tex=TEXTURE):
    """Areas that are perceptually just dark: dark (|rgb| grey 0..255 averaged per Casio pixel below `dark`) AND
    untextured (texture below `tex`). These become solid black, swallowing CLD's lines; dark textured areas such
    as hair keep their lines. Masses only, no specks."""
    s = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    d = (cv2.GaussianBlur(s, (0, 0), 1.0) < dark) & (cv2.GaussianBlur(texture(g), (0, 0), 1.0) < tex)
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d, connectivity=4)
    return np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 12])

HF = 0.0             # busy-patch filter off by default: on Lena/Open Images it cannot tell hair from grass

def texture_full(g):
    """texture() at full resolution (same measure, not reduced to 95x63)."""
    m = cv2.GaussianBlur(g, (0, 0), 5)
    f = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    return cv2.medianBlur(cv2.GaussianBlur(f, (0, 0), 3).astype(np.float32), 5) / (m + 10)

def busy(g, hf=HF):
    """High-frequency patches at 95x63: fine texture (Weber, as texture()) above `hf`, smoothed and kept only as
    sizeable patches. Lena's hair sits around 0.10-0.12, so it stays below the default and keeps its lines."""
    t = cv2.GaussianBlur(texture(g), (0, 0), 1.2) > hf
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=4)
    return np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 20])

def figure(rgb, iters=5, inset=0.08):
    """Figure-ground: GrabCut (seeded, deterministic) from a rectangle inset from the frame edges, at 4x Casio size.
    Returns the subject mask at 95x63; falls back to 'everything is figure' if GrabCut finds nothing sensible."""
    c = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(c, cv2.COLOR_RGB2BGR); h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8); bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
    rect = (int(w * inset), int(h * inset), int(w * (1 - 2 * inset)), int(h * (1 - 2 * inset)))
    cv2.setRNGSeed(0)
    cv2.grabCut(bgr, mask, rect, bg, fg, iters, cv2.GC_INIT_WITH_RECT)
    m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    f = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    f = cv2.morphologyEx(f.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    if not 0.03 < f.mean() < 0.97: return np.ones((H, W), bool)
    return f

GROUND_BUSY = 0.0     # figure-ground calming off: failed about as often as it helped on Open Images

WHITE_TAU, WHITE_COVER = 0.2, 0.5   # stricter edge test for white lines inside a dark mass
SNAP = 0.01           # line cells lighter than their surroundings by more than this are dropped (0 = off)
MERGE = True          # outlines meet the dark masses, and lines inside a mass are drawn white

def merge(line, mass, strong=None, fillable=None):
    """The FDoG line sits a cell or two off an edge, on its light side, and is always black. By a dark
    mass: the gap between mass and line is filled (the line becomes the mass's border). Then each line
    cell with black all round, at least two cells in from the black's edge, is drawn white; others stay black."""
    k3 = np.ones((3, 3), np.uint8)
    dil = lambda m: cv2.dilate(m.astype(np.uint8), k3).astype(bool)
    grown = mass.copy()
    for _ in range(2):                 # a gap is up to two cells: white, touching the mass and an outside line
        out_line = line & ~grown
        grown |= ~grown & ~line & dil(grown) & dil(out_line) & (True if fillable is None else fillable)
    # each line cell takes the colour opposite its surroundings (the non-line cells round it)
    bg = (~line).astype(np.float32); ink = (grown & ~line).astype(np.float32)
    nb = cv2.filter2D(bg, -1, k3.astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    nk = cv2.filter2D(ink, -1, k3.astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    deep = cv2.erode((grown | line).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    white_line = line & deep & (nb > 0) & (nk >= nb)        # black all round, two cells in from any edge
    if strong is not None:                                   # white-on-black needs a stronger edge
        white_line &= strong
    return (grown | line) & ~white_line

DARK_LO = 35.0        # dark masses lighter than this get white knight's pattern when shading
SHADE = True          # mid-tone shading in knight's pattern

def knight(h=H, w=W):
    """Knight's-move lattice: one pixel in five, each a knight's move from its neighbours."""
    y, x = np.mgrid[:h, :w]
    return (x + 2 * y) % 5 == 0

def shade(g, lo=DARK, hi=150.0, tex=0.10):
    """Smooth mid-grey areas (between `lo` and `hi`) get knight's pattern, so shaded sides of rounded
    objects read as solid."""
    s = cv2.GaussianBlur(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    smooth = cv2.GaussianBlur(texture(g), (0, 0), 1.0) < tex
    return smooth & (s < hi) & knight()

def shade_dark(g, lo=DARK_LO, hi=DARK, tex=0.10):
    """Smooth dark-grey areas (between `lo` and `hi`): white knight's pattern, the inverse of `shade`."""
    s = cv2.GaussianBlur(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    smooth = cv2.GaussianBlur(texture(g), (0, 0), 1.0) < tex
    return smooth & (s > lo) & knight()

WORK = 512            # photos wider than this (after cropping) are scaled down to it before converting
GAP_FILL = 30         # the merge only fills gaps darker than DARK + this (None = any gap)
HOLLOW = 8            # cells inside a dark mass this much lighter than around them stay white (0 = off)

def convert(rgb, cover=COVER, dark=DARK, tex=TEXTURE, hf=HF, ground=GROUND_BUSY, want=False, merged=MERGE, wtau=WHITE_TAU, wcover=WHITE_COVER, shading=SHADE, snap=SNAP, gap_fill=GAP_FILL, hollow=HOLLOW):
    c = C.crop_aspect(rgb)
    if c.shape[1] > WORK:  # filter sizes are in source pixels, tuned at ~512 wide: scale big photos down first
        c = cv2.resize(c, (WORK, round(c.shape[0] * WORK / c.shape[1])), interpolation=cv2.INTER_AREA)
    c = c.astype(np.float32) / 255
    g = np.asarray(G.norm(G.mag_lin(c)), np.float32) * 255
    line, mass = cells(CL.cld(g, iters=3), cover), dark_mass(g, dark, tex)
    if snap:              # keep a line cell only on the dark side of its edge, so lines don't eat into light shapes
        sm = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        line &= sm <= cv2.GaussianBlur(sm, (0, 0), 1.0) + snap
    if merged:
        strong = cells(CL.cld(g, tau=wtau, iters=3), wcover) if wtau else None
        sm = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        fillable = sm < dark + gap_fill if gap_fill is not None else None   # don't fill a light gap (a face)
        if hollow:    # light detail inside a dark mass (eye whites) stays white
            mass = mass & ~(sm > cv2.GaussianBlur(sm, (0, 0), 1.5) + hollow)
        out = merge(line, mass, strong, fillable)
    else:
        out = line | mass
    if shading:
        near = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out = out | (shade(g) & ~near & ~mass)
        # inverse: the lighter, smooth parts of a dark mass get white knight's pattern, clear of its border and lines
        inner = cv2.erode(mass.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cv2.dilate(
            (out & ~mass).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out = out & ~(shade_dark(g) & inner)
    if hf:                                              # busy patches: drop their lines, keep their tone as a solid
        m = busy(g, hf); s = cv2.GaussianBlur(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        out[m] = s[m] < np.median(s)
    fig = None
    if ground:                                          # busy patches in the background only: solid by tone
        fig = figure(rgb)
        t = cv2.GaussianBlur(texture(g), (0, 0), 1.2) > ground
        m = t & ~cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
        s = cv2.GaussianBlur(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
        out[m] = s[m] < np.median(s)
    return (out, fig) if want else out


# --- busyness metric and per-picture steering -------------------------------------------------------------
BAND = (0.25, 0.37)   # (busy, ink) of the pictures that look right (Lena, House)

def busy(b):
    """Fraction of the image covered by dense black/white flicker: 5x5 windows where the mean count of
    neighbour transitions per pixel exceeds 0.6. Clean lines and solid areas score low; speckle scores high."""
    b = b.astype(np.int8)
    t = np.pad(np.abs(np.diff(b, axis=1)), ((0, 0), (0, 1))) + np.pad(np.abs(np.diff(b, axis=0)), ((0, 1), (0, 0)))
    return float((cv2.boxFilter(t.astype(np.float32), -1, (5, 5)) > 0.6).mean())

def steer(rgb, band=BAND, covers=(0.30, 0.40, 0.50, 0.60, 0.70), darks=(65, 80, 95, 110, 125), **kw):
    """Pick the line-coverage and dark thresholds that bring (busy, ink) closest to `band`, preferring the
    defaults when equally close. Returns (image, cover, dark)."""
    best = None
    for cv in covers:
        for dk in darks:
            b = convert(rgb, cover=cv, dark=dk, **kw)
            cost = abs(busy(b) - band[0]) + abs(b.mean() - band[1]) + 0.02 * (covers.index(cv) + darks.index(dk))
            if best is None or cost < best[0]: best = (cost, b, cv, dk)
    return best[1:]

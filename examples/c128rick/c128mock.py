"""Mock-up of the C128 (VIC-II, PAL) conversion of one shot, obeying the hardware's rules exactly.

Screen: 320x200 hires bitmap, two colours per 8x8 cell (screen RAM). The backdrop is the Spectrum-style art
(blue ink on white): fine lines traced on the 4K plate, solid parts as a 50% checker. Rick's cells take black ink:
outline, dark areas, detail lines, the 1-in-8 shadow dots on skin.

Colour comes from multicolour sprites *behind* the bitmap (sprite priority: background), so they show only
through the bitmap's 0-bits: black line art on top, flat colour fills under it. The sprites form a grid over
Rick's bounding box: at most 8 columns (one hardware sprite each, so never more than 8 on a raster line), rows of
21 lines re-used down the screen by a raster-interrupt plexer. Multicolour sprite pixels are 2 hires pixels wide
(4 if X-expanded, used only when the figure is wider than 8 x 24 = 192 px): 00 transparent, 01 shared colour 1
(skin), 11 shared colour 2 (coat/shirt), 10 the sprite's own colour (hair).

    python3 examples/c128rick/c128mock.py [shot]     -> out/c128/mock{shot}.png (and a sprite-grid overlay)
"""
import os, sys, glob, subprocess
import numpy as np, cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "out", "c128")
HI = os.path.join(OUT, "hi")
SHOTS = {1: range(1, 8), 2: range(8, 12), 3: range(12, 25), 4: range(25, 30), 5: range(30, 51), 6: range(51, 66), 7: range(66, 93), 8: range(93, 99), 9: range(99, 109), 10: range(109, 118), 11: range(118, 128)}
# Pepto's PAL VIC-II palette
PAL = np.array([[0, 0, 0], [255, 255, 255], [104, 55, 43], [112, 164, 178], [111, 61, 134], [88, 141, 67],
                [53, 40, 121], [184, 199, 111], [111, 79, 37], [67, 57, 0], [154, 103, 89], [68, 68, 68],
                [108, 108, 108], [154, 210, 132], [108, 94, 181], [149, 149, 149]], np.uint8)
BLACK, WHITE, BLUE, ORANGE, LRED, LGREY, GREY, YELLOW, BROWN = 0, 1, 6, 8, 10, 15, 12, 7, 9
BG_INK, BG_PAPER = BLUE, WHITE
MC1, MC2, OWN = LRED, LGREY, ORANGE           # skin, coat/collar, hair


def extract(frames):
    V = glob.glob("/mnt/user-data/uploads/*/*4K Remaster*.webm")[0]; os.makedirs(HI, exist_ok=True)
    for i in frames:                           # the 4:3 picture, cropped to 3:2 (320x200 PAL), a little top-weighted
        p = os.path.join(HI, f"{i}.png")
        if not os.path.exists(p):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{i * 0.08 + 0.005}", "-i", V, "-frames:v", "1",
                            "-vf", "crop=ih*4/3:ih*8/9:(iw-ih*4/3)/2:ih/9*0.3,scale=2560:1600:flags=area", p], check=True)


def classes(frames):
    """MediaPipe selfie_multiclass on each 4K frame -> per frame 200x320 class map (0 bg, 1 hair, 2 body skin,
    3 face skin, 4 clothes, 5 other), from confidences averaged over each 8x8 block of the 2560x1600 frame."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "out", "models", "selfie_multiclass.tflite")),
        output_confidence_masks=True))
    out = []
    for i in frames:
        f = cv2.imread(os.path.join(HI, f"{i}.png"))[..., ::-1]
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))).confidence_masks
        c = np.stack([cv2.resize(m.numpy_view().astype(np.float32).squeeze(), (320, 200), interpolation=cv2.INTER_AREA) for m in cm])
        out.append(c.argmax(0))
    return np.array(out)


def plate(frames, cls, min_frac=0.4):
    """The shot's 4K grey plate: median of the pixels Rick never covers (frames lined up first on a pan), NaN
    where he always stands."""
    F, M = [], []
    for i, c in zip(frames, cls):
        F.append(cv2.cvtColor(cv2.imread(os.path.join(HI, f"{i}.png")), cv2.COLOR_BGR2GRAY).astype(np.float32))
        m = cv2.resize((c != 0).astype(np.uint8), (2560, 1600), interpolation=cv2.INTER_NEAREST)
        M.append(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (161, 161))) > 0)   # wide: no ghost edges
    sm = lambda a: cv2.resize(a, (640, 400), interpolation=cv2.INTER_AREA)
    ref = len(F) // 2; win = cv2.createHanningWindow((640, 400), cv2.CV_32F)
    def flat(j):                                                  # the frame with him blanked out, for alignment
        g = sm(F[j]); m = sm(M[j].astype(np.float32)) > 0
        return np.where(m, g[~m].mean() if (~m).any() else g.mean(), g).astype(np.float32)
    sh = [cv2.phaseCorrelate(flat(ref), flat(j), win)[0] for j in range(len(F))]
    if max(abs(dx) + abs(dy) for dx, dy in sh) > 3:              # a camera pan: line the frames up on the middle one
        for j, (dx, dy) in enumerate(sh):                        # first (else poles and edges smear into ghosts)
            T = np.float32([[1, 0, -4 * dx], [0, 1, -4 * dy]])
            F[j] = cv2.warpAffine(F[j], T, (2560, 1600), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            M[j] = cv2.warpAffine(M[j].astype(np.uint8), T, (2560, 1600), flags=cv2.INTER_NEAREST, borderValue=1) > 0
    with np.errstate(all="ignore"):
        pl = np.nanmedian(np.where(np.array(M), np.nan, np.array(F)), 0)
    seen = (~np.array(M)).sum(0)                                  # seen in too few frames: edges of him echo there
    pl[seen < max(1 if min_frac == 0 else 2, int(min_frac * len(frames) + 0.5))] = np.nan
    hole = np.isnan(pl)
    if hole.any():                                                # first fall back to a tight mask's median
        with np.errstate(all="ignore"):
            T = [cv2.resize((c != 0).astype(np.uint8), (2560, 1600), interpolation=cv2.INTER_NEAREST) for c in cls]
            T = [cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0 for t in T]
            p2 = np.nanmedian(np.where(np.array(T), np.nan, np.array(F)), 0)
        pl = np.where(hole, p2, pl); hole = np.isnan(pl)
    return pl


def render_plate(pl, thr=2.5, gaps="inpaint", local=False):
    """A 4K plate -> the 200x320 ink mask: fine dark lines as single pixels, solid dark areas as a 50% checker.
    Unseen (NaN) areas are inpainted from the wall round them, or with gaps="checker" drawn solid."""
    from skimage.morphology import skeletonize, remove_small_objects
    hole = np.isnan(pl)
    gap = hole.copy()
    if gaps == "checker": pl = np.where(hole, np.nanmedian(pl), pl).astype(np.float32); hole = np.zeros_like(hole)
    if hole.any():                                                # never seen: inpainted from the wall around it
        sm = cv2.resize(np.nan_to_num(pl, nan=0).astype(np.uint8), (640, 400), interpolation=cv2.INTER_AREA)
        hm = cv2.dilate(cv2.resize(hole.astype(np.uint8), (640, 400), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
        fill = cv2.resize(cv2.inpaint(sm, hm, 9, cv2.INPAINT_TELEA), (2560, 1600), interpolation=cv2.INTER_CUBIC)
        pl = np.where(hole, fill.astype(np.float32), pl)
    hole = np.zeros_like(hole)                                    # no blank paper left (it showed as a white halo)
    L = (cv2.GaussianBlur(pl, (0, 0), 10) - pl > thr) & ~hole
    L = remove_small_objects(skeletonize(L), max_size=60, connectivity=2)
    fine = remove_small_objects(skeletonize(L.reshape(200, 8, 320, 8).any((1, 3))), max_size=4, connectivity=2)
    k = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(np.clip(cv2.GaussianBlur(pl, (0, 0), 3), 0, 255).astype(np.uint8))
    t, _ = cv2.threshold(k[~gap].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sd = cv2.morphologyEx(((k < t - 8) & ~hole).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    solid = sd.reshape(200, 8, 320, 8).mean((1, 3)) > 0.5
    if local:                                                     # haze washes the tracery out unevenly: a local
        g6 = cv2.resize(np.clip(pl, 0, 255).astype(np.float32), (320, 200), interpolation=cv2.INTER_AREA)   # cutoff,
        g6 = cv2.GaussianBlur(g6, (0, 0), 1.2)                    # and no small white holes inside the solid
        dd = g6 - cv2.GaussianBlur(g6, (0, 0), 12)                     # scaled to the local contrast, so the
        sdv = np.sqrt(cv2.GaussianBlur(dd * dd, (0, 0), 12)) + 0.8      # faint tracery low in the haze still counts
        solid = dd / sdv < -0.3
        solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        nl, lb, st, _ = cv2.connectedComponentsWithStats((~solid).astype(np.uint8), connectivity=4)
        solid |= np.isin(lb, [k for k in range(1, nl) if st[k, 4] < 12])
        hz = fine & np.roll(fine, 1, 1) & np.roll(fine, -1, 1) & np.roll(fine, 2, 1)   # straight leading: a pane
        low = ~solid.copy(); low[:140] = False                          # white low down with no leading is haze
        nl, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN,
                                                                         np.ones((3, 3), np.uint8)), connectivity=4)
        hzc = np.bincount(lb[hz], minlength=nl)
        fog = np.isin(lb, [k for k in range(1, nl) if hzc[k] < 0.02 * st[k, 4] + 3]) & (sdv < 2.0)
        solid |= fog; fine &= ~cv2.dilate(fog.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        er = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fine[150:] &= ~er[150:]                                         # stray marks inside the solid low down
        nl, lb, st, _ = cv2.connectedComponentsWithStats(fine.astype(np.uint8), connectivity=8)   # small rings
        ring = [k for k in range(1, nl) if st[k, 1] >= 165 and st[k, 2] <= 14 and st[k, 3] <= 20 and st[k, 2] > 2]
        fine &= ~np.isin(lb, ring)                                      # low down: ghosts of his legs
    if gaps == "checker": solid |= gap.reshape(200, 8, 320, 8).mean((1, 3)) > 0.5; fine &= ~(gap.reshape(200, 8, 320, 8).mean((1, 3)) > 0.5)
    yy, xx = np.indices((200, 320))
    hole200 = hole.reshape(200, 8, 320, 8).mean((1, 3)) > 0.5
    return fine | (solid & ((xx + yy) % 2 == 0))




def backdrop(frames, cls, thr=2.5):
    """The shot's static backdrop (ink mask, 200x320) and no hole (unseen areas are inpainted)."""
    return render_plate(plate(frames, cls), thr), np.zeros((200, 320), bool)


def figure(i, c):
    """Rick's line art for one frame -> (fig mask, black pixels), 200x320, from the 4K frame and class map."""
    f = cv2.imread(os.path.join(HI, f"{i}.png"))
    g4 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fig = c != 0
    fig = cv2.morphologyEx(fig.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.resize(f, (320, 200), interpolation=cv2.INTER_AREA)[..., 1])
    skin, hair, cloth = np.isin(c, (2, 3)) & fig, (c == 1) & fig, np.isin(c, (4, 5)) & fig
    gb = cv2.GaussianBlur(g4, (0, 0), 2)                               # detail lines at 4K, brought down
    lines = ((cv2.GaussianBlur(gb, (0, 0), 16) - gb) > 6).reshape(200, 8, 320, 8).mean((1, 3)) >= 0.3
    black = np.zeros_like(fig)
    if cloth.any():                                                    # clothes: their dark parts solid
        t, _ = cv2.threshold(L[cloth].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        black |= cloth & (L < t)
    if hair.any():                                                     # hair: the deepest shadows and strands
        black |= hair & ((L < np.percentile(L[hair], 8)) | (lines & (L < np.percentile(L[hair], 40))))
    if skin.any():                                                     # skin: features as lines, shadow as dots
        black |= skin & lines & (L < np.percentile(L[skin], 35))
        S = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 3)
        st, _ = cv2.threshold(S[skin].astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yy, xx = np.indices(L.shape)
        black |= skin & (S < st - 12) & ~lines & (yy % 4 == 0) & ((xx + yy // 2) % 4 == 0)   # 1 in 16, deep shadow only
    edge = fig & ~(cv2.erode(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return fig, black | edge, (skin, hair, cloth, L)


def sprites(fig, parts):
    """The colour layer as multicolour sprites on a grid: -> (200x320 colour index or -1, grid (x0, y0, cols,
    rows, expand), per-pixel 2-bit codes at sprite resolution)."""
    skin, hair, cloth, L = parts
    want = np.full((200, 320), 0, np.uint8)                            # 2-bit codes at hires resolution
    want[skin] = 1; want[cloth & (L >= 60)] = 3; want[hair] = 2
    if skin.any(): want[skin & (L >= np.percentile(L[skin], 40))] = 4      # lit skin: light red / white checker
    if hair.any(): want[hair & (L >= np.percentile(L[hair], 45))] = 5      # lit hair: orange / light red checker         # dark clothes stay black in the bitmap anyway
    ys, xs = np.nonzero(want)
    if not len(xs): return np.full((200, 320), -1), None
    x0, x1, y0, y1 = xs.min() & ~1, xs.max() + 1, ys.min(), ys.max() + 1
    expand = (x1 - x0) > 8 * 24
    sw = 48 if expand else 24; px = sw // 12
    cols = min(8, -(-(x1 - x0) // sw)); rows = -(-(y1 - y0) // 21)
    col = np.full((200, 320), -1)
    for r in range(rows):
        for q in range(cols):
            sx, sy = x0 + q * sw, y0 + r * 21
            for yy in range(sy, min(sy + 21, 200)):
                for k in range(12):                                    # each fat pixel: the commonest wanted code
                    a, b = sx + k * px, min(sx + (k + 1) * px, 320)
                    if a >= 320: break
                    v = np.bincount(want[yy, a:b], minlength=6); v[0] = v[0] if v[1:].sum() < px / 2 else 0
                    code = int(v.argmax())
                    if code >= 4: code = ((1, 0), (2, 1))[code - 4][(yy + k) % 2]
                    if code: col[yy, a:b] = {1: MC1, 2: OWN, 3: MC2}[code]
    return col, (x0, y0, cols, rows, expand)


def render(bg, hole, fig, black, col):
    """Compose by the VIC-II rules -> 200x320 palette indices, and the per-cell colours."""
    near = cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # the figure and its 1-px white gap
    figcell = near.reshape(25, 8, 40, 8).any((1, 3))
    fc = np.repeat(np.repeat(figcell, 8, 0), 8, 1)
    bit = np.where(fc, np.where(near, black, False), bg & ~near)       # figure cells: line art; others: backdrop
    ink = np.where(fc, BLACK, BG_INK); paper = BG_PAPER
    out = np.where(bit, ink, np.where(col >= 0, col, paper))           # sprites behind: only through 0-bits
    return out, figcell


def sprite_only(fig, parts, bg):
    """Rick wholly in multicolour sprites in front of an untouched backdrop: shared 01 black, 11 light red (skin);
    10 the sprite's own colour, chosen per sprite from what its pixels want (hair orange, shirt light grey...).
    -> 200x320 palette indices, grid."""
    skin, hair, cloth, L = parts
    want = np.full((200, 320), -1)                                     # wanted palette colour per hires pixel
    want[cloth] = LGREY; want[hair] = ORANGE; want[skin] = LRED
    dark = fig & (L < np.where(skin, 55, np.where(hair, 45, 90)))
    want[dark] = BLACK
    ys, xs = np.nonzero(want >= 0)
    x0, x1, y0, y1 = xs.min() & ~1, xs.max() + 1, ys.min(), ys.max() + 1
    expand = (x1 - x0) > 192; sw = 48 if expand else 24; px = sw // 12
    cols = min(8, -(-(x1 - x0) // sw)); rows = -(-(y1 - y0) // 21)
    out = np.where(bg, BG_INK, BG_PAPER)
    for r in range(rows):
        for q in range(cols):
            sx, sy = x0 + q * sw, y0 + r * 21
            blk = want[sy:sy + 21, sx:sx + sw]
            own = [c for c in blk.ravel() if c >= 0 and c not in (BLACK, LRED)]
            own = max(set(own), key=own.count) if own else ORANGE
            for yy in range(sy, min(sy + 21, 200)):
                for k in range(12):
                    a, b = sx + k * px, min(sx + (k + 1) * px, 320)
                    if a >= 320: break
                    w = want[yy, a:b]; w = w[w >= 0]
                    if len(w) * 2 < (b - a): continue                  # mostly outside Rick: transparent
                    c = int(np.bincount(w).argmax())
                    if c not in (BLACK, LRED, own):                    # nearest of what this sprite has
                        c = min((BLACK, LRED, own), key=lambda z: np.abs(PAL[z].astype(int) - PAL[c]).sum())
                    out[yy, a:b] = c
    return out, (x0, y0, cols, rows, expand)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    frames = list(SHOTS[n]); extract(frames)
    cls = classes(frames)
    bg, hole = backdrop(frames, cls)
    pics, over = [], []
    for i, c in zip(frames, cls):
        fig, black, parts = figure(i, c)
        img, grid = sprite_only(fig, parts, bg); figcell = np.zeros(1)
        rgb = PAL[img]
        pics.append(rgb)
        o = rgb.copy()
        if grid:
            x0, y0, cols, rows, ex = grid; sw = 48 if ex else 24
            for r in range(rows):
                for q in range(cols):
                    cv2.rectangle(o, (x0 + q * sw, y0 + r * 21), (x0 + (q + 1) * sw - 1, y0 + (r + 1) * 21 - 1), (255, 0, 255), 1)
            print(f"frame {i}: sprite grid {cols} x {rows} ({'X-expanded' if ex else 'unexpanded'}) at ({x0},{y0}), "
                  f"{cols} sprites per line, {cols * rows} sprite shapes; {figcell.sum()} figure cells")
        over.append(o)
    up = lambda im: cv2.resize(im, (im.shape[1] * 3, im.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(OUT, f"mock{n}.png"), up(np.vstack([np.hstack(pics[1:4:2]), np.hstack(over[1:4:2])]))[..., ::-1])
    np.save(os.path.join(OUT, f"mock{n}.npy"), np.array(pics))
    print("->", os.path.join(OUT, f"mock{n}.png"))


if __name__ == "__main__":
    main()

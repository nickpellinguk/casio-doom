"""Contrast-stretched tone with a moderate hatching band.
  tone: |rgb| linear lightness, averaged per region (region abstraction's segments) so patches are coherent.
  stretch: logistic curve around the median, width w. Narrow w pushes most regions to solid black/white;
           only regions left in the middle get hatched (50% chequer, knight's pattern or its inverse only).
  detail: XDoG face/feature marks inside smooth regions, as in regions_abstract.
Grid over w shows the hatched fraction for each stretch."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, regions_abstract as RA, render as RN
from xdog_metric import run
W, H = 95, 63

def pattern(level, x, y):
    """Only the allowed fills: white, knight's pattern (20%, dots a knight's move apart), 50% chequer,
    inverse knight's (80%), black."""
    if level == 0: return np.zeros_like(x, bool)
    if level == 1: return (x + 2 * y) % 5 == 0
    if level == 2: return (x + y) % 2 == 0
    if level == 3: return (x + 2 * y) % 5 != 0
    return np.ones_like(x, bool)

BUDGET = 0.05            # automatic conversion: at most 5% of pixels may be 50% chequer, no knight's

def hatch(rgb, w=0.04, centre_q=0.5, want=False, budget=BUDGET):
    _, seg, smooth = RA.abstract(rgb, want=True)
    up = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    grey = G.norm(G.mag_lin(up)); g = cv2.resize(grey, (W, H), interpolation=cv2.INTER_AREA)
    tone = np.zeros_like(g)
    for r in np.unique(seg): m = seg == r; tone[m] = g[m].mean()
    c = np.quantile(tone, centre_q)
    s = 1 / (1 + np.exp(-(tone - c) / w))                              # stretched lightness 0..1
    level = np.where(s < 0.5, 4, 0)                                    # nearest solid: black or white
    yy, xx = np.mgrid[0:H, 0:W]; out = np.zeros((H, W), bool)
    for lv in range(5): m = level == lv; out[m] = pattern(lv, xx[m], yy[m])
    detail = run(cv2.bilateralFilter((grey * 255).astype(np.uint8), 9, 25, 5).astype(np.float32) / 255)
    light = level == 0; dark = level == 4
    out[smooth & light & detail] = True
    out[smooth & dark & ~detail] = False
    # chequer goes where it buys the most: per region, the drop in decoder loss (synth.py) from
    # solid -> chequer, per pixel spent; greedy until the pixel budget is used
    import synth as SY
    target = SY.decode(cv2.resize(grey, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32))
    base = SY.loss(out, target); chq = (xx + yy) % 2 == 0; gains = []
    for r in np.unique(seg):
        m = seg == r; n = int(m.sum())
        if n < 4 or abs(s[m][0] - 0.5) > 0.35: continue
        trial = out.copy(); trial[m] = chq[m]
        gains.append(((base - SY.loss(trial, target)) / n, r, n))
    used = 0
    for g, r, n in sorted(gains, reverse=True):
        if g <= 0 or used + n > budget * W * H: continue
        m = seg == r; out[m] = chq[m]; level[m] = 2; used += n
    hatched = (level == 2).mean()
    return (out, hatched) if want else out

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    S = 3
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    tiles = [(src, "colour 95x63")]
    for w in (0.06, 0.04, 0.025):
        b, hf = hatch(rgb, w, want=True)
        tiles.append((cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR),
                      f"stretch w={w}  chequer {hf:.1%}"))
    lab = [cv2.putText(cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)), n, (4, 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA) for t, n in tiles]
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(lab[:2]), np.hstack(lab[2:])]))

"""Smoothing x local-contrast grid: |rgb| linear grey -> n bilateral passes -> CLAHE(clip) -> XDoG, scored by v1.compare.
Sheet: colour source at 95x63, then the grid (rows = smoothing passes, cols = CLAHE clip), each labelled with its score."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, retina as R, v1 as V
from xdog_metric import run
PASSES, CLIPS = (0, 2, 4, 8), (0, 1.5, 3, 6)

def prepare(up, passes, clip):
    g = (G.norm(G.mag_lin(up)) * 255).astype(np.uint8)          # stretched to 0..1, as in greys.py
    for _ in range(passes): g = cv2.bilateralFilter(g, 9, 25, 5)
    if clip: g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(g)
    return g.astype(np.float32) / 255

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    up = cv2.resize(C.crop_aspect(rgb), (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    pl = R.lms_from_photo(rgb); pv, pr = V.v1(pl), R.responses(pl)
    S = 3; tw, th = R.W * S, R.H * S
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (R.W, R.H), interpolation=cv2.INTER_AREA), (tw, th), interpolation=cv2.INTER_NEAREST)
    rows, res = [], []
    for p in PASSES:
        tiles = [src if p == 0 else np.full_like(src, 255)]
        for c in CLIPS:
            b = run(prepare(up, p, c)); t = V.compare(b, pv, pr)[0]; res.append((t, p, c))
            img = cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            tiles.append(img)
        labelled = []
        for i, t in enumerate(tiles):
            t = cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            lab = "colour 95x63" if i == 0 and p == 0 else ("" if i == 0 else f"bilat x{p}  clahe {CLIPS[i-1]}  d={[r[0] for r in res if r[1]==p and r[2]==CLIPS[i-1]][0]:.1f}")
            cv2.putText(t, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA); labelled.append(t)
        rows.append(np.hstack(labelled))
    cv2.imwrite(sys.argv[2], np.vstack(rows))
    for t, p, c in sorted(res)[:5]: print(f"d={t:.1f}  bilateral x{p}  clahe {c}")

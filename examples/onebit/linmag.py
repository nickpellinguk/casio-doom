"""Gamma-correct to linear light, take |RGB|, then compare output encodings, all through the same XDoG."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, variants as V, greys as G
from xdog_metric import run, big

def m(x): return np.sqrt((G.lin(x) ** 2).sum(2) / 3)
VARIANTS = [("|rgb| on encoded (no gamma fix)", G.mag),
            ("linear |rgb|, left linear", m),
            ("linear |rgb|, sRGB re-encoded", lambda x: G.enc(m(x))),
            ("linear |rgb|, as CIE L*", lambda x: np.where(m(x) > 0.008856, 1.16 * np.cbrt(m(x)) - 0.16, 9.033 * m(x)))]

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    up = cv2.resize(C.crop_aspect(rgb), (V.W * V.UP, V.H * V.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    tiles = []
    for name, fn in VARIANTS:
        g = np.clip(np.asarray(fn(up), np.float32), 0, 1)
        gt = cv2.resize((g * 255).astype(np.uint8), (380, 252), interpolation=cv2.INTER_AREA)
        t = np.hstack([gt, cv2.resize(big(run(g)), (380, 252), interpolation=cv2.INTER_NEAREST)])
        t = cv2.copyMakeBorder(t, 24, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(t, name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA); tiles.append(t)
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))

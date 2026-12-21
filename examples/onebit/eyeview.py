"""What the eye model 'sees': the same retina + V1 readouts for the colour photo and for each 1-bit image.
Columns: image | midget ON-OFF (fine light/dark) | red-green midget | parasol (coarse) | V1 contours
(hue = orientation, brightness = normalised energy)."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import retina as R, v1 as V, convert as C, greys as G
from xdog_metric import run

def grey(x, s=None):
    s = s or np.percentile(np.abs(x), 99.5) + 1e-6
    return cv2.cvtColor((np.clip(0.5 + 0.5 * x / s, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

def readouts(lms, scales):
    c = R.cones(lms); L, M = c[..., 0], c[..., 1]; lum = (L + M) / 2
    mid = R.blur(lum, 0.6) - R.blur(lum, 3.6); rg = R.blur(L - M, 0.6) - R.blur(L - M, 3.6)
    par = R.blur(lum, 2.4) - R.blur(lum, 10.0)
    e = V.v1(lms)[:V.NORI * len(V.LAMBDAS)].reshape(len(V.LAMBDAS), V.NORI, *lum.shape).sum(0)  # achromatic, all scales
    ori = e.argmax(0); mag = e.max(0)
    hsv = np.stack([(ori * 180 // V.NORI).astype(np.uint8), np.full_like(ori, 200, np.uint8),
                    (np.clip(mag / scales[3], 0, 1) * 255).astype(np.uint8)], 2)
    return [mid, rg, par, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)], [np.percentile(np.abs(mid), 99.5), np.percentile(np.abs(rg), 99.5),
                                                                  np.percentile(np.abs(par), 99.5), np.percentile(mag, 99.5)]

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    up = cv2.resize(C.crop_aspect(rgb), (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    _, sc = readouts(R.lms_from_photo(rgb), [1, 1, 1, 1e9])          # photo sets the display scales for every row
    ref = cv2.resize(G.hk(up), (R.W, R.H), interpolation=cv2.INTER_AREA)
    rows = [("colour photo", None), ("|rgb| linear", run(G.mag_lin(up).astype(np.float32))),
            ("threshold L**", ref < ref.mean()), ("luma 601", run(G.luma601(up).astype(np.float32)))]
    out = []
    for name, b in rows:
        lms = R.lms_from_photo(rgb) if b is None else R.lms_from_display(b)
        img = cv2.cvtColor((up * 255).astype(np.uint8), cv2.COLOR_RGB2BGR) if b is None else \
            cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        maps, _ = readouts(lms, sc)
        tiles = [img, grey(maps[0], sc[0]), grey(maps[1], sc[1]), grey(maps[2], sc[2]), maps[3]]
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]),
                               22, 4, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(r, name + "  |  midget light/dark  |  midget red-green  |  parasol coarse  |  V1 contours (hue = angle)",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(r)
    cv2.imwrite(sys.argv[2], np.vstack(out))

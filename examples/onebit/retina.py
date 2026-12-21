"""Retina model for comparing a 95x63 1-bit display image with its source photo.

Both images are put through the same early-vision pipeline and compared as ganglion-cell spike counts:
  1. Scene: photo as linear sRGB; 1-bit image as a grey LCD (white 0.80, black 0.06 linear reflectance).
     Viewing assumption: 95 px span ~7.5 deg (a 40 mm screen at ~30 cm), so 1 px ~4.7 arcmin; modelled at 4x
     (1.2 arcmin per sample, about foveal cone spacing).
  2. Optics: Gaussian point-spread, sigma 0.8 arcmin.
  3. Cones: linear RGB -> XYZ -> LMS (Hunt-Pointer-Estevez), then von Kries + Naka-Rushton adaptation
     to the local mean (horizontal-cell feedback), r = I / (I + local mean).
  4. Bipolar/ganglion channels, ON and OFF (half-wave rectified):
       midget achromatic  centre 0.6', surround 3.6'   (fine detail)
       midget L-M         centre 0.6', surround 3.6'   (red-green, single-opponent)
       parasol            centre 2.4', surround 10'    (coarse luminance, with contrast gain control)
       small bistratified S-(L+M) centre 6'           (blue-yellow)
  5. Spikes: rate = rmax * x^2 / (x^2 + c50^2), counted over a 200 ms glance (deterministic expected counts).
  6. Comparison: per cell, d' = |n1 - n2| / sqrt((n1 + n2)/2 + 1) (Poisson discriminability), pooled over
     cells by Minkowski sum with beta 4 (probability summation). Output: a per-location map and one number.
Lower distance = the 1-bit image drives the retina more like the photo does. Parameters are textbook ballparks
(Rodieck, Croner & Kaplan 1995, Shapley & Enroth-Cugell 1984), not fitted."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G
W, H, UP = 95, 63, 4
ARC = 1.2                                  # arcmin per sample
M_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
M_LMS = np.array([[0.4002, 0.7076, -0.0808], [-0.2263, 1.1653, 0.0457], [0, 0, 0.9182]])
CHANNELS = [  # name, centre, surround (arcmin), rmax (spikes/s), c50, weight
    ("midget lum", 0.6, 3.6, 120, 0.15, 1.0),
    ("midget L-M", 0.6, 3.6, 100, 0.06, 1.0),
    ("parasol", 2.4, 10.0, 200, 0.08, 1.0),
    ("bistrat S", 6.0, 18.0, 60, 0.10, 0.5)]
T = 0.2

def blur(x, arcmin): return cv2.GaussianBlur(x, (0, 0), max(arcmin / ARC, 0.3))

def lms_from_photo(rgb):
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return (G.lin(up) @ M_XYZ.T @ M_LMS.T).astype(np.float32)

def lms_from_display(binary, white=0.80, black=0.06):
    y = np.where(binary, black, white).astype(np.float32)
    y = cv2.resize(y, (W * UP, H * UP), interpolation=cv2.INTER_NEAREST)
    grey = np.stack([y, y, y], 2)                              # neutral grey LCD
    return (grey @ M_XYZ.T @ M_LMS.T).astype(np.float32)

def cones(lms):
    lms = np.stack([blur(lms[..., c], 0.8) for c in range(3)], 2)
    mean = np.stack([blur(lms[..., c], 30.0) for c in range(3)], 2)   # local adaptation pool
    return lms / (lms + mean + 1e-4)

def responses(lms):
    c = cones(lms); L, M, S = c[..., 0], c[..., 1], c[..., 2]
    lum = (L + M) / 2
    sig = {"midget lum": lum, "midget L-M": L - M, "parasol": lum, "bistrat S": S - lum}
    out = {}
    for name, cen, sur, rmax, c50, w in CHANNELS:
        s = sig[name]
        if name == "bistrat S": x = blur(s, cen)
        else: x = blur(s, cen) - blur(s, sur)
        if name == "parasol":                                      # contrast gain control
            x = x / (0.05 + np.sqrt(blur(x * x, 15.0)))
            x = x * 0.08
        for pol, xx in (("ON", np.maximum(x, 0)), ("OFF", np.maximum(-x, 0))):
            out[(name, pol)] = T * rmax * xx ** 2 / (xx ** 2 + c50 ** 2)
    return out

def compare(binary, photo_resp, beta=4.0):
    r = responses(lms_from_display(binary)); total = 0.0; maps = {}
    for k, n1 in photo_resp.items():
        n2 = r[k]; d = np.abs(n1 - n2) / np.sqrt((n1 + n2) / 2 + 1)
        w = [c[5] for c in CHANNELS if c[0] == k[0]][0]
        maps[k] = d; total += w * (d ** beta).sum()
    dmap = sum(m ** beta for m in maps.values()) ** (1 / beta)
    return total ** (1 / beta), dmap, maps

if __name__ == "__main__":
    import linmag as LM
    from xdog_metric import run
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    pr = responses(lms_from_photo(rgb))
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rows = [(n, run(G.norm(np.asarray(f(up), np.float32)) if n != "luma 601" else f(up).astype(np.float32))) for n, f in G.METHODS]
    ref = cv2.resize(G.hk(up), (W, H), interpolation=cv2.INTER_AREA)
    rows += [("linear |rgb|, left linear", run(np.clip(LM.VARIANTS[1][1](up), 0, 1).astype(np.float32))),
             ("threshold L** at mean", ref < ref.mean()), ("all white", np.zeros((H, W), bool)),
             ("all black", np.ones((H, W), bool))]
    res = sorted([(compare(b, pr)[0], n, b) for n, b in rows])
    print(f"{'method':32s} retina distance (lower = closer)")
    for d, n, _ in res: print(f"{n:32s} {d:8.2f}")
    if len(sys.argv) > 2:                                       # maps for best, threshold, worst real method
        pick = [res[0], [r for r in res if r[1].startswith("threshold")][0], [r for r in res if r[1] == "luma 601"][0]]
        tiles = []
        for d, n, b in pick:
            _, dm, _ = compare(b, pr)
            m = cv2.applyColorMap((np.clip(dm / np.percentile(dm, 99.5), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            img = cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * UP, H * UP), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            t = np.hstack([img, m]); t = cv2.copyMakeBorder(t, 22, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(t, f"{n}  d={d:.1f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA); tiles.append(t)
        cv2.imwrite(sys.argv[2], np.vstack(tiles))

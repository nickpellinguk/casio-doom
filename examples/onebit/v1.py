"""V1 stage on top of retina.py: compares images by oriented contour structure rather than raw ganglion firing.

  1. Input: the retina's centre-surround (ON minus OFF) signals, achromatic midget + red-green midget.
  2. Simple cells: even and odd Gabor pairs, 8 orientations x 3 scales (wavelength ~5, 10, 19 arcmin).
  3. Complex cells: phase-invariant energy sqrt(even^2 + odd^2). A thin dark line (even-symmetric) and a
     light/dark step (odd-symmetric) at the same place and orientation give the same energy - the property
     that lets a line drawing stand for a photo edge.
  4. Divisive normalisation (Heeger 1992): each response divided by pooled local energy across orientations
     and nearby space, so a full-contrast 1-bit line and a soft photo edge are compared by *presence*, not strength.
  5. Contour integration: each orientation channel is smoothed along its own orientation (association field),
     so collinear fragments reinforce and isolated specks fade.
  6. Distance: Minkowski (beta 4) of the normalised-response difference, plus a map.
Combined score = V1 distance and the retina's coarse (parasol + colour) distance, so tone masses still count."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import retina as R
NORI, LAMBDAS = 8, (4.0, 8.0, 16.0)          # samples (1.2 arcmin each)
BANK = []
for lam in LAMBDAS:
    for i in range(NORI):
        th = np.pi * i / NORI; s = 0.56 * lam; k = int(3 * s) | 1
        ev = cv2.getGaborKernel((2 * k + 1, 2 * k + 1), s, th, lam, 1.0, 0, cv2.CV_32F); ev -= ev.mean()
        od = cv2.getGaborKernel((2 * k + 1, 2 * k + 1), s, th, lam, 1.0, np.pi / 2, cv2.CV_32F)
        ln = int(4 * lam) | 1; line = np.zeros((ln, ln), np.float32); line[ln // 2, :] = 1   # along-orientation kernel
        M = cv2.getRotationMatrix2D((ln / 2 - 0.5, ln / 2 - 0.5), np.degrees(th) + 90, 1)
        assoc = cv2.warpAffine(line, M, (ln, ln)); assoc = cv2.GaussianBlur(assoc, (0, 0), 0.7); assoc /= assoc.sum()
        BANK.append((lam, i, ev / np.abs(ev).sum(), od / np.abs(od).sum(), assoc))

def drive(lms):
    c = R.cones(lms); L, M = c[..., 0], c[..., 1]; lum = (L + M) / 2
    return [R.blur(lum, 0.6) - R.blur(lum, 3.6), R.blur(L - M, 0.6) - R.blur(L - M, 3.6)]

def v1(lms):
    out = []
    for ch, x in enumerate(drive(lms)):
        for lam in LAMBDAS:
            E = []
            for l2, i, ev, od, assoc in BANK:
                if l2 != lam: continue
                e = np.sqrt(cv2.filter2D(x, -1, ev) ** 2 + cv2.filter2D(x, -1, od) ** 2)
                E.append(cv2.filter2D(e, -1, assoc))
            E = np.stack(E); pool = cv2.GaussianBlur(E.sum(0), (0, 0), lam) / NORI
            sig = 0.02 if ch == 0 else 0.01
            out.append(E / (sig + pool))           # normalised, ~1 where structure is present
    return np.concatenate(out)

def compare(binary, photo_v1, photo_ret, beta=4.0, wret=0.5):
    d = np.abs(v1(R.lms_from_display(binary)) - photo_v1)
    dmap = ((d ** beta).sum(0)) ** (1 / beta)
    dv = float((d ** beta).sum() ** (1 / beta))
    r = R.responses(R.lms_from_display(binary)); dr = 0.0
    for k, n1 in photo_ret.items():
        if k[0] in ("parasol", "midget L-M", "bistrat S"):
            n2 = r[k]; dr += ((np.abs(n1 - n2) / np.sqrt((n1 + n2) / 2 + 1)) ** beta).sum()
    dr = dr ** (1 / beta)
    return dv + wret * dr, dv, dr, dmap

if __name__ == "__main__":
    import greys as G, convert as C, linmag as LM, lena_target as T
    from xdog_metric import run
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    pl = R.lms_from_photo(rgb); pv, pr = v1(pl), R.responses(pl)
    up = cv2.resize(C.crop_aspect(rgb), (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rows = [(n, run(G.norm(np.asarray(f(up), np.float32)) if n != "luma 601" else f(up).astype(np.float32))) for n, f in G.METHODS]
    ref = cv2.resize(G.hk(up), (R.W, R.H), interpolation=cv2.INTER_AREA)
    rows += [("threshold L** at mean", ref < ref.mean()), ("hand target", T.target()),
             ("all white", np.zeros((R.H, R.W), bool)), ("all black", np.ones((R.H, R.W), bool))]
    res = sorted([(compare(b, pv, pr), n, b) for n, b in rows], key=lambda r: r[0][0])
    print(f"{'method':26s} total   V1   retina(coarse)")
    for (t, dv, dr, _), n, _ in res: print(f"{n:26s} {t:6.1f} {dv:6.1f} {dr:6.1f}")
    if len(sys.argv) > 2:
        names = ["|rgb| linear", "threshold L** at mean", "luma 601"]
        tiles = []
        for n in dict.fromkeys(names):
            (t, dv, dr, dm), _, b = [r for r in res if r[1] == n][0]
            m = cv2.applyColorMap((np.clip(dm / np.percentile(dm, 99.5), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            img = cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (R.W, R.H), interpolation=cv2.INTER_AREA),
                             (R.W * R.UP, R.H * R.UP), interpolation=cv2.INTER_NEAREST)       # original colour at 95x63
            tt = cv2.copyMakeBorder(np.hstack([src, img, m]), 22, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(tt, f"{n}  total={t:.1f}  V1={dv:.1f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA); tiles.append(tt)
        cv2.imwrite(sys.argv[2], np.vstack(tiles))

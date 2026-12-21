"""Analysis-by-synthesis: start from the region abstraction and flip pixels to make what a simple cortical decoder
recovers from the 1-bit image match what it recovers from the photo.

Decoder (at Casio resolution, so it is cheap enough to search):
  contours - phase-invariant oriented energy (even/odd Gabor pairs, 8 orientations, wavelengths 3 and 6 px),
             divisively normalised; a 1-px line and a soft photo edge give the same answer.
  tone     - lightness blurred at sigma 1.5 px (what the coarse channel reports).
Loss = contour mismatch + TONE_W * tone mismatch + SPECK_W * isolated pixels. Greedy pixel flips near boundaries."""
import sys, time, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, regions_abstract as RA
W, H = 95, 63
TONE_W, SPECK_W = 0.6, 0.02
BANK = []
for lam in (3.0, 6.0):
    for i in range(8):
        th = np.pi * i / 8; s = 0.5 * lam; k = int(2.5 * s) + 1
        ev = cv2.getGaborKernel((2 * k + 1, 2 * k + 1), s, th, lam, 1, 0, cv2.CV_32F); ev -= ev.mean()
        od = cv2.getGaborKernel((2 * k + 1, 2 * k + 1), s, th, lam, 1, np.pi / 2, cv2.CV_32F)
        BANK.append((ev / np.abs(ev).sum(), od / np.abs(od).sum()))

def decode(lum):
    E = np.stack([np.sqrt(cv2.filter2D(lum, -1, e) ** 2 + cv2.filter2D(lum, -1, o) ** 2) for e, o in BANK])
    E = E / (0.03 + cv2.GaussianBlur(E.mean(0), (0, 0), 3.0))
    return E, cv2.GaussianBlur(lum, (0, 0), 1.5)

def loss(b, target):
    E, T = decode(np.where(b, 0.0, 1.0).astype(np.float32)); Et, Tt = target
    nb = cv2.blur(b.astype(np.float32), (3, 3)) * 9
    speck = ((b & (nb <= 1.5)) | (~b & (nb >= 7.5))).sum()
    return float(((E - Et) ** 2).mean() + TONE_W * ((T - Tt) ** 2).mean() + SPECK_W * speck / (W * H))

def synth(rgb, start, sweeps=6, log=True):
    up = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lum = cv2.resize(G.norm(G.mag_lin(up)), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    target = decode(lum); b = start.copy(); cur = loss(b, target); t0 = time.time()
    for s in range(sweeps):
        edge = cv2.dilate(b.astype(np.uint8), np.ones((3, 3))) != cv2.erode(b.astype(np.uint8), np.ones((3, 3)))
        ys, xs = np.nonzero(edge); flips = 0
        for y, x in zip(ys, xs):
            b[y, x] = ~b[y, x]; new = loss(b, target)
            if new < cur: cur = new; flips += 1
            else: b[y, x] = ~b[y, x]
        if log: print(f"sweep {s}: {len(ys)} candidates, {flips} flips, loss {cur:.4f}, {time.time()-t0:.0f}s")
        if flips == 0: break
    return b

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    start = RA.abstract(rgb); out = synth(rgb, start)
    S = 4
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    bw = lambda b: cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    diff = bw(start); ch = start != out; dv = cv2.resize(ch.astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST).astype(bool)
    diff[dv & out.repeat(S, 0).repeat(S, 1)] = (0, 0, 220); diff[dv & ~out.repeat(S, 0).repeat(S, 1)] = (0, 200, 0)
    tiles = [(src, "colour 95x63"), (bw(start), "start: region abstraction"), (bw(out), "after synthesis"), (diff, "flips: red = inked, green = cleared")]
    lab = [cv2.putText(cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)), n, (4, 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA) for t, n in tiles]
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(lab[:2]), np.hstack(lab[2:])]))

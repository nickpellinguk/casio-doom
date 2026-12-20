"""Coherent Line Drawing (Kang, Lee & Chui, NPAR 2007), implemented from the paper's equations:
  ETF  - edge tangent flow: start from tangents perpendicular to the normalised gradient, then iteratively
         smooth with  t'(x) = sum_y phi(x,y) t(y) ws wm wd  (radius r, magnitude weight
         wm = (1 + tanh(eta (g(y) - g(x)))) / 2, direction weight wd = |t(x).t(y)|, phi = sign(t(x).t(y))).
  FDoG - at each point of the flow curve through x (arc length +-3 sigma_m), take the 1-D DoG across the flow
         (f = G_sc - rho G_ss, ss = 1.6 sc), then Gaussian-weight along the curve (sigma_m).
  threshold - black where H < 0 and 1 + tanh(H) < tau.
  iteration - I <- min(I, lines), recompute FDoG (the paper's iterative FDoG).
Runs on the photo at its own resolution; the result is the line drawing the later stages reduce to 95x63."""
import sys, cv2, numpy as np

def etf(g, r=5, iters=3, eta=1.0):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.hypot(gx, gy); mag /= mag.max() + 1e-9
    tx, ty = -gy, gx; n = np.hypot(tx, ty) + 1e-9; tx, ty = tx / n, ty / n
    h, w = g.shape; P = r
    for _ in range(iters):
        Tx = np.pad(tx, P, mode="edge"); Ty = np.pad(ty, P, mode="edge"); M = np.pad(mag, P, mode="edge")
        ax = np.zeros_like(tx); ay = np.zeros_like(ty)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r: continue
                sx = Tx[P + dy:P + dy + h, P + dx:P + dx + w]; sy = Ty[P + dy:P + dy + h, P + dx:P + dx + w]
                sm = M[P + dy:P + dy + h, P + dx:P + dx + w]
                dot = tx * sx + ty * sy
                wgt = np.sign(dot) * np.abs(dot) * (1 + np.tanh(eta * (sm - mag))) / 2
                ax += wgt * sx; ay += wgt * sy
        n = np.hypot(ax, ay) + 1e-9; tx, ty = ax / n, ay / n
    return tx, ty

def fdog(I, tx, ty, sc=1.0, sm=3.0, rho=0.99):
    h, w = I.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ss = 1.6 * sc; T = int(np.ceil(3 * ss))
    # 1-D DoG across the flow (gradient direction = (ty, -tx) rotated tangent)
    gxn, gyn = ty, -tx
    F = np.zeros_like(I)
    for t in range(-T, T + 1):
        f = np.exp(-t * t / (2 * sc * sc)) / (np.sqrt(2 * np.pi) * sc) - rho * np.exp(-t * t / (2 * ss * ss)) / (np.sqrt(2 * np.pi) * ss)
        F += f * cv2.remap(I, xx + t * gxn, yy + t * gyn, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # integrate along the flow curve with Gaussian weights
    S = int(np.ceil(3 * sm)); H = F.copy(); wsum = np.ones_like(I)
    for sgn in (1, -1):
        x, y = xx.copy(), yy.copy(); dxp, dyp = None, None
        for s in range(1, S + 1):
            ix = np.clip(np.round(x).astype(int), 0, w - 1); iy = np.clip(np.round(y).astype(int), 0, h - 1)
            vx, vy = tx[iy, ix], ty[iy, ix]
            if dxp is not None:                                   # keep heading consistent
                flip = vx * dxp + vy * dyp < 0; vx = np.where(flip, -vx, vx); vy = np.where(flip, -vy, vy)
            else: vx, vy = sgn * vx, sgn * vy
            x = x + vx; y = y + vy; dxp, dyp = vx, vy
            g = np.exp(-s * s / (2 * sm * sm))
            H += g * cv2.remap(F, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); wsum += g
    return H / wsum

def cld(g, tau=0.5, iters=3, sc=1.0, sm=3.0, rho=0.99):
    """g: grey in 0..255 float32. Returns bool ink mask (True = black line)."""
    tx, ty = etf(g / 255.0)
    I = g.copy(); line = np.zeros(g.shape, bool)
    for _ in range(iters):
        H = fdog(I, tx, ty, sc, sm, rho)
        line = (H < 0) & (1 + np.tanh(H) < tau)
        I = np.minimum(g, np.where(line, 0, 255).astype(np.float32))
    return line

if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import convert as C, greys as G
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    c = C.crop_aspect(rgb).astype(np.float32) / 255
    tiles = []
    for name, g in (("luma", G.luma601(c)), ("|rgb| linear", G.norm(G.mag_lin(c)))):
        g = (np.asarray(g, np.float32) * 255)
        for it in (1, 3):
            L = cld(g, iters=it)
            t = cv2.cvtColor(np.where(L, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(t, f"CLD on {name}, {it} FDoG iteration(s)", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(t)
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))

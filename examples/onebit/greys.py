"""Colour-to-grey methods, each fed through the same XDoG, on one photo.
Simplified re-implementations from the papers' descriptions, not the authors' code."""
import sys, cv2, numpy as np
from scipy.sparse import diags, vstack, csr_matrix
from scipy.sparse.linalg import lsqr
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, variants as V
from xdog_metric import run, big

def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def enc(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, 1) ** (1 / 2.4) - 0.055)
def norm(g): g = g - g.min(); return (g / max(g.max(), 1e-6)).astype(np.float32)
def lab(x): return cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2LAB)   # L 0..100

def luma601(x): return x @ [0.299, 0.587, 0.114]
def luminance(x): return enc(lin(x) @ [0.2126, 0.7152, 0.0722])
def lstar(x): return lab(x)[..., 0] / 100
def hsp(x): return np.sqrt((x ** 2) @ [0.299, 0.587, 0.114])
def mag(x): return np.sqrt((x ** 2).sum(2) / 3)
def mag_lin(x): return enc(np.sqrt((lin(x) ** 2).sum(2) / 3))

def hk(x):
    """Helmholtz-Kohlrausch: Fairchild-Pirrotta style L** = L* + (2.5 - 0.025 L*)(0.116|sin((h-90)/2)| + 0.085) C*."""
    L, a, b = np.moveaxis(lab(x), 2, 0); Cc = np.hypot(a, b); h = np.degrees(np.arctan2(b, a))
    return norm(L + (2.5 - 0.025 * L) * (0.116 * np.abs(np.sin(np.radians((h - 90) / 2))) + 0.085) * Cc)

def decolorize(x, eff=0.5):
    """Grundland-Dodgson flavour: luminance plus chroma projected on its dominant (PCA) axis, sign matched to luminance."""
    L, a, b = np.moveaxis(lab(x), 2, 0); ab = np.stack([a.ravel(), b.ravel()], 1)
    v = np.linalg.eigh(np.cov(ab.T))[1][:, -1]; p = (ab @ v).reshape(L.shape)
    if np.corrcoef(p.ravel(), L.ravel())[0, 1] < 0: p = -p
    return norm(L + eff * p)

def color2gray(x, alpha=10.0, theta=np.radians(45)):
    """Gooch et al. with an 8-neighbour (not all-pairs) target-difference field, solved by least squares."""
    L, a, b = np.moveaxis(lab(x), 2, 0); h, w = L.shape; n = h * w; idx = np.arange(n).reshape(h, w)
    v = np.array([np.cos(theta), np.sin(theta)]); rows, d = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ys, ye, xs, xe = 0, h - dy, max(0, -dx), w - max(0, dx)
        i = idx[ys:ye, xs:xe].ravel(); j = idx[ys + dy:ye + dy, xs + dx:xe + dx].ravel()
        dL = L.ravel()[i] - L.ravel()[j]; dA = a.ravel()[i] - a.ravel()[j]; dB = b.ravel()[i] - b.ravel()[j]
        dc = np.hypot(dA, dB); cr = alpha * np.tanh(dc / alpha)
        s = np.sign(dA * v[0] + dB * v[1])
        d.append(np.where(np.abs(dL) > cr, dL, s * cr))
        m = len(i); rows.append(csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[i, j])), (m, n)))
    A = vstack(rows + [diags(np.full(n, 0.05))]); rhs = np.concatenate(d + [0.05 * L.ravel()])
    return norm(lsqr(A, rhs, atol=1e-4, btol=1e-4, iter_lim=400)[0].reshape(h, w))

def cpd(x, sigma=0.02):
    """Lu-Xu-Jia real-time CPD: grey = wr r + wg g + wb b, weights on a 0.1 grid summing to 1, chosen to maximise the
    bimodal contrast-preserving energy on random pixel pairs."""
    rng = np.random.default_rng(0); f = x.reshape(-1, 3)
    i = rng.integers(0, len(f), 20000); j = rng.integers(0, len(f), 20000)
    lab_f = lab(x).reshape(-1, 3); delta = np.linalg.norm(lab_f[i] - lab_f[j], axis=1) / 100
    best, bw = -np.inf, None
    for wr in range(11):
        for wg in range(11 - wr):
            wv = np.array([wr, wg, 10 - wr - wg]) / 10; g = (f[i] - f[j]) @ wv
            e = np.log(np.exp(-(g - delta) ** 2 / (2 * sigma ** 2)) + np.exp(-(g + delta) ** 2 / (2 * sigma ** 2)) + 1e-300).sum()
            if e > best: best, bw = e, wv
    return x @ bw

def apparent(x):
    """Smith et al. flavour: H-K global mapping, then restore local colour contrast lost in the mapping (one-level unsharp)."""
    g = hk(x); Lr = lab(x)[..., 0] / 100
    Cc = np.hypot(*np.moveaxis(lab(x)[..., 1:], 2, 0)) / 100
    target = Lr + 0.5 * Cc                                       # crude colour-contrast-aware reference
    det = lambda im: im - cv2.GaussianBlur(im.astype(np.float32), (0, 0), 4)
    k = np.clip(np.abs(det(target)) / (np.abs(det(g)) + 1e-3), 1, 3)
    return norm(g + (k - 1) * det(g))

METHODS = [("luma 601", luma601), ("luminance Y", luminance), ("CIE L*", lstar), ("HSP", hsp),
           ("|rgb| encoded", mag), ("|rgb| linear", mag_lin), ("H-K L**", hk), ("Decolorize*", decolorize),
           ("Color2Gray*", color2gray), ("CPD (Lu-Xu-Jia)*", cpd), ("Apparent grey*", apparent)]

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    up = cv2.resize(C.crop_aspect(rgb), (V.W * V.UP, V.H * V.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    tiles = []
    for name, fn in METHODS:
        g = norm(np.asarray(fn(up), np.float32)) if name != "luma 601" else np.asarray(fn(up), np.float32)
        gt = cv2.resize((g * 255).astype(np.uint8), (285, 189), interpolation=cv2.INTER_AREA)
        t = np.hstack([gt, cv2.resize(big(run(g)), (285, 189), interpolation=cv2.INTER_NEAREST)])
        t = cv2.copyMakeBorder(t, 22, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(t, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA); tiles.append(t)
    tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, 12, 3)]
    cv2.imwrite(sys.argv[2], np.vstack(rows))

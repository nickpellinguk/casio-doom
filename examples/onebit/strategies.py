"""Three conversion strategies plus a picking sheet, so a differentiator can be fitted to human choices.
  A line       - CLD coverage + dark untextured masses (cld_reduce.convert, tuned on Lena)
  B silhouette - big shapes by coarse tone (solid black/white), CLD lines kept only where the photo is untextured
  C flat       - colour regions (k-means in Lab on a smoothed photo), dark clusters solid, region borders as 1-px lines
Sheets: for each photo, colour at 95x63 then A, B, C. Answer with the letter per photo number, or R to reject."""
import sys, os, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, cld as CL, cld_reduce as R
W, H = 95, 63

def comps(b, n, conn=8):
    k, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=conn)
    return np.isin(lab, [i for i in range(1, k) if st[i, cv2.CC_STAT_AREA] >= n])

def grey_full(rgb):
    c = C.crop_aspect(rgb).astype(np.float32) / 255
    return np.asarray(G.norm(G.mag_lin(c)), np.float32) * 255

def line(rgb): return R.convert(rgb)

def silhouette(rgb):
    g = grey_full(rgb)
    s = cv2.GaussianBlur(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.uint8)
    t, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = s < t
    m = comps(m, 10); m = ~comps(~m, 10)                                   # masses, no islands or pinholes
    flat = cv2.GaussianBlur(R.texture(g), (0, 0), 1.0) < 0.075
    lines = R.cells(CL.cld(g, iters=3), R.COVER) & flat
    return m | comps(lines, 4)

def flat(rgb, k=5):
    c = C.crop_aspect(rgb)
    up = cv2.resize(c, (W * 4, H * 4), interpolation=cv2.INTER_AREA)
    up = cv2.pyrMeanShiftFiltering(cv2.cvtColor(up, cv2.COLOR_RGB2BGR), 8, 24)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    _, lbl, cen = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(H * 4, W * 4)
    # mode per Casio pixel
    blocks = lbl.reshape(H, 4, W, 4).transpose(0, 2, 1, 3).reshape(H, W, 16)
    L = np.apply_along_axis(lambda v: np.bincount(v, minlength=k).argmax(), 2, blocks)
    L = cv2.medianBlur(L.astype(np.uint8), 3)
    dark = cen[:, 0] < np.sort(cen[:, 0])[1] + 1 if cen[:, 0].min() < 90 else np.zeros(k, bool)   # darkest cluster(s) only if truly dark
    dark &= cen[:, 0] < 90
    out = dark[L]
    border = np.zeros((H, W), bool)
    border[:, 1:] |= L[:, 1:] != L[:, :-1]; border[1:, :] |= L[1:, :] != L[:-1, :]
    border &= ~out
    return comps(out, 6) | comps(border, 4)

STRATS = [("A", line), ("B", silhouette), ("C", flat)]

def tile(img, label, S=2):
    t = cv2.copyMakeBorder(img, 18, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA); return t

if __name__ == "__main__":
    src, out, step, count, per = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), 12
    os.makedirs(out, exist_ok=True); names = sorted(os.listdir(src))[::step][:count]; S = 2; rows = []
    with open(os.path.join(out, "index.csv"), "w") as idx:
        idx.write("num,file\n")
        for i, n in enumerate(names, 1):
            idx.write(f"{i},{n}\n")
            rgb = cv2.cvtColor(cv2.imread(os.path.join(src, n)), cv2.COLOR_BGR2RGB)
            col = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
            ts = [tile(col, f"#{i}")]
            for k, f in STRATS:
                b = f(rgb); np.save(os.path.join(out, f"{i:03d}{k}.npy"), b)
                ts.append(tile(cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR), f"{i}{k}"))
            rows.append(cv2.copyMakeBorder(np.hstack(ts), 0, 0, 0, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    pairs = [np.hstack(rows[k:k + 2]) if k + 1 < len(rows) else np.hstack([rows[k], np.full_like(rows[k], 255)]) for k in range(0, len(rows), 2)]
    for s in range(0, len(pairs), per // 2):
        cv2.imwrite(os.path.join(out, f"pick-{s // (per // 2) + 1}.png"), np.vstack(pairs[s:s + per // 2]))

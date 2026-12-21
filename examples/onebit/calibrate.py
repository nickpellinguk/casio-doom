import sys, pickle, numpy as np, cv2, itertools
sys.path.insert(0, 'examples/onebit'); import judge as J, convert as C
res = pickle.load(open('out/openimages/judged/res.pkl', 'rb'))
keep = [r for r in res if not r[2]][:40]; rej = [r for r in res if r[2]][:40]
LK = "0000000101011111000101010001100110100001"
LR = "0010011000110010010001001001000011001001"
lab = {r[0]: int(c) for r, c in zip(keep, LK)} | {r[0]: int(c) for r, c in zip(rej, LR)}

def feats(path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    b, m, _ = J.measure(rgb)
    tr = (b[:, 1:] != b[:, :-1]).mean() + (b[1:] != b[:-1]).mean()          # busy: colour changes per pixel
    big = cv2.resize(C.crop_aspect(rgb), (J.W * J.UP, J.H * J.UP), interpolation=cv2.INTER_AREA)
    sh = cv2.warpAffine(big, np.float32([[1, 0, 1], [0, 1, 1]]), (J.W * J.UP, J.H * J.UP), borderMode=cv2.BORDER_REPLICATE)
    unst2 = (J.xdog_image(sh) != b).mean() / max(tr / 2, 0.01)             # changes per boundary pixel
    n, labm, st, _ = cv2.connectedComponentsWithStats((~b).astype(np.uint8), connectivity=4)
    wparts = (st[1:, cv2.CC_STAT_AREA] <= 3).sum() / (J.W * J.H) * 1000      # white specks per 1000
    return dict(m, busy=tr, unst2=unst2, wspk=wparts)

F = {p: feats(p) for p in lab}
keys = list(next(iter(F.values())))
X = np.array([[F[p][k] for k in keys] for p in lab]); y = np.array([lab[p] for p in lab])
print("features:", keys)
for i, k in enumerate(keys):
    print(f"{k:9s} good {np.median(X[y==1,i]):.3f}  bad {np.median(X[y==0,i]):.3f}")
# best rule: up to 2 upper limits (feature <= t), searched exhaustively
best = []
for ks in itertools.combinations(range(len(keys)), 2):
    for t1 in np.unique(X[:, ks[0]]):
        for t2 in np.unique(X[:, ks[1]]):
            pred = (X[:, ks[0]] <= t1) & (X[:, ks[1]] <= t2)
            acc = (pred == y).mean(); best.append((acc, keys[ks[0]], t1, keys[ks[1]], t2, pred.sum()))
best.sort(key=lambda r: -r[0])
for b in best[:8]: print(b)
pickle.dump((F, lab, keys), open('out/openimages/judged/fit.pkl', 'wb'))

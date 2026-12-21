"""Accept/reject for the CLD converter, judged on its own 95x63 output.
busy = share of pixels whose 7x7 neighbourhood has a black/white transition density above 0.6 (a noise field);
Lena scores 0.25 with her hair included. Photos are sorted by busy and shown as a strip so the cut-off can be set by eye."""
import sys, os, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, cld_reduce as R
W, H = 95, 63
LIMIT = 0.30

def busy(b):
    b = b.astype(np.float32); t = np.zeros_like(b)
    t[:, 1:] += np.abs(b[:, 1:] - b[:, :-1]); t[1:, :] += np.abs(b[1:, :] - b[:-1, :])
    return float((cv2.blur(t, (7, 7)) > 0.6).mean())

def accept(b, limit=LIMIT): return busy(b) <= limit

if __name__ == "__main__":
    src, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
    res = []
    for n in sorted(os.listdir(src))[::step]:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(src, n)), cv2.COLOR_BGR2RGB); b = R.convert(rgb)
        res.append((busy(b), n, rgb, b))
    res.sort(key=lambda r: r[0])
    with open(os.path.join(out, "busy.csv"), "w") as f:
        f.write("busy,file\n"); [f.write(f"{s:.3f},{n}\n") for s, n, _, _ in res]
    S = 2; tiles = []
    for s, n, rgb, b in res:
        col = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
        bw = cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        t = cv2.copyMakeBorder(np.hstack([col, bw]), 18, 3, 3, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255) if s <= LIMIT else (200, 200, 255))
        cv2.putText(t, f"busy {s:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA); tiles.append(t)
    cols = 3; tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    for j in range(0, len(rows), 8): cv2.imwrite(os.path.join(out, f"busy-{j // 8 + 1}.png"), np.vstack(rows[j:j + 8]))
    acc = os.path.join(out, "accepted"); os.makedirs(acc, exist_ok=True)
    for sc, n, _, b in res:
        if sc <= LIMIT: cv2.imwrite(os.path.join(acc, os.path.splitext(n)[0] + ".png"), np.where(b, 0, 255).astype(np.uint8))
    print(f"{len(res)} photos, {sum(s <= LIMIT for s, *_ in res)} accepted at busy <= {LIMIT}")

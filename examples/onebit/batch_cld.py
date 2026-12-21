"""Run the CLD converter (cld_reduce.convert) over a folder of photos.
Writes each 95x63 result as PNG and a contact sheet of colour-vs-1-bit pairs for every Nth image."""
import sys, os, time, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, cld_reduce as R
W, H = 95, 63

def pair(rgb, b, S=2):
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    bw = cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(np.hstack([src, np.full((H * S, 3, 3), 255, np.uint8), bw]), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(160, 160, 160))

if __name__ == "__main__":
    src, out, every, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(out, exist_ok=True); names = sorted(os.listdir(src))[:limit]; tiles = []; t0 = time.time()
    for i, n in enumerate(names):
        rgb = cv2.cvtColor(cv2.imread(os.path.join(src, n)), cv2.COLOR_BGR2RGB); b = R.convert(rgb)
        cv2.imwrite(os.path.join(out, os.path.splitext(n)[0] + ".png"), np.where(b, 0, 255).astype(np.uint8))
        if i % every == 0: tiles.append(pair(rgb, b))
    print(f"{len(names)} images, {time.time() - t0:.0f}s")
    cols = 4; tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    cv2.imwrite(os.path.join(out, "sheet.png"), np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]))

"""XDoG on luma vs on the RGB magnitude sqrt(r^2+g^2+b^2)/sqrt(3), side by side with the source."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, variants as V

def run(y):
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9).astype(np.float32) / 255
    return C.despeckle(V.pool(V.xdog(flat), 0.35))

def big(b): return cv2.resize(np.where(b, 0, 255).astype(np.uint8), (570, 378), interpolation=cv2.INTER_NEAREST)

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    up = cv2.resize(C.crop_aspect(rgb), (V.W * V.UP, V.H * V.UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mag = np.sqrt((up ** 2).sum(axis=2) / 3)
    src = cv2.cvtColor(cv2.resize(C.crop_aspect(rgb), (570, 378), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    row = np.hstack([src, big(run(V.prep(rgb))), big(run(mag))])
    cv2.imwrite(sys.argv[2], cv2.copyMakeBorder(row, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=128))

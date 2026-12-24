"""The Lena 2.0 search over Open Images: download, trim flat borders, score breadth (lena2.py), streaming.

Photos are fetched from the public Open Images bucket at 640 px (rotation from the CSV applied) and kept in IMG_DIR,
so later stages (converter tests) can reuse them; photos already there are not fetched again. Each is trimmed of
flat borders (white frames, vignettes and letterboxing would add easy smooth tiles), then scored with fixed tile
cuts so every score is comparable. Rows go to OUT_CSV as they finish; a rerun skips photos already scored.

usage: python3 examples/onebit/lena2_search.py VAL_CSV IDS_TXT IMG_DIR OUT_CSV [--workers N]
"""
import argparse, csv, os, sys, threading, urllib.request, concurrent.futures as cf
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lena2 as L

URL = "https://open-images-dataset.s3.amazonaws.com/{subset}/{id}.jpg"
CUTS = (np.array([0.0259, 0.0824]), np.array([0.0112, 0.0349]))   # lena2's terciles over the first 4,517 images
FLAT = 4.0                                                      # an edge row/column this flat (grey std) is border


def trim(im):
    """Strip edge rows and columns with almost no detail. None if that leaves under half the photo."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows, cols = g.std(axis=1) > FLAT, g.std(axis=0) > FLAT
    if not rows.any() or not cols.any(): return None
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    out = im[r0:r1, c0:c1]
    return out if out.shape[0] * out.shape[1] >= 0.5 * g.size else None


def fetch(row, img_dir):
    p = os.path.join(img_dir, row["ImageID"] + ".jpg")
    if os.path.exists(p): return cv2.imread(p)
    d = urllib.request.urlopen(URL.format(subset=row["Subset"], id=row["ImageID"]), timeout=60).read()
    im = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
    rot = row.get("Rotation")
    if rot and float(rot): im = np.ascontiguousarray(np.rot90(im, -int(float(rot)) // 90))
    s = 640 / max(im.shape[:2])
    if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return im


def grey(im):
    s = (L.AREA / (im.shape[0] * im.shape[1])) ** 0.5
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)


def work(row, img_dir):
    try:
        im = fetch(row, img_dir)
        if im is None: return row["ImageID"], None
        t = trim(im)
        if t is None: return row["ImageID"], "border"
        return row["ImageID"], L.score(grey(t), CUTS)
    except Exception as e:
        return row["ImageID"], f"error {e.__class__.__name__}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("val"); ap.add_argument("ids"); ap.add_argument("img"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    want = set(open(a.ids).read().split())
    rows = [r for r in csv.DictReader(open(a.val)) if r["ImageID"] in want]
    done = {r["ImageID"] for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
    todo = [r for r in rows if r["ImageID"] not in done]
    os.makedirs(a.img, exist_ok=True)
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline=""); w = csv.writer(f); lock = threading.Lock()
    if new: w.writerow(["ImageID", "score", "balance", "mixed", "range", "bm", "note"])
    cv2.setNumThreads(1)
    print(f"{len(rows)} photos, {len(done)} already scored, {len(todo)} to go", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, (iid, s) in enumerate(ex.map(lambda r: work(r, a.img), todo), 1):
            with lock:
                if isinstance(s, tuple):
                    sc, b, m, r = s
                    w.writerow([iid, f"{sc:.4f}", f"{b:.3f}", f"{m:.3f}", f"{r:.3f}", f"{(b * m) ** 0.5:.4f}", ""])
                else:
                    w.writerow([iid, "", "", "", "", "", s or "unreadable"])
                if k % 500 == 0: f.flush(); print(k, "done", flush=True)
    f.close()

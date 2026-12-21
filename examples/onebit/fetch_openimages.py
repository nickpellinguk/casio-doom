import csv, os, sys, urllib.request, concurrent.futures as cf
import cv2, numpy as np
# usage (run in out/openimages): python3 fetch_openimages.py [count] [dir] [credits]
# Every Nth row of the validation CSV (deterministic); rows already in img/ are skipped, so later runs add new photos.
COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
DIR = sys.argv[2] if len(sys.argv) > 2 else "img"
CREDITS = sys.argv[3] if len(sys.argv) > 3 else "credits.csv"
rows = list(csv.DictReader(open("val.csv")))
have = {os.path.splitext(n)[0] for n in os.listdir("img")} if os.path.isdir("img") and DIR != "img" else set()
pool = [r for r in rows if r["ImageID"] not in have]
pick = pool[::len(pool) // COUNT][:COUNT]
os.makedirs(DIR, exist_ok=True)
def get(r):
    p = f"{DIR}/{r['ImageID']}.jpg"
    if os.path.exists(p): return 1
    try:
        d = urllib.request.urlopen(f"https://open-images-dataset.s3.amazonaws.com/validation/{r['ImageID']}.jpg", timeout=60).read()
        im = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
        rot = r["Rotation"]
        if rot and float(rot): im = np.rot90(im, -int(float(rot)) // 90)
        s = 640 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 92]); return 1
    except Exception as e: print(r["ImageID"], e); return 0
with cf.ThreadPoolExecutor(16) as ex: n = sum(ex.map(get, pick))
with open(CREDITS, "w") as f:
    w = csv.writer(f); w.writerow(["ImageID", "License", "Author", "OriginalLandingURL"])
    for r in pick: w.writerow([r["ImageID"], r["License"], r["Author"], r["OriginalLandingURL"]])
print(n, "images")

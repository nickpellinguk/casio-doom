"""Build the 1-bit corpus from a whole Open Images split, in parallel, streaming (photos are not kept).

Each worker: download the photo from the public Open Images S3 bucket -> apply EXIF-style rotation from the CSV ->
resize to 640 px -> cld_reduce.convert (the Lena-tuned converter) -> reject.busy score -> if busy <= reject.LIMIT,
write the 95x63 PNG. Resumable: photos already listed in scores.csv are skipped on a rerun.

usage:
  python3 examples/onebit/build_corpus.py SPLIT_CSV OUT_DIR [--workers N] [--limit N] [--keep-photos]
outputs in OUT_DIR:
  accepted/<ImageID>.png   corpus images (95x63, black = 0)
  scores.csv               ImageID,busy,accepted   (every photo tried; failed downloads have busy = -1)
  credits.csv              ImageID,License,Author,OriginalLandingURL   (accepted photos only, CC BY 2.0 attribution)
  labels.csv               ImageID,LabelName,DisplayName,Source,Confidence   (with --labels; accepted photos only,
                           positive labels only: human-verified Confidence 1, machine labels at >= --min-conf)

image-level labels (optional, Open Images 2018_04 files, streamed so the 1-3 GB train files are fine):
  --labels FILE [FILE ...]  e.g. validation-annotations-human-imagelabels.csv validation-annotations-machine-imagelabels.csv
  --classes FILE            class-descriptions.csv (LabelName -> readable name)
  --labels-only             skip downloading; just (re)build labels.csv for photos already accepted in OUT_DIR
"""
import argparse, csv, os, sys, time, urllib.request, multiprocessing as mp
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

URL = "https://open-images-dataset.s3.amazonaws.com/{subset}/{id}.jpg"
OUT = KEEP = None

def init(out, keep):
    global OUT, KEEP, R, J
    OUT, KEEP = out, keep
    cv2.setNumThreads(1)                                  # one core per worker
    import cld_reduce as R_, reject as J_
    R, J = R_, J_

def work(row):
    iid = row["ImageID"]
    try:
        data = urllib.request.urlopen(URL.format(subset=row.get("Subset") or "train", id=iid), timeout=60).read()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        rot = row.get("Rotation")
        if rot and rot != "nan" and float(rot): im = np.ascontiguousarray(np.rot90(im, -int(float(rot)) // 90))
        s = 640 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if KEEP: cv2.imwrite(os.path.join(OUT, "photos", iid + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b = R.convert(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); sc = J.busy(b); ok = sc <= J.LIMIT
        if ok: cv2.imwrite(os.path.join(OUT, "accepted", iid + ".png"), np.where(b, 0, 255).astype(np.uint8))
        return row, sc, ok
    except Exception as e:
        return row, -1.0, False

def attach_labels(out, files, classes, min_conf):
    """Stream the label files, keep positive labels for accepted photos, write labels.csv (rebuilt from scratch)."""
    acc = set()
    with open(os.path.join(out, "scores.csv")) as f:
        acc = {r["ImageID"] for r in csv.DictReader(f) if r["accepted"] == "1"}
    names = {}
    if classes:
        with open(classes, newline="", encoding="utf-8") as f:
            names = {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2}
    n, imgs = 0, set()
    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo); w.writerow(["ImageID", "LabelName", "DisplayName", "Source", "Confidence"])
        for path in files:
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["ImageID"] not in acc: continue
                    c = float(r["Confidence"])
                    if c <= 0 or (r["Source"] == "machine" and c < min_conf): continue
                    w.writerow([r["ImageID"], r["LabelName"], names.get(r["LabelName"], ""), r["Source"], r["Confidence"]])
                    n += 1; imgs.add(r["ImageID"])
    print(f"labels: {n} labels on {len(imgs)} of {len(acc)} accepted images", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--keep-photos", action="store_true")
    ap.add_argument("--labels", nargs="*", default=[]); ap.add_argument("--classes")
    ap.add_argument("--min-conf", type=float, default=0.7); ap.add_argument("--labels-only", action="store_true")
    a = ap.parse_args()
    if a.labels_only:
        attach_labels(a.out, a.labels, a.classes, a.min_conf); return
    os.makedirs(os.path.join(a.out, "accepted"), exist_ok=True)
    if a.keep_photos: os.makedirs(os.path.join(a.out, "photos"), exist_ok=True)
    sp, cp = os.path.join(a.out, "scores.csv"), os.path.join(a.out, "credits.csv")
    done = set()
    if os.path.exists(sp):
        with open(sp) as f: done = {r["ImageID"] for r in csv.DictReader(f)}
    rows = [r for r in csv.DictReader(open(a.csv)) if r["ImageID"] not in done]
    if a.limit: rows = rows[:a.limit]
    print(f"{len(done)} already done, {len(rows)} to do, {a.workers} workers", flush=True)
    new_s, new_c = not os.path.exists(sp), not os.path.exists(cp)
    with open(sp, "a", newline="") as fs, open(cp, "a", newline="") as fc, \
         mp.Pool(a.workers, init, (a.out, a.keep_photos)) as pool:
        ws, wc = csv.writer(fs), csv.writer(fc)
        if new_s: ws.writerow(["ImageID", "busy", "accepted"])
        if new_c: wc.writerow(["ImageID", "License", "Author", "OriginalLandingURL"])
        t0, n, acc, fail = time.time(), 0, 0, 0
        for row, sc, ok in pool.imap_unordered(work, rows, chunksize=4):
            ws.writerow([row["ImageID"], f"{sc:.3f}", int(ok)]); n += 1; acc += ok; fail += sc < 0
            if ok: wc.writerow([row["ImageID"], row.get("License", ""), row.get("Author", ""), row.get("OriginalLandingURL", "")])
            if n % 200 == 0:
                fs.flush(); fc.flush(); r = n / (time.time() - t0)
                print(f"{n}/{len(rows)}  accepted {acc}  failed {fail}  {r:.1f}/s  eta {(len(rows) - n) / r / 3600:.1f} h", flush=True)
    print(f"done: {n} tried, {acc} accepted, {fail} failed", flush=True)
    if a.labels: attach_labels(a.out, a.labels, a.classes, a.min_conf)

if __name__ == "__main__":
    main()

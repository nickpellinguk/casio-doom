"""XDoG conversion plus a verdict: is this photo's detail coarse enough to make a good 95x63 1-bit image?

Measures (all deterministic, on the XDoG result unless said):
    ink       fraction of black pixels                      too little or too much: nothing to see / a blot
    speckle   share of ink in blobs of 1-3 pixels           noise, not drawing
    fine      share of the photo's edge energy finer than the 95x63 grid can hold (measured at 4x)
    unstable  pixels that change when the photo shifts by a quarter pixel   detail sitting on the grid's limit
    parts     separate ink blobs per 1,000 pixels           fragmentation
    wspk      white specks (1-3 pixel holes in the ink) per 1,000 pixels: how texture noise shows up in XDoG
A photo is kept when every measure is inside its limit; the verdict names the measures that fail. The limits were
fitted to 80 Open Images photos labelled by eye (fine and wspk separate them best; the rest are wide guards).

    python3 examples/onebit/judge.py            -> onebit-judged.png (test photos, sorted best first)
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C
import variants as V

W, H, UP = C.W, C.H, C.UP
LIMITS = dict(ink=(0.02, 0.97), speckle=(0, 0.06), fine=(0, 0.837), unstable=(0, 0.25), parts=(0, 12), wspk=(0, 8.5))


def xdog_image(big):
    y = C.luma(big)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9).astype(np.float32) / 255
    return C.despeckle(V.pool(V.xdog(flat), 0.35))


def measure(rgb):
    crop = C.crop_aspect(rgb)
    big = cv2.resize(crop, (W * UP, H * UP), interpolation=cv2.INTER_AREA)
    b = xdog_image(big)
    m = {"ink": b.mean()}
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    m["speckle"] = areas[areas <= 3].sum() / max(areas.sum(), 1)
    m["parts"] = len(areas) / (W * H) * 1000
    n, _, st, _ = cv2.connectedComponentsWithStats((~b).astype(np.uint8), connectivity=4)
    m["wspk"] = (st[1:, cv2.CC_STAT_AREA] <= 3).sum() / (W * H) * 1000
    # fine: gradient energy of the 4x luma that a blur to the 95x63 grid removes
    y = C.luma(big).astype(np.float32)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    yb = cv2.GaussianBlur(y, (0, 0), UP * 0.6)
    bx, by = cv2.Sobel(yb, cv2.CV_32F, 1, 0), cv2.Sobel(yb, cv2.CV_32F, 0, 1)
    m["fine"] = 1 - float((bx ** 2 + by ** 2).sum() / max((gx ** 2 + gy ** 2).sum(), 1e-6))
    # unstable: shift the source by a quarter output pixel (one 4x pixel) and convert again
    sh = cv2.warpAffine(big, np.float32([[1, 0, 1], [0, 1, 1]]), (W * UP, H * UP), borderMode=cv2.BORDER_REPLICATE)
    m["unstable"] = float((xdog_image(sh) != b).mean() / max(b.mean(), 0.02))
    fails = [k for k, (lo, hi) in LIMITS.items() if not lo <= m[k] <= hi]
    return b, m, fails


if __name__ == "__main__":
    import skimage.data as d
    from PIL import Image, ImageDraw
    names = ["astronaut", "chelsea", "coffee", "rocket", "camera", "coins", "clock", "moon", "page", "cat",
             "brick", "immunohistochemistry", "hubble_deep_field", "retina"]
    res = []
    for n in names:
        im = getattr(d, n)()
        if im.ndim == 2: im = np.stack([im] * 3, -1)
        b, m, fails = measure(im)
        res.append((len(fails), m["unstable"], n, im, b, m, fails))
        print(f"{n:22s} {'KEEP' if not fails else 'reject: ' + ', '.join(fails):40s} " +
              " ".join(f"{k} {v:.2f}" for k, v in m.items()))
    res.sort(key=lambda r: (r[0], r[1]))
    S = 2; cw = W * S * 2 + 12; ch = H * S + 30
    sheet = Image.new("L", (cw * 2, ch * ((len(res) + 1) // 2)), 255); dr = ImageDraw.Draw(sheet)
    for i, (_, _, n, im, b, m, fails) in enumerate(res):
        x0, y0 = (i % 2) * cw, (i // 2) * ch
        g = cv2.resize(cv2.cvtColor(C.crop_aspect(im), cv2.COLOR_RGB2GRAY), (W * S, H * S), interpolation=cv2.INTER_AREA)
        sheet.paste(Image.fromarray(g), (x0 + 2, y0 + 2))
        sheet.paste(Image.fromarray(np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), S, 0), S, 1)), (x0 + W * S + 6, y0 + 2))
        dr.text((x0 + 2, y0 + H * S + 4), f"{n}: " + ("KEEP" if not fails else "REJECT " + ",".join(fails)), fill=0)
        dr.text((x0 + 2, y0 + H * S + 15), f"ink {m['ink']:.2f} spk {m['speckle']:.2f} fine {m['fine']:.2f} "
                f"unst {m['unstable']:.2f} parts {m['parts']:.0f}", fill=0)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onebit-judged.png")
    sheet.save(path); print(path)


def batch(src, out):
    """Judge every image in src: out/metrics.csv, and contact sheets of kept / rejected (photo | 1-bit)."""
    import csv, glob
    from PIL import Image, ImageDraw
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))
    os.makedirs(out, exist_ok=True); res = []
    with open(os.path.join(out, "metrics.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["file", "verdict"] + list(LIMITS))
        for p in files:
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            b, m, fails = measure(rgb)
            res.append((p, rgb, b, m, fails))
            w.writerow([os.path.basename(p), "keep" if not fails else "reject:" + "+".join(fails)] + [f"{m[k]:.3f}" for k in LIMITS])
    return res


def sheet(items, path, cols=4, S=2):
    from PIL import Image, ImageDraw
    cw, ch = W * S * 2 + 10, H * S + 16
    im = Image.new("L", (cw * cols, ch * ((len(items) + cols - 1) // cols)), 255); dr = ImageDraw.Draw(im)
    for i, (p, rgb, b, m, fails) in enumerate(items):
        x0, y0 = (i % cols) * cw, (i // cols) * ch
        g = cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2GRAY), (W * S, H * S), interpolation=cv2.INTER_AREA)
        im.paste(Image.fromarray(g), (x0 + 2, y0 + 2))
        im.paste(Image.fromarray(np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), S, 0), S, 1)), (x0 + W * S + 4, y0 + 2))
        dr.text((x0 + 2, y0 + H * S + 3), f"{i:02d} " + ("keep" if not fails else ",".join(fails)) + f"  u{m['unstable']:.2f} p{m['parts']:.0f} i{m['ink']:.2f}", fill=0)
    im.save(path)

"""Turn gameplay footage into 95x63 1-bit edge frames.

Crops off the HUD and the centred weapon, finds edges with Canny at twice the
target size, thins them and pools them 2x2 down to 95x63.
"""
import subprocess, sys
import numpy as np, cv2

W, H = 95, 63
# Source crop (256x144 video): rows above the weapon tip, 3:2 aspect.
CROP = (50, 0, 157, 104)          # x, y, w, h

def frames(path, start, dur, fps):
    x, y, w, h = CROP
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
           "-vf", f"fps={fps},crop={w}:{h}:{x}:{y},scale={2*W}:{2*H}:flags=lanczos",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 2 * H, 2 * W)

def edges(g, lo=40, hi=90, blur=1.2, prev=None, keep=0.0):
    g = g.astype(np.float32)
    # Lift the dark scenes: normalise each frame's contrast.
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    g = cv2.GaussianBlur(g, (0, 0), blur).astype(np.uint8)
    e = cv2.Canny(g, lo, hi, L2gradient=True) > 0
    p = e.reshape(H, 2, W, 2).sum(axis=(1, 3)) >= 1
    return p

def sheet(imgs, cols, scale=3):
    while len(imgs) % cols: imgs.append(np.zeros_like(imgs[0]))
    rows = [np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)]
    a = np.vstack(rows)
    a = np.where(a, 0, 255).astype(np.uint8)
    return cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    fr = frames(src, 0, 133, 0.1)
    pad = lambda b: np.pad(b, 1, constant_values=False)
    imgs = []
    for f in fr:
        for lo, hi in ((30, 70), (50, 120), (80, 180)):
            imgs.append(pad(edges(f, lo, hi)))
    cv2.imwrite(out, sheet(imgs, 6))

def clip(src, start, dur, fps=10, lo=35, hi=90):
    """Edge frames for a clip, with flicker removed: an edge pixel survives
    only if a neighbouring frame has an edge within one pixel of it."""
    raw = [edges(f, lo, hi) for f in frames(src, start, dur, fps)]
    k = np.ones((3, 3), np.uint8)
    dil = [cv2.dilate(e.astype(np.uint8), k) > 0 for e in raw]
    out = []
    for i, e in enumerate(raw):
        near = np.zeros_like(e)
        if i: near |= dil[i - 1]
        if i + 1 < len(raw): near |= dil[i + 1]
        e = e & near
        e[H // 2 - 1:H // 2 + 2, W // 2 - 1:W // 2 + 2] = False   # crosshair
        out.append(e)
    return out

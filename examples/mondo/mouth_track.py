"""Mondo Casio: trace a mouth saying "Casio" from video, for mouth.py.

MediaPipe's face landmarker only says roughly where the mouth is; the outlines are traced from the pixels:
 - each frame is steadied (a similarity transform onto the first frame's eye corners and nose) and cut out at 4x
   the screen's resolution, framed so the whole take's mouth fits the 96 x 64 screen;
 - every pixel is classed: skin, lip (nearer the lips' hue than the skin's: pink
   against yellower, the angle in Lab a*b*; not brightness, which the stubble confuses; the lower lip ends at
   the sharpest change from lip hue to skin hue, column by column), the opening (inside the
   inner lip line, or dark just outside it), teeth (bright, pale pixels in the opening) and tongue (lit, red
   pixels in the opening that aren't teeth: brighter than TONGUE x the skin round the mouth, and redder than it, in
   the lower part of the opening, in patches of at least TONGUE_MIN screen px and
   4 px tall: thin strips are the inside of the lower lip);
 - the classes are averaged with the neighbouring frames (1 2 1) and blurred a little to calm them;
 - the edges of lips, opening, teeth and tongue are traced and lightly simplified (0.6 screen px).
Writes examples/mondo/mouth.npz: pts (all outline points, in screen px), plen (points per outline), pcount
(outlines per frame), fps. The video stays out of the repository.

needs: pip install mediapipe (and on Linux libegl1), and the face_landmarker.task model from
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
usage: python3 examples/mondo/mouth_track.py video.mp4 face_landmarker.task [first last]
       (first, last: the take's frames; default: the take with the widest opening)"""
import os, sys, numpy as np, cv2

OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
ANCHOR = [33, 263, 1, 168]                  # eye corners, nose tip, between the eyes: they don't move with the mouth
K = 4                                       # tracing resolution, x the screen's
W, H = 96 * K, 64 * K
TEETH_V, TEETH_S = 140, 85                  # HSV: teeth are brighter than this and less saturated
CHROMA_BLUR = 3                             # (tracing px) so stubble doesn't break up the lip's edge
SEARCH = (6, 12)                            # (tracing px) where to look for the lower lip's edge
DARK = 0.6                                  # the opening: darker than this x the skin round the mouth
TONGUE = 0.55                               # the tongue: lighter than this x the skin round the mouth
TONGUE_MIN = 40                             # screen px: smaller patches are gums or glints, not tongue
EPS = 0.6                                   # outline simplification, screen px


def video(path):
    v = cv2.VideoCapture(path); fr = []
    ok, f = v.read()
    while ok: fr.append(f); ok, f = v.read()
    return fr, v.get(cv2.CAP_PROP_FPS)


def landmarks(frames, fps, model):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    out = []
    for i, f in enumerate(frames):
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                                 int(i * 1000 / fps))
        out.append([(p.x * f.shape[1], p.y * f.shape[0]) for p in r.face_landmarks[0]])
    return np.array(out, np.float64)


def takes(lm, thresh=20):
    """(first, last) of each run of frames with the mouth open more than thresh px."""
    op = np.hypot(*(lm[:, 13] - lm[:, 14]).T) > thresh
    runs, start = [], None
    for i, o in enumerate(list(op) + [False]):
        if o and start is None: start = i
        if not o and start is not None:
            if i - start > 5: runs.append((start, i - 1))
            start = None
    return runs


def views(lm, a, b):
    """Per frame, the 2x3 transform from the video to the tracing image: steadied, then framed on the take."""
    ms = [np.vstack([cv2.estimateAffinePartial2D(f[ANCHOR].astype(np.float32), lm[0, ANCHOR].astype(np.float32))[0],
                     [0, 0, 1]]) for f in lm]
    pts = np.vstack([lm[i, OUTER] @ ms[i][:2, :2].T + ms[i][:2, 2] for i in range(a, b + 1)])
    x0, y0 = pts.min(0) - 25; x1, y1 = pts.max(0) + 25
    s = min((W - 8) / (x1 - x0), (H - 8) / (y1 - y0))
    fit = np.array([[s, 0, (W - s * (x1 - x0)) / 2 - s * x0], [0, s, (H - s * (y1 - y0)) / 2 - s * y0]])
    return [fit @ m for m in ms]


def below_lower_lip(sc, outer, inner):
    """Mask of what is below the lower lip's edge: in each column, the sharpest fall from lip hue to skin hue
    between the inner lip line (+SEARCH[0]) and MediaPipe's lower lip line (+SEARCH[1]), smoothed along the lip."""
    lo = np.vstack([outer[10:], outer[:1]]); lo = lo[np.argsort(lo[:, 0])]
    li = np.vstack([inner[10:], inner[:1]]); li = li[np.argsort(li[:, 0])]
    xs = np.arange(int(lo[0, 0]), int(lo[-1, 0]) + 1)
    if len(xs) < 3: return np.zeros(sc.shape, bool)
    y0 = np.interp(xs, lo[:, 0], lo[:, 1])
    g = np.diff(cv2.GaussianBlur(sc, (0, 0), 3), axis=0)                         # falls: lip above, skin below
    edge = np.empty(len(xs))
    for j, (x, y) in enumerate(zip(xs, y0)):
        a = int(max(np.interp(x, li[:, 0], li[:, 1]), y - 40)) + SEARCH[0]
        b = min(int(y) + SEARCH[1], sc.shape[0] - 2)
        if b <= a: edge[j] = y; continue
        edge[j] = a + np.argmin(g[a:b, x]) + 1
    from scipy.ndimage import median_filter
    edge = median_filter(edge, 15, mode="nearest")
    edge = np.convolve(np.pad(edge, 8, mode="edge"), np.ones(17) / 17, "valid")
    m = np.zeros(sc.shape, bool)
    for x, e in zip(xs, edge): m[int(round(e)):, x] = True
    return m


def classes(f, lm, m):
    """One-hot (skin, lip, opening, teeth, tongue) x H x W for one frame."""
    img = cv2.warpAffine(f, m, (W, H), flags=cv2.INTER_AREA)
    P = lambda idx: (lm[idx] @ m[:, :2].T + m[:, 2]).astype(np.int32)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1), cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    L, a = lab[..., 0], lab[..., 1]
    mo = np.zeros((H, W), np.uint8); cv2.fillPoly(mo, [P(OUTER)], 1)
    mi = np.zeros((H, W), np.uint8); cv2.fillPoly(mi, [P(INNER)], 1)
    band = cv2.dilate(mo, np.ones((25, 25)))
    ring = (cv2.dilate(mo, np.ones((41, 41))) > 0) & (band == 0)                   # skin round the mouth
    ab = cv2.GaussianBlur(lab[..., 1:], (0, 0), CHROMA_BLUR) - 128                 # colour only, not brightness
    hue = np.degrees(np.arctan2(ab[..., 1], ab[..., 0]))                          # pink (lips) .. yellower (skin)
    lipz = (mo > 0) & (cv2.dilate(mi, np.ones((9, 9))) == 0)
    skin_h, lip_h = np.median(hue[ring]), np.median(hue[lipz])
    hs = (hue - skin_h) / (lip_h - skin_h + 1e-3)                                  # 0 skin hue .. 1 lip hue
    skin, lipc = np.median(ab[ring], 0), np.median(ab[lipz], 0); d = lipc - skin
    sc = ((ab - skin) @ d) / (d @ d + 1e-3)                                      # 0 skin colour .. 1 lip colour
    lip = (sc > 0.5) & (band > 0)
    lip &= ~below_lower_lip(hs, P(OUTER), P(INNER))
    skin_a = np.median(ab[ring][:, 0]) + 128
    near = cv2.dilate(mi, np.ones((7, 7))) > 0
    teeth = (hsv[..., 2] > TEETH_V) & (hsv[..., 1] < TEETH_S) & near
    inside = (mi > 0) | (near & (L < DARK * np.median(L[ring]))) | teeth
    inside = cv2.morphologyEx(inside.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
    tongue = inside & ~teeth & (L > TONGUE * np.median(L[ring])) & (a > skin_a)
    pi = P(INNER); tongue[:int(pi[:, 1].min() + 0.25 * np.ptp(pi[:, 1])), :] = False      # not the upper gums
    t = cv2.morphologyEx(tongue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(t)
    tongue = np.isin(lb, [k for k in range(1, n) if st[k, 4] >= TONGUE_MIN * K * K and st[k, 3] >= 4 * K]) & inside & ~teeth
    return np.stack([~lip & ~inside, lip & ~inside, inside & ~teeth & ~tongue, inside & teeth,
                     tongue]).astype(np.float32)


def outlines(oh):
    """Calmed classes -> outlines (lists of screen-px points): lips' outer edge, opening, teeth, tongue."""
    oh = np.stack([cv2.GaussianBlur(c, (0, 0), 2.5) for c in oh])
    cl = cv2.medianBlur(oh.argmax(0).astype(np.uint8), 5)
    out = []
    for m in (cl >= 1, cl >= 2, cl == 3, cl == 4):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        out += [cv2.approxPolyDP(c, EPS * K, True)[:, 0] / K for c in cs if cv2.contourArea(c) >= 3 * K * K]
    return out


if __name__ == "__main__":
    frames, fps = video(sys.argv[1])
    lm = landmarks(frames, fps, sys.argv[2])
    if len(sys.argv) > 4: a, b = int(sys.argv[3]), int(sys.argv[4])
    else:
        rs = takes(lm); print("takes", rs)
        a, b = max(rs, key=lambda r: np.hypot(*(lm[r[0]:r[1] + 1, 13] - lm[r[0]:r[1] + 1, 14]).T).max())
        a, b = max(0, a - 4), min(len(lm) - 1, b + 4)          # a few closed frames either side
    ms = views(lm, a, b)
    oh = {i: classes(frames[i], lm[i], ms[i]) for i in range(max(a - 1, 0), min(b + 2, len(frames)))}
    res = [outlines((oh.get(i - 1, oh[i]) + 2 * oh[i] + oh.get(i + 1, oh[i])) / 4) for i in range(a, b + 1)]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mouth.npz")
    np.savez_compressed(out, pts=np.vstack([p for f in res for p in f]).astype(np.float32),
                        plen=np.array([len(p) for f in res for p in f], np.int32),
                        pcount=np.array([len(f) for f in res], np.int32), fps=fps)
    print(f"take {a}-{b}: {b - a + 1} frames at {fps:.0f} fps, {sum(len(p) for f in res for p in f)} points -> {out}")
    os._exit(0)                                                 # (MediaPipe's own shutdown can fail)

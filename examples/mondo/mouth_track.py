"""Mondo Casio: track the lips in a video of a mouth saying "Casio" (MediaPipe face landmarker), for mouth.py.

Each frame's 478 face landmarks; head movement taken out by a similarity transform per frame onto the first
frame's eye corners and nose; then, for the frames of one take, the 20 outer and 20 inner lip points, centred on
the mouth and scaled so the widest mouth in the take spans 1.0. Writes examples/mondo/mouth.npz (outer, inner:
frames x 20 x 2, and fps). The video itself stays out of the repository.

needs: pip install mediapipe, and the face_landmarker.task model from
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
usage: python3 examples/mondo/mouth_track.py video.mp4 face_landmarker.task [first last]
       (first, last: the take's frames; default: the take with the widest opening)"""
import os, sys, numpy as np, cv2

OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
ANCHOR = [33, 263, 1, 168]                  # eye corners, nose tip, between the eyes: they don't move with the mouth


def landmarks(video, model):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    v = cv2.VideoCapture(video); fps = v.get(cv2.CAP_PROP_FPS); out = []
    ok, f = v.read()
    while ok:
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                                 int(len(out) * 1000 / fps))
        out.append([(p.x * f.shape[1], p.y * f.shape[0]) for p in r.face_landmarks[0]])
        ok, f = v.read()
    return np.array(out, np.float64), fps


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


def steady(lm):
    """Each frame mapped onto frame 0 by the similarity transform that best fits the anchor points."""
    ref = lm[0, ANCHOR]; out = np.empty_like(lm)
    for i, f in enumerate(lm):
        m, _ = cv2.estimateAffinePartial2D(f[ANCHOR].astype(np.float32), ref.astype(np.float32))
        out[i] = f @ m[:, :2].T + m[:, 2]
    return out


if __name__ == "__main__":
    lm, fps = landmarks(sys.argv[1], sys.argv[2])
    lm = steady(lm)
    if len(sys.argv) > 4: a, b = int(sys.argv[3]), int(sys.argv[4])
    else:
        rs = takes(lm); print("takes", rs)
        a, b = max(rs, key=lambda r: np.hypot(*(lm[r[0]:r[1] + 1, 13] - lm[r[0]:r[1] + 1, 14]).T).max())
        a, b = max(0, a - 4), min(len(lm) - 1, b + 4)          # a few closed frames either side
    o, n = lm[a:b + 1, OUTER], lm[a:b + 1, INNER]
    c = o.reshape(-1, 2).mean(0); s = np.hypot(*(o[:, 0] - o[:, 10]).T).max()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mouth.npz")
    np.savez_compressed(out, outer=((o - c) / s).astype(np.float32), inner=((n - c) / s).astype(np.float32), fps=fps)
    print(f"take {a}-{b}: {b - a + 1} frames at {fps:.0f} fps -> {out}")
    os._exit(0)                                                 # (MediaPipe's own shutdown can fail)

#!/usr/bin/env python3
"""Face landmarks for drawing features where the picture has no contrast.

landmarks(frames) -> (n, 478, 2) array in frame pixels (NaN where unknown). MediaPipe's face
landmarker runs in video mode on each frame padded with a border (close-ups fill the frame);
frames it misses get the landmarks of the nearest detected frame carried by optical flow.
Needs out/models/face_landmarker.task (from storage.googleapis.com/mediapipe-models).

Feature polylines (MediaPipe face-mesh indices), the subject's right first:
"""
import os
import numpy as np, cv2

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "out", "models", "face_landmarker.task")
FEATURES = {
    "eye_r_upper": [33, 246, 161, 160, 159, 158, 157, 173, 133],
    "eye_r_lower": [33, 7, 163, 144, 145, 153, 154, 155, 133],
    "eye_l_upper": [263, 466, 388, 387, 386, 385, 384, 398, 362],
    "eye_l_lower": [263, 249, 390, 373, 374, 380, 381, 382, 362],
    "brow_r": [70, 63, 105, 66, 107],
    "brow_l": [300, 293, 334, 296, 336],
    "nose": [129, 64, 98, 97, 2, 326, 327, 294, 358],
    "mouth": [61, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 291],
    "dimple_r": [92, 186, 57],
    "dimple_l": [322, 410, 287],
}
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def head_box(mattes, frac=0.35, grow=0.25):
    """A fixed box around the head for a shot: the top `frac` of the union of the mattes' extent, grown."""
    u = np.any(np.asarray(mattes) > 0.5, axis=0); ys, xs = np.nonzero(u)
    y0 = ys.min(); h = (ys.max() - y0) * frac; top = u[y0:int(y0 + h) + 1]; xs = np.nonzero(top.any(0))[0]
    x0, x1 = xs.min(), xs.max(); g = grow * max(x1 - x0, h)
    H, W = u.shape
    return int(max(0, x0 - g)), int(max(0, y0 - g)), int(min(W, x1 + g)), int(min(H, y0 + h + g))


def landmarks(frames, pad=0.5, scale=2, box=None):
    """Face landmarks per frame (working px). With `box` (x0, y0, x1, y1), detect in that crop, enlarged so
    it is about 512 px across: small faces in wide shots need it."""
    if box is not None:
        x0, y0, x1, y1 = box; sc = max(2, int(round(512 / max(x1 - x0, y1 - y0))))
        L = landmarks(np.ascontiguousarray(np.asarray(frames)[:, y0:y1, x0:x1]), pad, sc)
        return L + np.array([x0, y0])
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    o = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), num_faces=1,
                                     running_mode=vision.RunningMode.VIDEO, min_face_detection_confidence=0.1,
                                     min_face_presence_confidence=0.1, min_tracking_confidence=0.1)
    det = vision.FaceLandmarker.create_from_options(o)
    n, h, w = frames.shape[:3]; P = int(pad * w * scale)
    out = np.full((n, 478, 2), np.nan)
    for t, f in enumerate(frames):
        big = cv2.resize(f, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        img = np.ascontiguousarray(cv2.copyMakeBorder(big, P, P, P, P, cv2.BORDER_REPLICATE))
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), t * 80)
        if r.face_landmarks:
            L = np.array([(p.x * img.shape[1] - P, p.y * img.shape[0] - P) for p in r.face_landmarks[0]]) / scale
            out[t] = L
    # carry landmarks into the frames the detector missed, by optical flow from the nearest known frame
    known = [t for t in range(n) if not np.isnan(out[t, 0, 0])]
    if not known: return out
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    for direction in (1, -1):
        rng = range(n) if direction == 1 else range(n - 1, -1, -1)
        prev = None
        for t in rng:
            if t in known: prev = t; continue
            if prev is None or not np.isnan(out[t, 0, 0]) and direction == -1: continue
            p0 = out[prev].astype(np.float32).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(grey[prev], grey[t], p0, None, winSize=(21, 21), maxLevel=3)
            if np.isnan(out[t, 0, 0]): out[t] = p1.reshape(-1, 2)
            prev = t
    return out


def draw(L, names, k=4, w=96, h=64):
    """1-pixel polylines at screen size (L in working pixels, k working pixels a screen pixel)."""
    m = np.zeros((h, w), np.uint8)
    for nme in names:
        q = np.round(L[FEATURES[nme]] / k * 16).astype(np.int32)
        cv2.polylines(m, [q], False, 1, 1, cv2.LINE_8, shift=4)
    return m.astype(bool)


def oval(L):
    return L[OVAL]


def eye_open(L, side="r"):
    up, lo = (FEATURES[f"eye_{side}_upper"], FEATURES[f"eye_{side}_lower"])
    gap = np.linalg.norm(L[up[4]] - L[lo[4]]); width = np.linalg.norm(L[up[0]] - L[up[-1]])
    return gap / max(width, 1e-6)


def shot_landmarks(frames, mattes):
    """Landmarks for a shot: whole frames first; where any frame is missed, retry in an enlarged head crop."""
    L = landmarks(frames)
    if np.isnan(L[:, 0, 0]).any():
        L2 = landmarks(frames, box=head_box(mattes))
        if np.isnan(L2[:, 0, 0]).sum() < np.isnan(L[:, 0, 0]).sum(): L = L2
    return L

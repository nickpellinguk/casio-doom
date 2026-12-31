"""Concept render: a grey ball with a white highlight hangs in the middle of the screen, in front of
the five inner faces of a black room covered in wriggling white curves. The rooms are a row of
open-fronted boxes seen from just outside; the row scrolls left, so each room's right wall sweeps
across the screen and passes through the ball, which stays put. Every other room is the inverse
(white with black curves), and whatever part of the ball is past the wall is inverted too.

Ray-cast at 4x and area-averaged to 1 bit with no dithering: the walls are pure lines, and the
ball's grey is engraving-style hatching (bands around the light, wider white where it is brighter). One room width every NR frames; the
loop is two rooms (normal, inverse), so it repeats seamlessly.

    python3 examples/escher/model.py        # writes escher.gif
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, S = 96, 64, 12, 4
NR = 48                                   # frames per room
RW, RH, RD = 1.0, 1.0, 2.0                # cube rooms: half-width, half-height, depth
C = 2.0                                   # camera distance in front of the rooms' open fronts
F = 32 * C                                # focal length (px): the front opening fills the screen
BALL = np.array([0.0, 0.0, 0.8]); BR = 0.38
LIGHT = np.array([-0.5, 0.6, -0.62]); LIGHT /= np.linalg.norm(LIGHT)
WITH_BALL = False                         # the ball is now a separate procedural layer (ball())
BANDS = 9                                 # hatching bands across the ball

ys, xs = np.mgrid[0:H * S, 0:W * S].astype(float)
px = (xs + 0.5) / S - W / 2; py = H / 2 - (ys + 0.5) / S
D = np.stack([px / F, py / F, np.ones_like(px)], -1)          # ray directions (z = 1)

def field(u, v, ph):
    """A smooth wave field whose contour lines are the curves; ph wriggles it."""
    return (np.sin(2.1 * u + 1.4 * np.sin(1.7 * v + ph)) +
            np.sin(1.8 * v - 1.2 * np.sin(2.3 * u - ph * 0.7) + ph * 0.5))

def lines(g):
    """Contour lines of g, a constant ~1.2 px wide on screen (width from the screen gradient)."""
    gy, gx = np.gradient(g)
    d = np.abs(g - np.round(g)) / (np.hypot(gx, gy) + 1e-6)
    return ((d < 0.7 * S) & (np.abs(g) < 1.5)).astype(float)

def frame(f):
    cam = np.array([RW * 2 * f / NR, 0.0, -C])               # the camera moves right = the rooms scroll left
    ph = 2 * np.pi * f / (2 * NR)
    t0 = C                                                    # front plane z = 0 (D.z = 1)
    x0 = cam[0] + D[..., 0] * t0
    k = np.floor((x0 + RW) / (2 * RW))                        # which room the ray enters
    cx = 2 * RW * k
    with np.errstate(divide="ignore", invalid="ignore"):
        tb = C + RD                                           # back wall
        ty = np.where(D[..., 1] > 0, (RH - cam[1]) / D[..., 1], (-RH - cam[1]) / D[..., 1])
        tx = np.where(D[..., 0] > 0, (cx + RW - cam[0]) / D[..., 0], (cx - RW - cam[0]) / D[..., 0])
    ty = np.where(np.isfinite(ty) & (ty > t0), ty, np.inf); tx = np.where(np.isfinite(tx) & (tx > t0), tx, np.inf)
    t = np.minimum(np.minimum(tb, ty), tx)
    P = cam + D * t[..., None]
    face = np.where(t == tx, 0, np.where(t == ty, 1, 2))      # side, floor/ceiling, back
    u = np.where(face == 0, P[..., 2] * 1.3 + np.sign(D[..., 0]) * 5, np.where(face == 1, P[..., 0] - cx, P[..., 0] - cx))
    v = np.where(face == 2, P[..., 1], np.where(face == 1, P[..., 2] * 1.3 + np.sign(D[..., 1]) * 3, P[..., 1]))
    val = lines(field(u, v, ph))                              # white curves on black
    fid = face * 1000 + k * 10
    edge = np.zeros_like(val, bool)                           # the room's edges, drawn as lines
    for ax in (0, 1):
        for sh in range(1, S + 1):
            edge |= fid != np.roll(fid, sh, ax)
    val = np.maximum(val, edge)
    val = np.where(k % 2 == 1, 1 - val, val)                  # the inverse room
    # the ball, fixed in front of the camera: grey, shaded, with a white highlight
    Bc = BALL + np.array([cam[0], 0, 0])
    oc = cam - Bc; b = (D * oc).sum(-1); dd = (D * D).sum(-1); c = (oc * oc).sum() - BR * BR
    disc = b * b - dd * c
    hit = disc > 0
    tbl = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / dd, np.inf)
    hit &= tbl < t
    if not WITH_BALL: hit &= False
    Q = cam + D * tbl[..., None]; N = (Q - Bc) / BR
    lam = np.clip((N * LIGHT).sum(-1), 0, 1)
    R = 2 * (N * LIGHT).sum(-1)[..., None] * N - LIGHT
    spec = np.clip(-(R * D / np.sqrt(dd)[..., None]).sum(-1), 0, 1) ** 30
    tone = np.clip(0.15 + 0.6 * lam, 0, 1)
    lat = np.arcsin(np.clip(N[..., 1], -1, 1))                 # latitude: curved horizontal hatching
    band = (lat * BANDS / np.pi + 0.5) % 1                     # engraving: each band's white share = tone
    tone = np.where(spec > 0.3, 1.0, (band < tone).astype(float))
    kb = np.floor((np.nan_to_num(Q[..., 0]) + RW) / (2 * RW))                # past the wall: inverted
    tone = np.where(kb % 2 == 1, 1 - tone, tone)
    val = np.where(hit, tone, val)
    dist = np.sqrt(np.maximum(c - b * b / dd, 0) + BR * BR)     # ray's closest approach to the centre
    ring = (dist > BR) & (dist < BR + 1.6 / F * (C + 0.8)) & (-b / dd < t)   # ~1.5 px outline outside it
    kr = np.floor((cam[0] + D[..., 0] * np.maximum(-b / dd, 0) + RW) / (2 * RW))
    val = np.where(ring, (kr % 2 == 0).astype(float), val)     # white in a black room, black in a white one
    g = val.reshape(H, S, W, S).mean((1, 3))
    return g > 0.5                                            # True = light pixel (no dither)

# ---- the ball: a separate layer, procedural as the calculator would do it live
BX, BY, BRAD = 48, 32, 12.5               # screen centre and radius (px)
SEGS, BANDS_LAT = 8, 8                    # chequer: squares round the ball (an even number), bands pole to pole
TILT = np.radians(22)                     # the spin axis leans toward the viewer and to the left

def ball_tables():
    """Per pixel of the ball: inside?, outline?, and its longitude round the spin axis as a byte."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    dx, dy = (x + 0.5 - BX) / BRAD, (BY - y - 0.5) / BRAD
    r2 = dx * dx + dy * dy
    inside = r2 < 1
    outline = (r2 >= 1) & (r2 < (1 + 1.4 / BRAD) ** 2)
    dz = np.sqrt(np.clip(1 - r2, 0, 1))                     # toward the viewer
    ax = np.array([-np.sin(TILT) * 0.4, np.cos(TILT), np.sin(TILT)]); ax /= np.linalg.norm(ax)
    e1 = np.cross(ax, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    p = np.stack([dx, dy, dz], -1)
    lon = np.arctan2(p @ e2, p @ e1)
    phase = np.round((lon / (2 * np.pi) % 1) * 128 * SEGS) % 256      # bit 7 flips every square
    lat = np.arcsin(np.clip(p @ ax, -1, 1))
    latbit = (np.floor((lat / np.pi + 0.5) * BANDS_LAT) % 2).astype(bool)
    return inside, outline, phase.astype(np.uint8), latbit

INSIDE, OUTLINE, PHASE, LATBIT = ball_tables()

def ball(t, period=6):
    """The ball's bits at ball time t: a chequer spinning one square every `period` frames.
    Live, per pixel: ((PHASE + off) & $80) XOR LATBIT."""
    off = (t * 128 // period) % 256
    return (((PHASE.astype(int) + off) & 0x80) > 0) ^ LATBIT   # True = white

def wall_column(f):
    """Screen column where the room boundary is at the ball's depth (right of it: the next room)."""
    cam = RW * 2 * f / NR; zb = BALL[2]
    xw = 2 * RW * np.floor((cam + RW) / (2 * RW)) + RW         # the right wall of the camera's room
    return W / 2 + F * (xw - cam) / (C + zb), int(np.floor((cam + RW) / (2 * RW)))

def compose(bg, f, t):
    """Background frame f, ball at ball time t; the ball is inverted past the wall (and in odd rooms)."""
    col, k = wall_column(f)
    x = np.arange(W)[None, :]
    inv = ((x + 0.5 > col) ^ (k % 2 == 1))                    # the next room's side, or an inverse room
    b = ball(t) ^ inv
    out = bg.copy()
    out[INSIDE] = b[INSIDE]
    out[OUTLINE] = ~np.broadcast_to(inv, (H, W))[OUTLINE]      # white outline in a black room, black in a white one
    return out

if __name__ == "__main__":
    bgs = [frame(f) for f in range(2 * NR)]
    frames = [compose(bgs[f], f, f) for f in range(2 * NR)]
    np.save(os.path.join(HERE, "escher.npy"), np.array(frames))
    ims = [Image.fromarray(np.where(fr, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for fr in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(os.path.join(HERE, "escher.gif"), save_all=True, append_images=ims[1:],
                duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
    print(len(frames), "frames")

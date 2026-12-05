"""The vortex background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

A gaseous time-tunnel. Looking down a tube (depth d = K / r from the centre), its wall is a cloud of
streaks: sums of waves that are stretched along the depth and twisted with it into spirals. Each
spiral is paired with its mirror image, so the field is left-right symmetric (the frames are stored
mirrored) and the two weave into a braided funnel. A bright core glows at the centre, the edges fall
to black, and the cloud flows toward the viewer: every depth wave has a whole number of cycles per
loop, so 4 frames loop. Tones are pushed hard to black and white and ordered-dithered only between.
"""
import numpy as np

CX, CY = 80, 31.5                 # source centre (the vanishing point the gate tracks)
K = 40.0                          # depth scale
P = 6.0                           # depth period of the cloud (one loop of the flow)
# waves: (angular frequency, depth cycles per P, twist per unit depth, amplitude, phase)
WAVES = [(9, 1, 0.9, 1.0, 0.3), (14, 2, 1.3, 0.8, 1.9), (22, 3, 1.9, 0.55, 4.0), (31, 4, 2.6, 0.35, 2.6)]
RINGS = [(1, 0.8, 0.0), (2, 0.45, 1.3)]               # (depth cycles per P, amplitude, phase): billows
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


def field(f, W=160):
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - CX + 0.5, (y - CY)*1.25
    r = np.maximum(np.hypot(dx, dy), 0.6)
    th = np.arctan2(dx, -dy)                                  # 0 straight up; symmetric under dx -> -dx
    d = K/r
    flow = d + P*f/4
    c = np.zeros_like(r)
    for m, n, tw, amp, ph in WAVES:
        k = 2*np.pi*n/P
        # a spiral and its mirror: cos(m th + tw d + k flow) + cos(-m th + tw d + k flow)
        c += amp*2*np.cos(m*th)*np.cos(tw*d + k*flow + ph)
    for n, amp, ph in RINGS:
        c += amp*np.cos(2*np.pi*n*flow/P + ph)
    c /= sum(2*w[3] for w in WAVES) + sum(w[1] for w in RINGS)
    light = np.clip(1.15 - r/55, 0.15, 1)                     # brighter toward the far end
    streak = 0.5 + 0.5*np.tanh(6*c + 2.2*(light - 0.6))       # wisps: mostly dark or bright
    core = np.exp(-r/8.0)                                     # the glow at the centre
    return np.clip(streak + 1.4*core, 0, 1)


def frame(f, W=160):
    b = field(f, W)
    y, x = np.mgrid[0:64, 0:W]
    b = np.clip((b - 0.5)*2.2 + 0.5, 0, 1)                   # push toward pure black and white
    return (b < BAYER[y % 4, x % 4]).astype(int).tolist()

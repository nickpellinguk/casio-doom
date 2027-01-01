"""The Cortina Sliding Centre luge run (Milano Cortina 2026), stylised: the model.

Known: the men's start gives 1,478 m of track and 16 curves; curve 4, "Labirinti", is three fast curves back to
back; from curve 9 on the track steepens. The curves' angles, radii and the gradients below are a reconstruction
for the demo, not survey data. Distances are in track units (1 unit ~ 10 m of real track, the run compressed to
fit the frames).

The track is a string of U-shaped ice-channel rings ahead of the camera (as examples/trench): per ring a roll (the
banking: the sled rides up the outside wall in a curve) and an offset (where the track goes, camera-relative).
"""
import math
import numpy as np

W, H = 96, 64
CX, CY, FOCAL = 48, 30, 40
NR = 14
DZ = 1.5                      # ring spacing
SPEED = DZ/4                  # 4 frames a ring
TW, TD, TS = 2.2, 1.4, 40.0   # channel half-width, floor depth below the eye, how far the snow runs out
EYE = 0.0
U = [(-TS, 1.6), (-TW, 1.6), (-TW, -TD), (TW, -TD), (TW, 1.6), (TS, 1.6)]

# (straight before it, curve length, turn in degrees: + left, - right), curves 1 .. 16
CURVES = [
    (6, 7, -60),                                    # 1
    (4, 8, 80),                                     # 2
    (5, 9, -110),                                   # 3
    (3, 5, 55), (0, 5, -60), (0, 5, 55),            # 4: Labirinti, three back to back
    (5, 10, -150),                                  # 5
    (4, 7, 70),                                     # 6
    (3, 7, -75),                                    # 7
    (5, 12, 170),                                   # 8: the long hairpin
    (6, 8, -70),                                    # 9: from here it steepens
    (3, 7, 75),                                     # 10
    (3, 7, -80),                                    # 11
    (4, 9, 120),                                    # 12
    (3, 6, -60),                                    # 13
    (3, 6, 60),                                     # 14
    (4, 9, -100),                                   # 15
    (4, 6, 45),                                     # 16
]
RUNOUT = 12                                         # the finish straight and outrun
STEP = 0.05
LS = 0.57                                           # the run compressed: all lengths scaled
LAT = 0.55                                          # sideways offsets scaled to the renderer's range
BANK = 1.0                                          # banking per unit curvature


def _build():
    kap = []                                        # curvature per STEP
    marks = []                                      # (s where curve i starts, its number)
    s = 0.0; num = [1, 2, 3, 4, 4, 4] + list(range(5, 17))
    for i, (st, ln, deg) in enumerate(CURVES):
        st, ln = st*LS, ln*LS
        kap += [0.0]*round(st/STEP); marks.append((len(kap)*STEP, num[i]))
        k = math.radians(deg)/ln
        n = round(ln/STEP)
        for j in range(n):                          # eased in and out (clothoid-ish): sin^2 profile, same total
            kap.append(k*2*math.sin(math.pi*(j + 0.5)/n)**2)
    kap += [0.0]*round(RUNOUT/STEP)
    kap = np.array(kap)
    head = np.cumsum(kap)*STEP
    x = np.cumsum(-np.sin(head))*STEP; f = np.cumsum(np.cos(head))*STEP
    s_ = np.arange(len(kap))*STEP
    # the vertical: a steady drop, steeper from curve 9, with dips in the straights; camera follows the tangent,
    # so only changes of gradient show
    s9 = next(m for m, c in marks if c == 9)
    y = -0.08*s_ - 0.06*np.clip(s_ - s9, 0, None) + 0.35*np.sin(s_*0.21) * (kap == 0)
    y = np.convolve(y, np.ones(41)/41, mode="same")
    # banking: the sled climbs the outside wall in proportion to the curvature (speed squared: faster lower down)
    v2 = 1 + 0.6*np.clip((s_ - s9)/max(1, s_[-1] - s9), 0, 1)
    roll = np.convolve(kap*BANK*v2, np.ones(31)/31, mode="same")
    return s_, x, f, head, y, roll, marks


S_, X_, F_, HEAD_, Y_, ROLL_, MARKS = _build()
LENGTH = S_[-1]


def _at(arr, s):
    s = min(max(s, 0.0), LENGTH - STEP)
    i = int(s/STEP); t = s/STEP - i
    return arr[i]*(1 - t) + arr[i + 1]*t


def rel(s0, s):
    """The track point at s, relative to the camera at s0: (lateral right, up, ahead), in the camera's heading."""
    h = _at(HEAD_, s0)
    dx, df = _at(X_, s) - _at(X_, s0), _at(F_, s) - _at(F_, s0)
    right = dx*math.cos(h) + df*math.sin(h)
    ahead = -dx*math.sin(h) + df*math.cos(h)
    return -right*LAT, _at(Y_, s) - _at(Y_, s0), ahead


def roll(s): return _at(ROLL_, s)


def curve_at(s):
    c = 0
    for m, n in MARKS:
        if s >= m: c = n
    return c

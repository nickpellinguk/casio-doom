#!/usr/bin/env python3
"""OVERCALC: the arena (the float model). Third person, behind SIN.

The path curves round to the right, round a central building. The background is a recorded "video" of
8 frames along the curve: played forwards as you advance, backwards when you are pushed back. At the
end of the run the building's door opens and abacus footsoldiers stream out at you, firing digits;
SIN backpedals, firing + signs, and the video plays in reverse.
"""
import math, os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from heroes import FONT, smooth, xor_cost
from battle import Canvas, abacus, shot, incoming, hud, K

W, H = 96, 64
PI = math.pi
RB, HB = 6.0, 4.2                                 # the building: radius, height
RW, HW = 20.0, 2.6                                # the outer wall
RP = 13.0                                         # the path's centre line
EYE = 2.0
NBG = 8                                           # background frames
PHI0, DPHI = PI / 2 + 0.9, -0.22                 # camera angle at frame 0; per frame (clockwise)
DOOR = PHI0 + DPHI * (NBG - 1) - 0.3             # the door, ahead on the right


def cam(k):
    """Camera k: on the path at PHI0 + k DPHI, facing along it (clockwise), turned a little right."""
    ph = PHI0 + DPHI * k
    pos = np.array([RP * math.cos(ph), RP * math.sin(ph), EYE])
    fwd = np.array([math.sin(ph), -math.cos(ph), 0.0])
    inward = -np.array([math.cos(ph), math.sin(ph), 0.0])
    fwd = fwd * math.cos(0.8) + inward * math.sin(0.8)
    fwd = fwd * math.cos(0.02) + np.array([0, 0, -math.sin(0.02)])
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, fwd, right, up


FOC = 50.0


def background(k, door_open=False, ss=2):
    """Ray-cast arena frame k: a white building with black seams and a door, a white outer wall with
    seams, a black floor with the path's white edges and dashed centre line, black sky."""
    pos, fwd, right, up = cam(k)
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    px = (xs + 0.5) / ss - W / 2; py = H / 2 - 6 - (ys + 0.5) / ss
    d = fwd[None, None, :] * FOC + px[..., None] * right + py[..., None] * up
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    T = np.full(d.shape[:2], np.inf); kind = np.zeros(d.shape[:2], int)
    with np.errstate(invalid="ignore", divide="ignore"):
        tg = np.where(d[..., 2] < 0, -pos[2] / d[..., 2], np.inf)
        T = np.where(tg < T, tg, T); kind = np.where(tg == T, 1, kind)
        a = d[..., 0] ** 2 + d[..., 1] ** 2; b = 2 * (pos[0] * d[..., 0] + pos[1] * d[..., 1])
        for R, Hh, kd, far in ((RB, HB, 2, False), (RW, HW, 3, True)):
            c = pos[0] ** 2 + pos[1] ** 2 - R * R
            disc = b * b - 4 * a * c
            sq = np.sqrt(np.maximum(disc, 0))
            t = (-b + sq) / (2 * a) if far else (-b - sq) / (2 * a)
            z = pos[2] + t * d[..., 2]
            ok = (disc > 0) & (t > 0) & (z >= 0) & (z <= Hh) & (t < T)
            T = np.where(ok, t, T); kind = np.where(ok, kd, kind)
    P = pos + T[..., None] * d
    ang = np.arctan2(P[..., 1], P[..., 0]); r = np.hypot(P[..., 0], P[..., 1]); z = P[..., 2]
    img = np.zeros(d.shape[:2], bool)
    # floor
    edge = (np.abs(r - (RP - 2.4)) < 0.07) | (np.abs(r - (RP + 2.4)) < 0.07)
    dash = (np.abs(r - RP) < 0.06) & (np.mod(ang * 60 / (2 * PI), 1) < 0.5)
    img |= (kind == 1) & (edge | dash)
    # building
    da = np.mod(ang - DOOR + PI, 2 * PI) - PI
    door = (np.abs(da) < 0.16) & (z < 2.2)
    seam = np.mod(ang * 16 / (2 * PI), 1) < 0.05
    band = (z > 3.4) & (z < 3.7)
    bwhite = ~(seam | band)
    if door_open: bwhite &= ~door
    else: bwhite &= ~((np.abs(np.abs(da) - 0.16) < 0.015) & (z < 2.2) | (np.abs(z - 2.2) < 0.05) & (np.abs(da) < 0.16))
    img |= (kind == 2) & bwhite
    # outer wall
    img |= (kind == 3) & ((z > HW - 0.22) | ((z > 1.2) & (z < 1.35)))
    return img.reshape(H, ss, W, ss).mean((1, 3)) > 0.5


def project(k, p):
    pos, fwd, right, up = cam(k)
    v = np.asarray(p) - pos
    zc = v @ fwd
    return W / 2 + FOC * (v @ right) / zc, H / 2 - 6 - FOC * (v @ up) / zc, zc


# ---------------------------------------------------------------- SIN, from behind

def sin_back(cv, x, y, t, back=False, firing=False):
    """SIN from behind, feet at (x, y): headband tails a sine wave; running, or backpedalling."""
    s = 0.62
    ph = t * 0.9
    def blob(draw):                                     # black outline under the white figure
        for c, w in ((0, 1.2), (1, 0.0)):
            draw(c, w)
    run = math.sin(t * (1.6 if not back else -1.2))
    def fig(c, w):
        X = lambda u: x + u * s; Y = lambda v: y - 44 * s + v * s
        tail = [(X(2 - k * 1.2), Y(6 + 2.0 * math.sin(k * 0.55 - ph))) for k in range(14)]
        cv.line(tail, w=1.6 * s + w, c=c)
        cv.disc(X(0), Y(6), 4.2 * s + w / 2, c=c)
        cv.d.polygon([(X(u) * K, Y(v) * K) for u, v in ((-4 - w, 10 - w), (4 + w, 10 - w), (3.5 + w, 24), (-3.5 - w, 24))], fill=c)
        cv.line([(X(3.5), Y(12)), (X(7), Y(18)), (X(5), Y(23))], w=2.6 * s + w, c=c)                  # right arm
        cv.line([(X(-3.5), Y(12)), (X(-6), Y(14) if firing else Y(18)), (X(-4), Y(9)) if firing else (X(-5), Y(23))], w=2.6 * s + w, c=c)
        cv.line([(X(-2), Y(23)), (X(-3 - 2 * run), Y(33)), (X(-3 + 3 * run), Y(44))], w=3.4 * s + w, c=c)
        cv.line([(X(2), Y(23)), (X(3 + 2 * run), Y(33)), (X(3 - 3 * run), Y(44))], w=3.4 * s + w, c=c)
        if not back: cv.line([(X(6.5), Y(17)), (X(10), Y(-4))], w=1.3 * s + w, c=c)                   # the katana, up
    blob(fig)


# ---------------------------------------------------------------- the script

FWD_HOLD = 2                                     # frames per background frame running forwards
F_FWD = NBG * FWD_HOLD                           # 0 .. 15: the run in
F_DOOR = F_FWD + 6                               # the door opens
F_BACK = F_DOOR + 10                             # pushed back: the video in reverse, 4 frames each
BACK_HOLD = 4
END = F_BACK + NBG * BACK_HOLD + 12
SPAWN = [F_DOOR + 2 + 5 * k for k in range(7)]   # abaci out of the door
KILLS = {1: 30, 3: 44, 4: 54, 5: 62}             # which abacus is shot, at which frame
SHOTS = [(F_DOOR + 8, 0, "7"), (F_DOOR + 16, 2, "3"), (F_BACK + 14, 4, "9"), (F_BACK + 24, 6, "2")]


def bg_index(f):
    if f < F_FWD: return f // FWD_HOLD
    if f < F_BACK: return NBG - 1
    return max(0, NBG - 1 - (f - F_BACK) // BACK_HOLD)


def abacus_pos(n, f):
    """Abacus n's world position: out of the door to the path, then along it toward you."""
    g = f - SPAWN[n]
    if g < 0: return None
    lane = (n % 3 - 1) * 1.2
    out = min(g * 0.6, RP - RB + lane)
    a = DOOR - max(0.0, g * 0.6 - (RP - RB + lane)) * 0.065
    return np.array([(RB + out) * math.cos(a), (RB + out) * math.sin(a), 0.0])


BGS = {}


def frame(f):
    k = bg_index(f)
    door_open = f >= F_DOOR
    key = (k, door_open)
    if key not in BGS: BGS[key] = background(k, door_open)
    bg = BGS[key]
    cv = Canvas()
    cv.big.paste(Image.fromarray(np.where(bg, 255, 0).astype(np.uint8)).resize((W * K, H * K), Image.NEAREST).convert("1"))
    # abaci, far first
    ab = []
    for n in range(len(SPAWN)):
        p = abacus_pos(n, f)
        if p is None: continue
        dead = KILLS.get(n)
        if dead is not None and f >= dead + 8: continue
        x, y, zc = project(k, p)
        if zc < 1.5: continue
        ab.append((zc, n, x, y, dead))
    for zc, n, x, y, dead in sorted(ab, reverse=True):
        s = FOC * 1.6 / 15 / zc
        if dead is not None and f >= dead: abacus(cv, x, y, s, f, burst=(f - dead) / 2)
        else: abacus(cv, x, y, s, f + n * 3)
    back = f >= F_BACK
    firing = any(fk - 4 <= f < fk for fk in KILLS.values())
    sin_back(cv, 40, 62, f, back=back, firing=firing)
    for n, fk in KILLS.items():                     # + signs at the abacus about to go
        p = abacus_pos(n, fk)
        if p is not None and fk - 4 <= f < fk:
            x, y, zc = project(k, p); shot(cv, f, fk - 4, x, y - 9 * FOC * 1.6 / 15 / zc)
    hp = 4
    for f1, n, ch in SHOTS:
        p = abacus_pos(n, f1)
        if p is None: continue
        x, y, zc = project(k, p)
        if incoming(cv, f, f1, ch, x, y - 9 * FOC * 1.6 / 15 / zc): pass
        if f >= f1 + 9: hp -= 1
    if F_FWD - 2 <= f < F_DOOR + 6 and (f // 2) % 2 == 0: cv.text("CAPTURE THE ROUND", None, 8, 1) if False else None
    if F_DOOR <= f < F_DOOR + 10: cv.text("INCOMING", None, 12, 2)
    if F_BACK <= f < F_BACK + 8: cv.text("FALL BACK", None, 12, 2)
    hud(cv, f, max(hp, 0), 1000 * sum(1 for fk in KILLS.values() if f >= fk))
    return cv.image()


if __name__ == "__main__":
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(x) for x in frs]
    print(END, "frames; edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "arena-model.gif")
    ims = [Image.fromarray(np.where(x, 255, 0).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; sel = frs[::max(1, len(frs) // 40)][:40]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, x in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(x, 255, 0).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
    bgs = [background(k, True) for k in range(NBG)]
    st = Image.new("L", (4 * 100, 2 * 68), 128)
    for i, b in enumerate(bgs): st.paste(Image.fromarray(np.where(b, 255, 0).astype(np.uint8)), ((i % 4) * 100 + 2, (i // 4) * 68 + 2))
    st.resize((800, 272), Image.NEAREST).save(os.path.join(HERE, "arena-bg.png"))

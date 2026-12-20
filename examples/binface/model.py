"""Binface Karate: the reference model of one fight, with a soundbite battle.

Count Binface against Baron Spin on a scrolling street. Fighters are skeletons posed by joint
angles and drawn as black silhouettes with a white rim; heads are small bitmaps. Moves have a
start-up, an active frame and a recovery; a hit lands if the foe is in reach and not blocking it
(a block stops punches and high kicks, not low kicks). Mid-fight the foe stops and fires a
soundbite; the Count picks one of three replies against a timer, and the right counter staggers
the foe. Text is the 3 x 5 font (24 characters a line).

    python3 examples/binface/model.py       # binface-fight.gif
"""
import os, sys
from math import sin, cos, radians
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, os.pardir, "minibox"), os.path.join(HERE, os.pardir, "eliza")]
import shell as SH

W, H = 96, 64
FLOOR = 61                                  # feet rest on this row

# ---------------------------------------------------------------- text


def text(img, s, x, y, ink=True):
    for ch in s:
        for cx, col in enumerate(SH.glyph_cols(ch)):
            for r in range(5):
                if col >> r & 1 and 0 <= x + cx < W and 0 <= y + r < H: img[y + r, x + cx] = ink
        x += 4


def panel(img, y0, y1):
    img[y0:y1 + 1, :] = False
    img[y0, :] = img[y1, :] = True; img[y0:y1 + 1, 0] = img[y0:y1 + 1, W - 1] = True


# ---------------------------------------------------------------- fighters

# poses: torso lean (deg from upright, + = forwards), hip height, then (angle from straight down,
# + = forwards) for front thigh, front shin, back thigh, back shin, front upper arm, front forearm,
# back upper arm, back forearm
POSES = {
    "stand":  (0, 13, 15, 5, -15, -5, 35, 120, 15, 100),
    "walk1":  (5, 13, 28, 10, -22, -30, 40, 120, 5, 90),
    "walk2":  (5, 13, 5, -5, -8, -10, 30, 110, 25, 110),
    "punch":  (12, 13, 20, 5, -25, -10, 90, 90, 10, 110),
    "high":   (-25, 13, 105, 115, -10, -5, 30, 130, -20, 60),
    "low":    (-15, 13, 65, 85, -15, -5, 40, 120, 0, 90),
    "block":  (-5, 13, 15, 5, -15, -5, 60, 170, 45, 160),
    "hit":    (-25, 13, 10, 0, -25, -15, -40, -80, -60, -100),
    "down":   (-85, 3, 85, 95, 80, 90, -100, -90, -120, -110),
    "spin":   (0, 13, 15, 5, -15, -5, 20, 150, -20, -150),   # soundbite pose: arms spread
}
THIGH, SHIN, TORSO, UPPER, FORE = 6, 7, 9, 5, 5

BIN = ["   ###   ",                         # the Count's bin: handle, lid, ribs, eye slits
       "#########",
       "#########",
       " #.....# ",
       " #.##.## ",
       " #.....# ",
       " #.#.#.# ",
       " #.#.#.# ",
       " #.....# ",
       " ####### "]
BARON = [" ###### ",                         # Baron Spin: slick hair, specs, big grin
         "########",
         "##.....#",
         "#.##.##.",
         "#.......",
         "#..###..",
         " #.....#",
         "  ##### "]


def limb(mask, x0, y0, ang, ln, f, w=2):
    x1 = x0 + f * sin(radians(ang)) * ln; y1 = y0 + cos(radians(ang)) * ln
    n = int(ln * 2) + 1
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n; y = y0 + (y1 - y0) * i / n
        for dx in range(w):
            for dy in range(w):
                xi, yi = int(round(x)) + dx - w // 2, int(round(y)) + dy - w // 2
                if 0 <= xi < W and 0 <= yi < H: mask[yi, xi] = True
    return x1, y1


def fighter(img, sx, pose, f, head, cape=False, shirt=False):
    """Draw a fighter with hips at screen column sx, facing f (+1 right, -1 left)."""
    lean, hip, *a = POSES[pose]
    mask = np.zeros((H, W), bool)
    hx, hy = sx, FLOOR - hip
    tx = hx + f * sin(radians(lean)) * TORSO; ty = hy - cos(radians(lean)) * TORSO
    if cape:                                  # the Count's cape: a wedge from the shoulders down behind him
        for t in range(0, 11):
            limb(mask, tx - f * 1, ty + 1, -20 - t * 2, 11 + t * 0.2, f, 2)
    for i in range(-2, 3):                    # torso, 5 wide
        limb(mask, hx + i * cos(radians(lean)), hy + i * sin(radians(lean)) * f * 0,
             180 - lean if f > 0 else 180 - lean, TORSO, f, 2)
    kx, ky = limb(mask, hx + f, hy, a[0], THIGH, f); limb(mask, kx, ky, a[1], SHIN, f)
    kx, ky = limb(mask, hx - f, hy, a[2], THIGH, f); limb(mask, kx, ky, a[3], SHIN, f)
    ex, ey = limb(mask, tx, ty + 1, a[4], UPPER, f); limb(mask, ex, ey, a[5], FORE, f)
    ex, ey = limb(mask, tx, ty + 1, a[6], UPPER, f); limb(mask, ex, ey, a[7], FORE, f)
    hb = head if f > 0 else [r[::-1] for r in head]
    hw, hh = len(hb[0]), len(hb)
    x0 = int(round(tx)) - hw // 2 + f; y0 = int(round(ty)) - hh
    if pose == "down": x0 -= f * 2; y0 += 3
    solid = np.zeros((H, W), bool); ink = np.zeros((H, W), bool)
    for r, row in enumerate(hb):
        for c, ch in enumerate(row):
            y, x = y0 + r, x0 + c
            if ch != " " and 0 <= x < W and 0 <= y < H: solid[y, x] = True; ink[y, x] = ch == "#"
    body = mask & ~solid
    whole = body | solid
    rim = np.zeros_like(whole)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rim |= np.roll(np.roll(whole, dy, 0), dx, 1)
    img[rim & ~whole] = False
    img[body] = True; img[solid] = ink[solid]
    if shirt and pose != "down":              # the Baron's shirt front and tie
        cx, cy = int(round(tx)), int(round(ty)) + 1
        for r in range(4):
            for c in (-1, 0, 1):
                if abs(c) <= 1 - r // 3 and 0 <= cy + r < H and 0 <= cx + c < W: img[cy + r, cx + c] = False
            if 0 <= cy + r < H and 0 <= cx < W: img[cy + r, cx] = r > 0
    return x0, y0


# ---------------------------------------------------------------- the street


def street(img, cam):
    img[FLOOR + 1:, :] = True
    for x in range(W):                        # kerb dashes
        if (x + cam) % 8 < 4: img[FLOOR + 2, x] = False
    for wx in range(-40, 400, 48):            # lamp posts, scrolling with the street
        x = wx - cam
        if -4 < x < W + 4:
            for y in range(30, FLOOR + 1):
                if 0 <= x < W: img[y, x] = True
            for c in range(x, x + 4):
                if 0 <= c < W: img[30, c] = True
            if 0 <= x + 3 < W: img[31, x + 3] = True


# ---------------------------------------------------------------- the fight

MOVES = {          # start-up ticks, active tick, recovery ticks, reach (px), damage, height
    "punch": (1, 1, 2, 16, 10, "high"),
    "high":  (2, 1, 3, 19, 15, "high"),
    "low":   (2, 1, 2, 18, 10, "low"),
}

SOUNDBITE = ("BARON SPIN:", "potholes fixed by 2040.", "probably.")
REPLIES = ["my lid stays shut.", "costed? on a napkin?", "nice tie."]
RIGHT = 1


class F:
    def __init__(s, name, x, f, head, **kw):
        s.name, s.x, s.f, s.head, s.kw = name, x, f, head, kw
        s.hp, s.pose, s.move, s.t, s.stun, s.block = 100, "stand", None, 0, 0, False

    def start(s, m): s.move, s.t = m, 0

    def tick(s, foe, events):
        if s.stun: s.stun -= 1; s.pose = "hit" if s.hp > 0 else "down"; return
        if s.move:
            su, act, rec, reach, dmg, ht = MOVES[s.move]
            s.pose = s.move if s.t >= su else "stand"
            if s.t == su:
                blocked = foe.block and ht == "high"
                if abs(foe.x - s.x) <= reach and not blocked:
                    foe.hp = max(0, foe.hp - dmg); foe.stun = 3; foe.move = None
                    events.append((foe, f"-{dmg}"))
                elif blocked: events.append((foe, "block"))
            s.t += 1
            if s.t >= su + act + rec: s.move = None
        else: s.pose = "block" if s.block else "stand"


def run():
    count = F("COUNT", 10, 1, BIN, cape=True)
    baron = F("BARON", 150, -1, BARON, shirt=True)
    # the scripts: tick -> action
    cs = {44: "punch", 75: "low", 140: "high"}
    bs = {52: "high", 66: "low"}
    frames, pops, cam = [], [], 0
    sb_at, choose = 84, 0
    for t in range(185):
        img = np.zeros((H, W), bool)
        events = []
        # walking in
        if t < 40:
            if count.x < baron.x - 18: count.x += 2; count.pose = "walk1" if t % 4 < 2 else "walk2"
            if t > 10 and baron.x - count.x > 18: baron.x -= 1.5; baron.pose = "walk2" if t % 4 < 2 else "walk1"
        else:
            count.block = 60 <= t < 66
            if t in cs and not count.stun: count.start(cs[t])
            if t in bs and not baron.stun: baron.start(bs[t])
            if not (sb_at <= t < sb_at + 50):
                count.tick(baron, events); baron.tick(count, events)
        cam = int(max(0, min(count.x - 30, (count.x + baron.x) / 2 - 48)))
        street(img, cam)
        # soundbite: the Baron strikes a pose; replies on a timer; the right one staggers him
        if sb_at <= t < sb_at + 50:
            baron.pose = "spin"; count.pose = "stand"
        if t == sb_at + 50:
            baron.hp -= 30; baron.stun = 6; events.append((baron, "-30"))
        if baron.hp <= 0: baron.pose = "down"; baron.stun = 99
        fighter(img, int(count.x - cam), count.pose, 1, BIN, cape=True)
        fighter(img, int(baron.x - cam), baron.pose, -1, BARON, shirt=True)
        for who, s in events: pops.append([who, s, 8])
        for p in pops:
            if p[2] > 0:
                text(img, p[1], int(p[0].x - cam) - 4, 22 - (8 - p[2])); p[2] -= 1
        # health bars
        img[0:6, :] = False
        text(img, "COUNT", 1, 0); text(img, "SPIN", 79, 0)
        for x in range(21):
            img[2, 22 + x] = x < count.hp * 21 // 100; img[2, 76 - x] = x < baron.hp * 21 // 100
        img[1, 22:43] = img[3, 22:43] = True; img[1, 56:77] = img[3, 56:77] = True
        if 40 <= t < 46: text(img, "FIGHT!", 36, 14)
        k = t - sb_at
        if 0 <= k < 18:
            panel(img, 7, 27)
            for i, ln in enumerate(SOUNDBITE): text(img, ln, 2, 9 + 6 * i)
        elif 18 <= k < 36:
            panel(img, 7, 35)
            text(img, "COUNTER!", 2, 9)
            choose = 0 if k < 26 else RIGHT
            for i, ln in enumerate(REPLIES):
                y = 15 + 5 * i + i
                text(img, f"{i + 1} {ln}", 2, y)
                if i == choose: img[y - 1:y + 5, 1:W - 1] ^= True
            left = 36 - k
            img[33, 2:2 + left * 5] = True
        elif 36 <= k < 50:
            panel(img, 7, 21)
            text(img, "COUNT BINFACE:", 2, 9); text(img, REPLIES[RIGHT], 2, 15)
        if t >= 150 and baron.hp <= 0:
            panel(img, 7, 21); text(img, "BIN THERE,", 26, 9); text(img, "DONE THAT.", 26, 15)
        frames.append(img)
        if t == 140: baron.hp = min(baron.hp, 15)   # the finishing kick lands for the last of it
    return frames


def save_gif(frames, path, ms=100):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    fr = run()
    save_gif(fr, os.path.join(HERE, "binface-fight.gif"))
    print(len(fr), "frames")

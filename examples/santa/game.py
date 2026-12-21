"""Santa's Skidoo Run: the game model.

Santa rides a skidoo down an XOR-filled snow trench (the trench demo's renderer: rings at fixed
depths, alternate wall and floor panels toggled column by column, then filled). The trench bends
left and right only, so its vanishing point swings from side to side, and each bend throws the
skidoo towards the outside wall. Hitting a wall costs a heart and bounces Santa back.
Presents sit on the floor ahead and come down the trench towards him; steer into one to pick it up.
Snow falls in the black sky. HUD: hearts top left, presents collected top right.

Controls: LEFT / RIGHT steer. A bot stands in for the player in the GIF.

    python3 examples/santa/game.py          # santa-model.gif
"""
import math, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "trench"), os.path.join(HERE, os.pardir, "minibox")]
import trench as T
import shell as SH
import sprite as SP

W, H, CX, CY, FOCAL = 96, 64, 48, 26, 40
DZ, SPEED, NR = 1.5, 1.5 / 4, 12
TW, TD, TOP = 2.4, 1.4, 1.6            # trench half-width, floor below eye, wall top above eye
U = [(-40, TOP), (-TW, TOP), (-TW, -TD), (TW, -TD), (TW, TOP), (40, TOP)]
ZP = 2.0                               # Santa's depth: where he sits on the floor
HALF = 0.55                            # Santa's half-width in trench units
HEARTS = 5
THROW = 0.09                           # how hard a bend throws Santa to the outside

def bend(s):
    """The trench's centre line: x only, so it swings left and right."""
    return 10.0 * math.sin(s * 0.08) + 3.5 * math.sin(s * 0.19 + 1.0)

def curve(s, h=0.5):
    return (bend(s + h) - 2 * bend(s) + bend(s - h)) / (h * h)

def ring_xf(s0, z):
    """(k, ox): screen = CX + k*x + ox, CY - k*y. The camera sits on the centre line, looking along it."""
    h = 0.05; x0 = bend(s0); dx = (bend(s0 + h) - x0) / h
    k = FOCAL / z
    return k, k * (bend(s0 + z) - x0 - dx * z)

def proj(xf, x, y):
    k, ox = xf
    return CX + k * x + ox, CY - k * y

def trench(s0):
    ph = s0 % DZ
    zs = [0.3] + [z for z in (DZ * (i + 1) - ph for i in range(NR)) if z > 0.3]
    P = [[proj(ring_xf(s0, z), *p) for p in U] for z in zs]
    E = np.zeros((H, W), np.uint8); base = int(s0 // DZ)
    for i in range(len(P) - 1):
        par = base + i - (1 if zs[1] - zs[0] < DZ else 0)
        A, B = P[i], P[i + 1]
        for j in (1, 2, 3):
            if (j == 2) == bool(par % 2): continue
            q = [A[j], A[j + 1], B[j + 1], B[j]]
            for e in range(4): T.toggle_edge(E, q[e], q[(e + 1) % 4])
    return np.bitwise_xor.accumulate(E, axis=0) ^ 1          # 1 = black; the sky is black

def blit(img, ink, solid, x, y):
    h, w = ink.shape
    for r in range(h):
        for c in range(w):
            if solid[r, c] and 0 <= y + r < H and 0 <= x + c < W: img[y + r, x + c] = ink[r, c]

def present(img, x, y, size):
    """A present on the floor at screen (x, y = its base): a black box with a white rim and ribbon."""
    s = max(2, int(round(size)))
    x0, y0 = int(round(x - s / 2)), int(round(y - s))
    for r in range(-1, s + 1):
        for c in range(-1, s + 1):
            yy, xx = y0 + r, x0 + c
            if not (0 <= yy < H and 0 <= xx < W): continue
            edge = r in (-1, s) or c in (-1, s)
            rib = s >= 5 and (r == s // 2 or c == s // 2)
            img[yy, xx] = 0 if edge or rib else 1
    if s >= 5:                                                 # a bow on top
        for c in (-1, 1):
            xx = x0 + s // 2 + c
            if 0 <= y0 - 2 < H and 0 <= xx < W: img[y0 - 2, xx] = 0

def text(img, s, x, y, ink=0):
    for ch in s:
        for cx, col in enumerate(SH.glyph_cols(ch)):
            for r in range(5):
                if col >> r & 1 and 0 <= x + cx < W and 0 <= y + r < H: img[y + r, x + cx] = ink
        x += 4

HEART = np.array([[0, 1, 0, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], np.uint8)

def hud(img, hearts, got):
    img[0:7, :] = 1
    for i in range(HEARTS):
        x = 1 + i * 7
        for r in range(5):
            for c in range(5):
                if HEART[r, c]: img[1 + r, x + c] = 0 if i < hearts else (r + c) % 2      # a lost heart is a grey ghost
    s = f"{got:3d}"; text(img, s, W - 4 * len(s) - 8, 1)
    present(img, W - 4, 6, 4)

class Game:
    def __init__(s, seed=1):
        s.rng = random.Random(seed); s.s = 0.0; s.px = 0.0; s.vx = 0.0
        s.hearts = HEARTS; s.got = 0; s.hit = 0; s.flash = 0
        s.gifts = []; s.next_gift = 8.0
        s.snow = [(s.rng.randrange(W), s.rng.randrange(H), s.rng.choice((1, 2))) for _ in range(18)]
        s.over = False
    def step(s, steer):
        if s.over: return
        s.s += SPEED
        # the bend throws Santa to the outside: lateral push against the curve, plus steering
        s.vx += -THROW * curve(s.s + ZP) + 0.02 * steer
        s.vx *= 0.88; s.px += s.vx
        lim = TW - HALF
        if abs(s.px) > lim:
            s.px = math.copysign(lim, s.px); s.vx = -0.6 * s.vx - math.copysign(0.05, s.px)
            if s.hit == 0: s.hearts -= 1; s.hit = 12
        s.hit = max(0, s.hit - 1); s.flash = max(0, s.flash - 1)
        while s.next_gift < s.s + 20:
            s.gifts.append([s.next_gift, s.rng.uniform(-TW + 0.6, TW - 0.6)]); s.next_gift += s.rng.uniform(4, 9)
        keep = []
        for g in s.gifts:
            z = g[0] - s.s
            if z < ZP:
                if abs(g[1] - s.px) < HALF + 0.35: s.got += 1; s.flash = 6
                continue
            keep.append(g)
        s.gifts = keep
        s.snow = [((x + s.rng.choice((-1, 0, 1))) % W, (y + sp) % H, sp) for x, y, sp in s.snow]
        if s.hearts <= 0: s.over = True
    def draw(s):
        img = trench(s.s)
        for x, y, _ in s.snow:                                  # snow shows in the black sky only
            if img[y, x] == 1 and y > 7: img[y, x] = 0
        for g in sorted(s.gifts, key=lambda g: -g[0]):
            z = g[0] - s.s
            if z > 14 or z < 0.5: continue
            xf = ring_xf(s.s, z); x, y = proj(xf, g[1], -TD)
            present(img, x, y, xf[0] * 0.5)
        xf = ring_xf(s.s, ZP); x, y = proj(xf, s.px, -TD)
        if not (s.hit and s.hit % 4 < 2):                       # flicker after a crash
            blit(img, SP.INK, SP.SOLID, int(round(x - SP.W / 2)), int(round(y - SP.INK.shape[0] + 2)))
        hud(img, s.hearts, s.got)
        if s.flash:
            text(img, "+1", int(x) - 3, int(y) - 30, ink=0 if s.flash % 2 else 1)
        if s.over:
            img[24:40, 12:84] = 1; text(img, "GAME OVER", 30, 27); text(img, f"{s.got} PRESENTS", 26, 33)
        return img

def bot(g):
    """Aim for the nearest present ahead, leaning into bends; a little sloppy so it does crash."""
    ahead = [x for z, x in g.gifts if 0 < z - g.s < 9]
    want = ahead[0] if ahead else 0.0
    want += 6 * THROW * curve(g.s + ZP)                              # pre-lean against the throw
    d = want - g.px - 3 * g.vx
    if g.rng.random() < 0.12: return g.rng.choice((-1, 1))
    return 1 if d > 0.15 else -1 if d < -0.15 else 0

if __name__ == "__main__":
    from PIL import Image
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "santa-model.gif")
    g = Game(); frames = []
    for n in range(int(os.environ.get("FRAMES", 600))):
        g.step(bot(g)); frames.append(g.draw())
        if g.over and len(frames) > 0 and frames[-1] is not None:
            for _ in range(25): frames.append(g.draw())
            break
    print(f"{len(frames)} frames, {g.got} presents, {g.hearts} hearts left")
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frames]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0)
    Image.fromarray(np.hstack([np.where(frames[i], 40, 200).astype(np.uint8) for i in (60, 150, 240, 330)])).resize((4 * 288, 192), Image.NEAREST).save(out.replace(".gif", ".png"))

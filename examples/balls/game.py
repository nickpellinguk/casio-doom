"""Ball Blaster: the bouncing balls as a shooting game, as an integer model the native build matches exactly.

A crosshair sits in the middle of the screen; EXE fires. A shot that hits a ball (the frontmost under the
crosshair's centre pixel) blows it up; once the blast is over the ball comes back at the left or right edge at a
random point of its bounce, and every ball gets 1/64 faster. Round n: shoot 9 + n balls in 20 seconds; three misses in a row end the game.
The speed carries over from round to round; a new game starts slow again.

Integer state, as the calculator keeps it
  ball      x (8.8 px, 0..81), direction, phase (8.8, the high byte indexes the ball's height table), and speeds
            vx and dp (8.8). Height table YT[i][phase] = the ball's top row.
  rng       a 16-bit LFSR, stepped once a frame (and twice more on each respawn: side, phase)
  timer     seconds left and frames to the next second (20 a second)
Screens: TITLE (EXE starts), INTRO (2 s), PLAY, CLEAR (2 s), OVER (EXE to the title).

    python3 examples/balls/game.py [game.gif]     a scripted game
"""
import os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M

W, H, R, FLOOR, FPS = M.W, M.H, M.R, M.FLOOR, M.FPS
N = len(M.BALLS)
XMAX = W - 2 * R - 1                                    # 81: a ball's left column runs 0..XMAX
REST = FLOOR - 2 * R - 1                                # 45: a resting ball's top row
CX, CY = 47, 31                                         # the crosshair's centre
EXN = 8                                                 # blast frames
SECONDS, INTRO = 20, 40
MISSES = 3                                              # misses in a row that end the game
TITLE, INTRO_S, PLAY, CLEAR, OVER = range(5)

YT = [[REST - round(M.HEIGHTS[i] * (1 - (2 * p / 256 - 1) ** 2)) for p in range(256)] for i in range(N)]
VX0 = [round(256 * XMAX * 2 * b[1] / M.LOOP) for b in M.BALLS]
DP0 = [round(65536 * b[2] / M.LOOP) for b in M.BALLS]
X0 = [M.place(i, 0)[0] for i in range(N)]
DIR0 = [0 if (b[3] % 1) < 0.5 else 1 for b in M.BALLS]
P0 = [int(b[4] * 256) << 8 for b in M.BALLS]
DISK = M.SPRITES[0][1]                                  # every ball's mask (15 x 15)


def blast(k, r=R):
    """Blast frame k (0..EXN-1) as (ink, mask), 15 x 15: a black flash, then 12 sparks flying out and thinning."""
    n = 2 * r + 1
    ink = np.zeros((n, n), bool)
    if k < 2:
        y, x = np.mgrid[0:n, 0:n] - r
        ink = x * x + y * y <= (3 + 2 * k) ** 2
        return ink, ink
    d = 1.5 + 0.85 * k
    for j in range(12):
        a = 2 * np.pi * (j + 0.5 * (k % 2)) / 12
        px, py = r + d * np.cos(a), r + d * np.sin(a)
        for dx, dy in ([(0, 0), (1, 0), (0, 1), (1, 1)] if k < 5 else [(0, 0)]):
            xi, yi = int(round(px)) + dx, int(round(py)) + dy
            if 0 <= xi < n and 0 <= yi < n: ink[yi, xi] = True
    return ink, ink


BLASTS = [blast(k) for k in range(EXN)]

# ---------------------------------------------------------------- the font: 3 x 5, a cell 4 columns wide
GLYPHS = {
    " ": "000000000000000", "!": "010010010000010",
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001010010",
    "8": "111101111101111", "9": "111101111001111",
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011", "D": "110101101101110",
    "E": "111100110100111", "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "K": "101101110101101", "L": "100100100100111", "M": "101111111101101",
    "N": "110101101101101", "O": "010101101101010", "P": "110101110100100", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111", "V": "101101101101010",
    "W": "101101111111101", "X": "101101010101101", "Y": "101101010010010",
}
CHARS = "".join(GLYPHS)


def glyph(ch):
    """The glyph's 4 columns x 8 rows (rows 1-5 hold it)."""
    g = np.zeros((8, 4), bool)
    bits = GLYPHS[ch]
    for r in range(5):
        for c in range(3): g[1 + r, c] = bits[3 * r + c] == "1"
    return g


def text(img, band, x, s):
    for k, ch in enumerate(s):
        img[8 * band:8 * band + 8, x + 4 * k:x + 4 * k + 4] = glyph(ch)


def centre(s):
    return (W - 4 * len(s) + 1) // 2


def num(n, width):
    s = str(n)
    return " " * (width - len(s)) + s


SCREENS = {                                             # (band, text); {r} round, {m} balls, {s} score
    TITLE: [(1, "BALL BLASTER"), (3, "SHOOT THE BALLS"), (4, "BEFORE TIME RUNS OUT"), (5, "3 MISSES AND YOU LOSE"), (6, "PRESS EXE")],
    INTRO_S: [(2, "ROUND {r}"), (4, "SHOOT {m} BALLS"), (5, "IN 20 SECONDS")],
    CLEAR: [(3, "ROUND {r} CLEAR!")],
    OVER: [(1, "GAME OVER"), (3, "ROUND {r}"), (4, "SCORE {s}"), (6, "PRESS EXE")],
}
NUMW = {"r": 2, "m": 2, "s": 3}                         # digits a number takes (leading spaces)


def rng_step(h, l):
    c1 = h & 1
    h, c = h >> 1, l & 1
    l = (l >> 1) | (c1 << 7)
    if c: h ^= 0xB4
    return h, l


class Ball:
    def __init__(s, i):
        s.i, s.vx, s.dp = i, VX0[i], DP0[i]
        s.reset()

    def reset(s):
        s.x, s.dir, s.p, s.ex, s.exx, s.exy = X0[s.i] << 8, DIR0[s.i], P0[s.i], 0, 0, 0

    @property
    def y(s): return YT[s.i][s.p >> 8]

    def move(s):
        if s.dir == 0:
            s.x += s.vx
            if s.x >> 8 >= XMAX: s.x, s.dir = XMAX << 8, 1
        else:
            s.x -= s.vx
            if s.x < 0: s.x, s.dir = 0, 0
        s.p = (s.p + s.dp) & 0xFFFF


class Game:
    def __init__(g):
        g.state, g.prev, g.h, g.l = TITLE, 0, 0xAC, 0xE1
        g.balls = [Ball(i) for i in range(N)]
        g.round = g.score = g.left = g.tleft = g.fr = g.wait = g.miss = 0

    def rng(g):
        g.h, g.l = rng_step(g.h, g.l)
        return g.l

    def step(g, key):
        """One frame with EXE held (key = 1) or not; returns the screen (True = ink)."""
        fire = key and not g.prev
        g.prev = key
        g.rng()
        st = g.state
        if st == TITLE:
            img = g.screen(TITLE)
            if fire:
                g.round, g.score, g.state, g.wait = 1, 0, INTRO_S, INTRO
                for b in g.balls: b.vx, b.dp = VX0[b.i], DP0[b.i]
            return img
        if st in (INTRO_S, CLEAR):
            img = g.screen(st)
            g.wait -= 1
            if not g.wait:
                if st == CLEAR: g.round += 1; g.state, g.wait = INTRO_S, INTRO
                else:
                    g.state, g.left, g.tleft, g.fr, g.miss = PLAY, 9 + g.round, SECONDS, FPS, 0
                    for b in g.balls: b.reset()
            return img
        if st == OVER:
            img = g.screen(OVER)
            if fire: g.state = TITLE
            return img
        if fire:                                        # PLAY
            for i in reversed(M.ORDER):
                b = g.balls[i]
                if b.ex: continue
                u, v = (CX - (b.x >> 8)) & 255, (CY - b.y) & 255
                if u <= 2 * R and v <= 2 * R and DISK[v, u]:
                    b.ex, b.exx, b.exy = EXN, b.x >> 8, b.y
                    g.left -= 1; g.score += 1; g.miss = 0
                    for c in g.balls: c.vx += c.vx >> 6; c.dp += c.dp >> 6
                    break
            else: g.miss += 1
        for b in g.balls:
            if not b.ex: b.move()
        img = g.draw()
        for b in g.balls:
            if b.ex:
                b.ex -= 1
                if not b.ex:
                    b.dir = g.rng() & 1
                    b.x = (XMAX << 8) if b.dir else 0
                    b.p = g.rng() << 8
        g.fr -= 1
        if not g.fr: g.fr = FPS; g.tleft -= 1
        if not g.left: g.state, g.wait = CLEAR, INTRO
        elif not g.tleft or g.miss == MISSES: g.state = OVER
        return img

    def screen(g, st):
        img = M.frame_bg()
        for band, s in SCREENS[st]:
            x = centre(s.replace("{r}", "rr").replace("{m}", "mm").replace("{s}", "sss"))
            for k, w in NUMW.items():
                s = s.replace("{" + k + "}", num({"r": g.round, "m": 9 + g.round, "s": g.score}[k], w))
            text(img, band, x, s)
        return img

    def draw(g):
        img = M.frame_bg()
        for b in g.balls:
            if b.ex: continue
            w = M.shadow_w(REST - b.y)
            cx = (b.x >> 8) + R
            img[FLOOR, cx - w:cx + w + 1:2] = True
        for i in M.ORDER:
            b = g.balls[i]
            ink, m = (BLASTS[EXN - b.ex] if b.ex else M.SPRITES[i])
            x, y = (b.exx, b.exy) if b.ex else (b.x >> 8, b.y)
            sub = img[y:y + 2 * R + 1, x:x + 2 * R + 1]
            sub[m] = ink[m]
        for dy in (-3, -2, -1, 1, 2, 3): img[CY + dy, CX] ^= True
        for dx in (-3, -2, -1, 1, 2, 3): img[CY, CX + dx] ^= True
        text(img, 0, 1, num(g.tleft, 2))
        text(img, 0, W - 8, num(g.left, 2))
        text(img, 0, 42, "X" * g.miss + " " * (MISSES - 1 - g.miss))
        return img


def script(n=1400, seed=5):
    """EXE per frame for a demo game: start, then fire whenever a ball is about to cross the crosshair, with
    the odd stray shot; from round 4 it hammers EXE and loses to three misses, then starts again."""
    g, keys = Game(), []
    rnd = np.random.default_rng(seed)
    for t in range(n):
        k = 0
        if g.state in (TITLE, OVER): k = int(t % 40 in (20, 21))
        elif g.state == PLAY and not g.prev:
            for b in g.balls:
                if not b.ex:
                    u, v = CX - (b.x >> 8), CY - b.y
                    if 3 <= u <= 11 and 3 <= v <= 11 and rnd.random() < 0.6: k = 1
            if t % 97 == 50: k = 1                      # a stray shot now and then
            if g.round >= 4 and t % 8 == 0: k = 1       # then hammering EXE, which loses
        keys.append(k)
        g.step(k)
    return keys


def run(keys):
    g = Game()
    return [g.step(k) for k in keys]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "game.gif")
    fr = run(script())
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fr]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0)
    print(f"wrote {out}: {len(fr)} frames")

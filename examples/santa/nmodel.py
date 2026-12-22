"""Santa's Skidoo Run: the integer model of the native build (native.py checks the calculator against it,
pixel for pixel).

The trench is the trench demo's (examples/trench/player.py): per frame a stream gives each ring's bend
offset, the calculator places the rings, toggles the panels' edges and XOR-fills them. Here the path only
bends left and right (no roll, no dips) and loops every NFR frames. The stream also carries, per frame,
the screen column of the trench centre at Santa's depth, the bend's throw, and the centre column of rings
2-8 (where presents sit).

The game, all integers:
  rounds      round r: collect 9 + r presents in 30 s (TPS ticks a second); a box before each round
              (GET READY; EXE starts it; the HUD shows the round and the target), at most round 9;
              Santa starts each round in the middle of the screen; time up ends the game, and EXE goes
              back to the title page, which then shows the high score (a score: every present of the game)
  title       the name, Santa turning round on his skidoo, PRESS EXE (and HI SCORE after a game) in turn;
              EXE starts round 1
  sp          speed in quarter frames a tick, cruising at SP0; a wall stops him, and he picks up speed
              again by one a tick after the spin; bends throw harder the faster he goes
  px, vx      Santa's offset from the trench centre and his speed, in 1/16 pixel at his depth
  each tick   vx += throw * sp/4 + steer * ACC;  vx -= vx >> 3;  px += vx;  a wall stops him dead
              (sp = vx = 0) and spins him round for SPINT ticks, no control meanwhile
  presents    ring r (of the loop's 48) holds GIFT[r]: none or a lane, each a lane over at most from
              the last; one is collected as its ring passes Santa if |px - lane| < CATCH
Pictures: the trench, then the presents far to near, Santa (back, side, front, side while spinning),
the HUD (round and seconds left; presents got and needed), the box.
"""
import math, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "trench"), os.path.join(HERE, os.pardir, "minibox")]
import trench as T
_argv = sys.argv; sys.argv = sys.argv[:1]
import player as P
sys.argv = _argv
import shell as SH
import sprite as SP

W, H = 96, 64
NFR = P.NFR                         # 192 frames: 48 ring steps of 4
NRING = P.NRING
LOOP = NFR * T.SPEED                # the path's period, in trench units
ZP = 2.0                            # Santa's depth
KZ = T.FOCAL / ZP                   # pixels a trench unit at his depth
ACC, CATCH = 7, 13 * 16
GTHROW = 70.0                       # throw per unit of curvature, 1/16 px a tick
LANES = [0, -22, -11, 0, 11, 22]    # lane 1-5 in 1/16 trench units (0: no present)
SANTA_BOT = 60                      # Santa's lowest row
K_L, K_R, K_EXE = 1, 2, 16

def bend(s):
    w = 2 * math.pi / LOOP
    return 6.0 * math.sin(w * s) + 0.45 * math.sin(3 * w * s + 1.0)

def curve(s, h=0.25): return (bend(s + h) - 2 * bend(s) + bend(s - h)) / (h * h)

TILT = 0.13                         # the steepest bank, in radians


def bank(s):
    """The trench's roll at s: leaning into the bend, by its curvature (Santa stays upright)."""
    w = 2 * math.pi / LOOP
    return -TILT * (6 * math.sin(w * s) + 4.05 * math.sin(3 * w * s + 1)) / 10


def frame_data(n):
    """(ph, parity, [(a, ox, oy)] per ring) for frame n: the trench player's stream, bends only."""
    s0 = (n % NFR) * T.SPEED; ph = n % 4; h = 0.05
    x0 = bend(s0); dx0 = (bend(s0 + h) - x0) / h
    rings = []
    for z in P.zs(ph):
        ox = bend(s0 + z) - x0 - dx0 * z
        a = round(bank(s0 + z) / (2 * math.pi) * 256) & 0xFF
        rings.append((a, max(-120, min(120, round(ox * 16))), 0))
    return ph, ((n % NFR) // 4 - 1) & 1, rings

P.frame_data = frame_data           # the trench player's reference now draws this path
KW, KT, KD, KO = P.slot_tables()

def bx_of(k, ox): return ((KO[k] * ((ox & 0xFF) ^ 0x80)) >> 4) + 48 - 8 * KO[k]

def extras(n):
    """Santa's centre column, the throw, and the centre column of rings 2-8."""
    s0 = (n % NFR) * T.SPEED; h = 0.05; x0 = bend(s0); dx0 = (bend(s0 + h) - x0) / h
    sx = 48 + round(KZ * (bend(s0 + ZP) - x0 - dx0 * ZP))
    thr = max(-127, min(127, round(-GTHROW * curve(s0 + ZP))))
    ph, _, rings = frame_data(n)
    bx = [bx_of(ph * 16 + i, rings[i][1]) for i in range(2, 9)]
    for v in [sx] + bx: assert -128 <= v < 128 + 96
    return sx, thr, bx

def gift_table(seed=7):
    rng = random.Random(seed); g = [0] * (NFR // 4); r = 6
    lane = 3
    while r < len(g) - 1:
        g[r] = lane; r += rng.randint(2, 3)
        lane = max(1, min(5, lane + rng.choice((-1, 0, 1))))   # the next one a lane over at most
    return g

GIFT = gift_table()
LANEPX = [round(l * KZ) for l in LANES]       # a lane at Santa's depth, 1/16 px

# ---------------------------------------------------------------- sprites: (ink, solid), top-left origin

def present_sprite(s):
    """A present s pixels square: black box, white rim and ribbon, a white bow on top when big."""
    ink = np.zeros((s + 4, s + 2), np.uint8); sol = np.zeros_like(ink, bool)
    for r in range(-1, s + 1):
        for c in range(-1, s + 1):
            edge = r in (-1, s) or c in (-1, s); rib = s >= 5 and (r == s // 2 or c == s // 2)
            ink[r + 3, c + 1] = 0 if edge or rib else 1; sol[r + 3, c + 1] = True
    if s >= 5:
        for c in (-1, 1): sol[0, s // 2 + 1 + c] = True
    return ink, sol

def gift_size(k): return max(2, min(10, round(KO[k] * 0.45)))
GSPR = {s: present_sprite(s) for s in range(2, 11)}
def gift_place(k, lane, bx, a=0):
    """(left column, top row, size) of a present on ring slot k, on the floor rolled by a."""
    s = gift_size(k); ink, _ = GSPR[s]
    sn, cs = P.sb(P.TRIG[a]), P.sb(P.TRIG[a + 64])
    lx = KO[k] * LANES[lane]
    gx = bx + round(lx * cs / 1024 + KD[k] * sn / 32)
    fy = 30 + round(KD[k] * cs / 32 - lx * sn / 1024)
    return gx - ink.shape[1] // 2, fy - ink.shape[0] + 1, s

def glyph(ch):
    g = np.zeros((5, 3), bool)
    for cx, col in enumerate(SH.glyph_cols(ch)):
        for r in range(5): g[r, cx] = col >> r & 1
    return g

def text_sprite(lines, w, h):
    """White text on a black box, w x h, lines centred."""
    ink = np.ones((h, w), np.uint8); sol = np.ones((h, w), bool)
    for i, s in enumerate(lines):
        x = (w - (4 * len(s) - 1)) // 2; y = 2 + 7 * i
        for ch in s:
            ink[y:y + 5, x:x + 3][glyph(ch)] = 0; x += 4
    return ink, sol

BOXX, BOXY, BOXW, BOXH = 12, 24, 72, 16

def need(r): return 9 + r

def box_for(g):
    return BOXES.get(g.state)

BOXES = {}                          # filled once READY and OVER exist

HUD_L = (24, 0)                     # round and seconds left: 24 columns from column 0
HUD_R = (20, 76)                    # presents got / needed: 20 columns from column 76

def hud_text(text, w):
    ink = np.ones((7, w), np.uint8)
    for j, ch in enumerate(text):
        if ch != " ": ink[1:6, 1 + 4 * j:4 + 4 * j][glyph(ch)] = 0
    return ink

def hud_left(g): return hud_text(f"R{g.round}{-(-g.t // TPS):3d}", HUD_L[0])
def hud_right(g): return hud_text(f"{g.got:2d}/{need(g.round):2d}"[-5:], HUD_R[0])

# ---------------------------------------------------------------- the game

READY, RUN, OVER, TITLE = 0, 1, 2, 3
TPS = 4                             # ticks a second (the calculator runs at about 4.4)
TIME = 30 * TPS
BOXES.update({READY: text_sprite(["GET READY", "PRESS EXE"], BOXW, BOXH),
              OVER: text_sprite(["TIME UP", "PRESS EXE"], BOXW, BOXH)})
SP0 = int(os.environ.get("SANTA_SP", 6))   # cruising speed in quarter frames a tick: 4 is a frame a tick
SPINT = 8                           # ticks of spinning after a wall

class Game:
    def __init__(s): s.reset()
    def reset(s):
        s.round = 1; s.n = 0; s.new_round(); s.state = TITLE; s.spin = 0
        if not hasattr(s, "total"): s.total = 0; s.best = 0; s.played = False
    def new_round(s):
        s.state = READY; s.px = PX0[s.n]; s.vx = 0; s.sp = SP0; s.q = 0; s.got = 0; s.spin = 0; s.t = TIME
    def tick(s, keys):
        if s.state == TITLE:
            s.spin += 1
            if keys & K_EXE: s.total = 0; s.new_round()
            return
        if s.state == OVER:
            if keys & K_EXE: s.reset()
            return
        if s.state == READY:
            if keys & K_EXE: s.state = RUN
            return
        if s.spin:
            s.spin -= 1
        else:
            if s.sp < SP0: s.sp += 1                                 # back up to speed after a spin
            steer = (1 if keys & K_R else 0) - (1 if keys & K_L else 0)
            s.vx += ((EXTRA[s.n][1] * s.sp) >> 2) + steer * ACC
        s.vx -= s.vx >> 3
        s.px += s.vx
        if s.px > LIM or s.px < -LIM:
            s.px = LIM if s.px > 0 else -LIM
            s.vx = 0; s.sp = 0; s.spin = SPINT
        s.q += s.sp
        while s.q >= 4:
            s.q -= 4
            if s.n % 4 == 3:
                lane = GIFT[(s.n // 4 + 2) % len(GIFT)]
                if lane and abs(s.px - LANEPX[lane]) < CATCH: s.got += 1; s.total = min(999, s.total + 1)
            s.n = (s.n + 1) % NFR
        s.t -= 1
        if s.got >= need(s.round): s.round = min(9, s.round + 1); s.new_round()
        elif s.t == 0: s.state = OVER; s.played = True; s.best = max(s.best, s.total)
    def santa_left(s):
        return EXTRA[s.n][0] + (s.px >> 4) - SP.W // 2

LIM = round((T.TW * KZ - SP.W // 2 - 1) * 16)
EXTRA = [extras(n) for n in range(NFR)]
PX0 = [(48 - e[0]) * 16 for e in EXTRA]          # a round starts with Santa in the middle of the screen

def comp(img, ink, sol, x, y):
    h, w = ink.shape
    for r in range(h):
        for c in range(w):
            if sol[r, c] and 0 <= x + c < W and 0 <= y + r < H: img[y + r, x + c] = ink[r, c]

def gifts_drawn(n):
    """The presents in view at frame n, far to near: (left, top, size)."""
    ph = n % 4; out = []
    _, _, bx = EXTRA[n]; rings = frame_data(n)[2]
    for i in range(8, 1, -1):
        if i == 2 and ph == 3: continue
        lane = GIFT[(n // 4 + i) % len(GIFT)]
        if lane: out.append(gift_place(ph * 16 + i, lane, bx[i - 2], rings[i][0]))
    return out

def big_text(img, text, y):
    """Black text at twice size, centred, on row y."""
    x = (W - (8 * len(text) - 2)) // 2
    for ch in text:
        if ch != " ": img[y:y + 10, x:x + 6][np.kron(glyph(ch), np.ones((2, 2), bool))] = 1
        x += 8

def small_text(img, text, y):
    x = (W - (4 * len(text) - 1)) // 2
    for ch in text:
        if ch != " ": img[y:y + 5, x:x + 3][glyph(ch)] = 1
        x += 4

_r = random.Random(12)
FLAKES = [(_r.randint(2, 93), _r.randint(0, 63), 1 + i // 8) for i in range(16)]   # x, y, rows a tick
WOB = [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0]                        # the drift, by tick

def snow(img, spin):
    """Snowflakes, one black pixel each, falling 1 or 2 rows a tick and drifting from side to side."""
    for i, (x, y, v) in enumerate(FLAKES):
        img[(y + spin * v) & 63, x + WOB[(spin + 3 * i) & 15]] = 1

def title(g):
    """White page: the name at twice size, falling snow, Santa turning round on his skidoo, PRESS EXE (blinking)."""
    img = np.zeros((H, W), np.uint8)
    big_text(img, "SANTA'S", 2); big_text(img, "SKIDOO RUN", 14)
    img[50, 34:62] = 1                                         # a shadow line
    snow(img, g.spin & 255)
    ink, sol = SP.SPIN[g.spin // 2 % 4]
    comp(img, ink, sol, 48 - SP.W // 2, 50 - ink.shape[0])
    if g.spin & 4: small_text(img, "PRESS EXE", 56)
    elif g.played: small_text(img, f"HI SCORE{g.best:4d}", 56)
    return img

def draw(g):
    if g.state == TITLE: return title(g)
    img = P.reference(g.n).astype(np.uint8)
    for x, y, sz in gifts_drawn(g.n): comp(img, *GSPR[sz], x, y)
    ink, sol = SP.SPIN[(g.spin + 3) // 2 % 4 if g.spin else 0]   # a full turn and a bit, ending facing away
    comp(img, ink, sol, g.santa_left(), SANTA_BOT - ink.shape[0] + 1)
    img[0:7, 0:HUD_L[0]] = hud_left(g)
    img[0:7, HUD_R[1]:HUD_R[1] + HUD_R[0]] = hud_right(g)
    bx = box_for(g)
    if bx: comp(img, *bx, BOXX, BOXY)
    return img

def bot_keys(g, rng):
    """A stand-in player: heads for the next present, eases off on sharp bends, sloppy now and then."""
    if g.state == TITLE: return K_EXE if g.spin > 30 else 0
    if g.state != RUN: return K_EXE if rng.random() < 0.15 else 0
    want = 0
    for i in range(2, 9):
        lane = GIFT[(g.n // 4 + i) % len(GIFT)]
        if lane: want = LANEPX[lane]; break
    thr = (EXTRA[g.n][1] * g.sp) >> 2
    d = want - g.px - 4 * g.vx - 6 * thr
    k = K_R if d > 40 else K_L if d < -40 else 0
    if rng.random() < 0.06: k = rng.choice((K_L, K_R, 0))
    return k

if __name__ == "__main__":
    from PIL import Image
    g = Game(); rng = random.Random(3); frames = []; keys = []
    for t in range(int(os.environ.get("TICKS", 600))):
        k = bot_keys(g, rng); keys.append(k); g.tick(k); frames.append(draw(g))
    print(f"{len(frames)} ticks, {g.got} presents, round {g.round}, LIM {LIM}, throw max {max(abs(e[1]) for e in EXTRA)}")
    out = os.path.join(HERE, "santa-nmodel.gif")
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frames]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)

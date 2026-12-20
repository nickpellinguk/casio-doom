"""Binface Karate, the calculator's version: game.py cut down to bytes, as the native code runs it.

This is the reference the native build must match tick for tick and pixel for pixel: integer
positions, byte probabilities, one 16-bit random generator (a Galois LFSR, one step per call), the
frame buffer in the LCD's own layout, and the sprite, font and title data exactly as they go into ROM.

Frame buffer: 8 bands of STRIDE bytes; band b, screen column x is at 128-byte... FB[b][XOFF + x]. A
byte is one column of 8 rows in the LCD's bit order (rows 0-3 in the low nibble, 4-7 in the high,
most significant bit first). Columns either side of the screen are guards that sprites may spill into.

Keys (bits): LEFT 1, RIGHT 2, UP 4, DOWN 8, EXE 16, SHIFT 32, digit 1 64, digit 2 128, digit 3 256.
    LEFT/RIGHT walk; EXE punch; UP high kick; DOWN low kick; SHIFT block; 1-3 pick a reply; EXE starts.
"""
import numpy as np
import model as M, heads as Hd, slug as SL, game as G, sprites as SP
import shell as SH

W, H = 96, 64
STRIDE, XOFF = 160, 32
BIT = [0x08, 0x04, 0x02, 0x01, 0x80, 0x40, 0x20, 0x10]
K_L, K_R, K_U, K_D, K_EXE, K_SH, K_1, K_2, K_3 = 1, 2, 4, 8, 16, 32, 64, 128, 256

ST, W1, W2, PUNCH, HIGH, LOW, BLOCK, HIT, SPIN, DOWN = range(10)
POSES = SP.POSES                               # in that order
MOVE_POSE = {1: PUNCH, 2: HIGH, 3: LOW}
SU = {1: 1, 2: 2, 3: 2}; DUR = {1: 4, 2: 6, 3: 5}; HIGHMOVE = {1: True, 2: True, 3: False}
C_REACH = {1: 24, 2: 27, 3: 26}; C_DMG = {1: 8, 2: 12, 3: 8}
GAP = 18
SHOW, PICK, SAY = 18, 24, 14
MARKS = [75, 45, 20]
POPLIFE = 8

OPP = [  # speed, attack, block (of 256), move table (8), damage (punch, high, low), reach, name, tag, cast name
    dict(speed=1, attack=26, block=77, moves=[1, 1, 1, 1, 1, 2, 2, 3], dmg=(8, 12, 8), reach=(22, 24, 23)),
    dict(speed=2, attack=41, block=38, moves=[1, 1, 1, 2, 2, 2, 3, 3], dmg=(9, 13, 9), reach=(22, 24, 23)),
    dict(speed=1, attack=36, block=115, moves=[1, 1, 2, 3, 3, 3, 3, 3], dmg=(9, 13, 9), reach=(22, 24, 23)),
    dict(speed=1, attack=51, block=64, moves=[1, 1, 1, 2, 2, 2, 3, 3], dmg=(11, 17, 11), reach=(24, 27, 26)),
]
for o, g in zip(OPP, G.OPPONENTS): o.update(name=g["name"], tag=g["tag"], bites=g["bites"])
CAST = ["COUNT", "TORY BOY", "BORIS", "ANDY", "NIGEL"]
KINDS = list(G.COUNTERS)                       # PROMISE SMEAR SLOGAN U-TURN; reply kinds in the same order
REPLY_KINDS = [G.COUNTERS[k] for k in KINDS]

T_TITLE, T_FIGHT, T_SB, T_KO, T_WALK, T_END = range(6)

# the victory speech, a page every PAGE ticks; the last waits for EXE
PAGE = 40
ENDING = [
    ["  THE ESTABLISHMENT", "    HAS BEEN BINNED.", ""],
    ["COUNT BINFACE:", "well. that went rather", "well, didn't it?"],
    ["the establishment has", "been collected, sorted", "and left at the kerb."],
    ["i shall be gracious in", "victory. and modest.", "chiefly modest."],
    ["thank you, listeners.", "and now, the shipping", "forecast.     EXE"],
]
assert all(len(l) <= 23 for p in ENDING for l in p)


# ---------------------------------------------------------------- the random generator
class RNG:
    def __init__(s, v=0xACE1): s.v = v

    def __call__(s):
        lsb = s.v & 1; s.v >>= 1
        if lsb: s.v ^= 0xB400
        return s.v & 0xFF


def mod3(v):
    while v >= 3: v -= 3
    return v


# ---------------------------------------------------------------- state and rules
class Fighter:
    def __init__(s):
        s.x = s.hp = s.pose = s.move = s.t = s.stun = s.block = s.walk = 0
        s.pop = ""; s.pl = 0                       # the damage number floating over it, and its life


class Game:
    def __init__(s):
        s.mode = T_TITLE; s.t = 0; s.rng = RNG(); s.title_ticks = 0
        s.c, s.f = Fighter(), Fighter()
        s.scroll = 0; s.round = 0
        s.mi = 0; s.quiet = 0; s.nb = 0; s.bstart = 0
        s.sk = 0; s.kind = 0; s.opts = [0, 0, 0]; s.right = 0; s.chosen = 255
        s.end = 0; s.ko_won = 0

    # -- setup
    def start_fight(s):
        s.mode = T_FIGHT; s.t = 0
        s.c.hp = s.f.hp = 100; s.f.x = 120
        for p in (s.c, s.f): p.move = p.stun = p.block = 0; p.pose = ST
        s.mi = 0; s.quiet = 0; s.nb = 0; s.bstart = s.rng() & 3
        s.c.pl = s.f.pl = 0

    # -- moves
    def winding(s, p):
        return p.move and p.t < SU[p.move]

    def start(s, p, m):
        if not (p.move or p.stun or p.block) and p.hp: p.move, p.t = m, 0

    def act(s, p, q, is_count):
        if p.stun:
            p.stun -= 1; p.pose = HIT if p.hp else DOWN; return
        if not p.hp: p.pose = DOWN; return
        if p.move:
            m = p.move
            p.pose = MOVE_POSE[m] if p.t >= SU[m] else ST
            if p.t == SU[m]:
                o = OPP[s.round]
                reach = C_REACH[m] if is_count else o["reach"][m - 1]
                dmg = C_DMG[m] if is_count else o["dmg"][m - 1]
                blocked = q.block and HIGHMOVE[m]
                d = q.x - p.x if q.x > p.x else p.x - q.x
                if d <= reach and not blocked and q.hp:
                    q.hp = q.hp - dmg if q.hp > dmg else 0
                    q.stun = 3; q.move = 0; q.pop = f"-{dmg}"; q.pl = POPLIFE
                    if is_count: q.x = q.x + 3 if q.x < 117 else 120
                    else: q.x = q.x - 3 if q.x > 11 else 8
            p.t += 1
            if p.t >= DUR[m]: p.move = 0
            return
        if p.block: p.block -= 1; p.pose = BLOCK; return
        if p.walk: p.pose = W1 if (p.x >> 2) & 1 else W2; p.walk = 0
        else: p.pose = ST

    def busy(s, p): return p.move or p.stun or p.block or not p.hp

    # -- the player and the AI
    def control(s, k):
        c, f = s.c, s.f
        if s.busy(c): return
        if k & K_SH: c.block = 1; return
        if k & K_EXE: s.start(c, 1); return
        if k & K_U: s.start(c, 2); return
        if k & K_D: s.start(c, 3); return
        if k & K_L and c.x >= 10: c.x -= 2; c.walk = 1
        elif k & K_R and c.x < 50 and f.x - c.x >= GAP + 2: c.x += 2; c.walk = 1

    def ai(s):
        c, f, o = s.c, s.f, OPP[s.round]
        dist = f.x - c.x
        r = s.rng()
        if s.winding(c) and HIGHMOVE[c.move] and dist < 30 and r < o["block"]:
            if not s.busy(f): f.block = 4
            return
        if s.busy(f): return
        if dist > 22:
            if dist - o["speed"] >= GAP: f.x -= o["speed"]; f.walk = 1
            return
        r = s.rng()
        if r < o["attack"]: s.start(f, o["moves"][s.rng() & 7]); return
        if r >= 243 and f.x + o["speed"] <= 120: f.x += o["speed"]; f.walk = 1

    # -- soundbites
    def maybe_soundbite(s):
        c, f = s.c, s.f
        due = (s.mi < 3 and f.hp <= MARKS[s.mi]) or s.quiet > 150
        if not due or not f.hp or not c.hp or c.move or c.stun or f.move or f.stun: return
        while s.mi < 3 and f.hp <= MARKS[s.mi]: s.mi += 1
        s.kind = (s.bstart + s.nb) & 3; s.nb += 1; s.quiet = 0
        others = [k for k in range(4) if k != s.kind]
        drop = mod3(s.rng())
        wrong = [k for i, k in enumerate(others) if i != drop]
        right_id = s.kind * 3 + mod3(s.rng())
        wrong_ids = [k * 3 + mod3(s.rng()) for k in wrong]
        s.right = mod3(s.rng())
        s.opts = wrong_ids[:]; s.opts.insert(s.right, right_id)
        s.chosen = 255; s.sk = 0; s.mode = T_SB
        f.pose = SPIN; c.pose = ST

    # -- one tick
    def tick(s, k):
        s.t = (s.t + 1) & 0xFF
        for p in (s.c, s.f):
            if p.pl: p.pl -= 1
        if s.mode == T_TITLE:
            s.title_ticks = (s.title_ticks + 1) & 0xFF
            if k & K_EXE:
                s.rng = RNG(0xACE1 ^ s.title_ticks); s.round = 0; s.scroll = 0
                s.c.x = 16; s.start_fight()
            return
        if s.mode == T_FIGHT:
            s.control(k); s.ai()
            s.act(s.c, s.f, True); s.act(s.f, s.c, False)
            s.quiet = min(s.quiet + 1, 255)
            s.maybe_soundbite()
            if s.mode == T_FIGHT and (not s.f.hp or not s.c.hp): s.mode = T_KO; s.end = 0
            return
        if s.mode == T_SB:
            s.sk += 1
            if SHOW <= s.sk < SHOW + PICK and s.chosen == 255:
                for i, b in enumerate((K_1, K_2, K_3)):
                    if k & b: s.chosen = i; break
            if s.sk == SHOW + PICK + SAY:
                if s.chosen == s.right:
                    s.f.hp = s.f.hp - 30 if s.f.hp > 30 else 0; s.f.stun = 6; s.f.pop = "-30"; s.f.pl = POPLIFE
                else:
                    s.c.hp = s.c.hp - 15 if s.c.hp > 15 else 0; s.c.stun = 4; s.c.pop = "-15"; s.c.pl = POPLIFE
                s.mode = T_FIGHT
                if not s.f.hp or not s.c.hp: s.mode = T_KO; s.end = 0
            return
        if s.mode == T_KO:
            s.end += 1
            s.act(s.c, s.f, True); s.act(s.f, s.c, False)
            if s.c.hp and s.end > 12: s.c.pose = ST
            if s.end > 30:
                if not s.c.hp:
                    s.c.hp = s.f.hp = 100; s.c.x = s.c.x - 10 if s.c.x > 18 else 8
                    s.mi = 0; s.mode = T_FIGHT
                    for p in (s.c, s.f): p.stun = p.move = p.block = 0
                elif s.round == 3: s.mode = T_END; s.end = 0
                else: s.mode = T_WALK; s.end = 0
            return
        if s.mode == T_WALK:
            s.end += 1; s.scroll = s.scroll + 2 if s.scroll < 46 else s.scroll - 46
            s.c.pose = W1 if (s.end >> 1) & 1 else W2
            if s.end == 24: s.round += 1; s.start_fight()
            return
        if s.mode == T_END:
            if s.end < 255: s.end += 1
            s.c.pose = SPIN if s.end % 10 < 5 else ST
            if s.end >= PAGE * (len(ENDING) - 1) + 10 and k & K_EXE: s.mode = T_TITLE
            return


# ---------------------------------------------------------------- ROM data

def lcd_byte(col8):
    v = 0
    for r in range(8):
        if col8[r]: v |= BIT[r]
    return v


def sprite_data():
    """Per (cast, pose): header dx, groups of 4 columns, first band, band count; then per band, per
    group: 4 mask bytes (1 = keep the background) and 4 ink bytes."""
    out = {}
    for who in CAST:
        for pose in POSES:
            cover, ink = SP.capture(who, pose)
            xs = np.nonzero(cover.any(0))[0]; ys = np.nonzero(cover.any(1))[0]
            x0, x1 = int(xs[0]), int(xs[-1]); b0, b1 = int(ys[0]) // 8, int(ys[-1]) // 8
            g = -(-(x1 - x0 + 1) // 4)
            d = bytearray([(x0 - SP.X0) & 0xFF, g, b0, b1 - b0 + 1])
            for b in range(b0, b1 + 1):
                for gi in range(g):                  # each group of 4 columns: 4 mask bytes, then 4 ink
                    mk = bytearray(); ik = bytearray()
                    for x in range(x0 + 4 * gi, x0 + 4 * gi + 4):
                        cv = cover[8 * b:8 * b + 8, x] if x < W else np.zeros(8, bool)
                        iv = ink[8 * b:8 * b + 8, x] if x < W else np.zeros(8, bool)
                        mk.append(~lcd_byte(cv) & 0xFF); ik.append(lcd_byte(iv))
                    d += mk + ik
            out[who, pose] = bytes(d)
    return out


def background():
    """The street, 96 + 48 columns, band-major: BG[b][s + x] is band b of column x at scroll s."""
    img = np.zeros((H, W + 48), bool)
    full = np.zeros((H, 144), bool)
    for s in range(0, 144, 48):
        part = np.zeros((H, W), bool); M.street(part, 0)
        full[:, s:s + min(48, 144 - s)] = part[:, :min(48, 144 - s)]
    return bytes(lcd_byte(full[8 * b:8 * b + 8, x]) for b in range(8) for x in range(144))


GLYPHS = [chr(c) for c in range(32, 127)]


def font():
    """For each glyph, for each line position (rows 0, 6, 12): its 3 columns' bytes in the line's first
    band, then its 3 columns' bytes in the next band (6 bytes; 18 a glyph)."""
    out = bytearray()
    for ch in GLYPHS:
        cols = SH.glyph_cols(ch) if ch in SH.FONT else SH.glyph_cols("?")
        for y0 in (0, 6, 12):
            lo, hi = [0, 0, 0], [0, 0, 0]
            for i, c in enumerate(cols):
                b = y0 // 8
                for r in range(5):
                    if c >> r & 1:
                        y = y0 + r
                        if y // 8 == b: lo[i] |= BIT[y % 8]
                        else: hi[i] |= BIT[y % 8]
            out += bytes(lo + hi)
    return bytes(out)


def title_image():
    img = np.zeros((H, W), bool)
    def big(s, x, y):
        for ch in s:
            for cx, col in enumerate(SH.glyph_cols(ch)):
                for r in range(5):
                    if col >> r & 1: img[y + 2 * r:y + 2 * r + 2, x + 2 * cx:x + 2 * cx + 2] = True
            x += 8
    img[0:26, :] = True
    def bigw(s, x, y):
        for ch in s:
            for cx, col in enumerate(SH.glyph_cols(ch)):
                for r in range(5):
                    if col >> r & 1: img[y + 2 * r:y + 2 * r + 2, x + 2 * cx:x + 2 * cx + 2] = False
            x += 8
    bigw("BINFACE", 4, 2); bigw("KARATE", 12, 14)
    img[M.FLOOR + 1:, :] = True
    for x in range(W):
        if x % 8 < 4: img[M.FLOOR + 2, x] = False
    SP.draw(img, "COUNT", "spin", 76)
    M.text(img, "punch EXE", 2, 30); M.text(img, "kicks up/dn", 2, 36)
    M.text(img, "block SHIFT", 2, 42); M.text(img, "reply 1 2 3", 2, 48)
    M.text(img, "press EXE", 2, 56)
    return img


def image_bytes(img):
    return bytes(lcd_byte(img[8 * b:8 * b + 8, x]) for b in range(8) for x in range(W))


# ---------------------------------------------------------------- rendering (as the calculator does it)
SPR = None


def fb_new(): return [bytearray(STRIDE) for _ in range(8)]


def blit(fb, data, x):
    dx = data[0] - 256 if data[0] > 127 else data[0]
    g, b0, nb = data[1], data[2], data[3]
    p = 4
    for k in range(nb):
        row = fb[b0 + k]; c0 = XOFF + x + dx
        for gi in range(g):
            mk, ik = data[p:p + 4], data[p + 4:p + 8]; p += 8
            for i in range(4): row[c0 + 4 * gi + i] = (row[c0 + 4 * gi + i] & mk[i]) | ik[i]


FONT = None


def text(fb, s, line, x=1, mode="black"):
    """Draw s on line 0-2 (rows 0, 6, 12) from column x: mode 'black' ORs ink, 'white' clears it."""
    for i, ch in enumerate(s):
        gi = GLYPHS.index(ch) if ch in GLYPHS else GLYPHS.index("?")
        base = gi * 18 + line * 6
        for c in range(3):
            lo, hi = FONT[base + c], FONT[base + 3 + c]
            col = XOFF + x + 4 * i + c
            b = (0, 0, 1)[line]
            if mode == "black": fb[b][col] |= lo; fb[b + 1][col] |= hi
            else: fb[b][col] &= ~lo & 0xFF; fb[b + 1][col] &= ~hi & 0xFF


LINE_ROWS = [(0, 5), (6, 11), (12, 17)]


def rows_mask(y0, y1, b):
    v = 0
    for y in range(y0, y1):
        if y // 8 == b: v |= BIT[y % 8]
    return v


def band(fb, lines, hi=None, timer=None):
    for b in range(3):
        m = rows_mask(0, 17, b)
        for x in range(W): fb[b][XOFF + x] |= m
    for i, ln in enumerate(lines):
        if i == hi:
            y0, y1 = LINE_ROWS[i]
            for b in range(3):
                m = rows_mask(y0, y1, b)
                for x in range(W - 3): fb[b][XOFF + x] &= ~m & 0xFF
            text(fb, ln, i, mode="black")
        else: text(fb, ln, i, mode="white")
    if timer is not None:
        for b in range(3):
            clear = rows_mask(0, 17, b); ink = rows_mask(17 - timer, 17, b)
            for x in (W - 2, W - 1): fb[b][XOFF + x] = (fb[b][XOFF + x] & ~clear & 0xFF) | ink


def hud(fb, g):
    m = rows_mask(0, 6, 0)
    for x in range(W): fb[0][XOFF + x] &= ~m & 0xFF
    text(fb, "COUNT", 0, 1); tag = OPP[g.round]["tag"]; text(fb, tag, 0, W - 1 - 4 * len(tag))
    r1, r2, r3 = BIT[1], BIT[2], BIT[3]
    ch, fh = g.c.hp * 20 // 100, g.f.hp * 20 // 100
    for x in range(20):
        fb[0][XOFF + 22 + x] |= r1 | r3 | (r2 if x < ch else 0)
        fb[0][XOFF + 53 + x] |= r1 | r3 | (r2 if 19 - x < fh else 0)


def reply_text(i): return G.REPLIES[REPLY_KINDS[i // 3]][i % 3]


def render(g, data):
    """The frame the calculator shows for the game state g."""
    fb = fb_new()
    if g.mode == T_TITLE:
        t = data["title"]
        for b in range(8): fb[b][XOFF:XOFF + W] = t[96 * b:96 * b + 96]
        return fb
    bg = data["bg"]
    for b in range(8): fb[b][XOFF:XOFF + W] = bg[144 * b + g.scroll:144 * b + g.scroll + W]
    spr = data["spr"]
    blit(fb, spr["COUNT", POSES[g.c.pose]], g.c.x)
    show_foe = g.mode not in (T_WALK, T_END) and g.f.x <= 98
    if show_foe: blit(fb, spr[CAST[g.round + 1], POSES[g.f.pose]], g.f.x)
    for p in (g.c, g.f):                       # damage numbers rise from line 2 to line 1
        if p.pl: text(fb, p.pop, 2 if p.pl >= 5 else 1, p.x - 4)
    o = OPP[g.round]
    if g.mode == T_SB:
        k = g.sk
        if k < SHOW:
            band(fb, [f"{o['name']}: {KINDS[g.kind]}", *o["bites"][g.kind][1:]])
        elif k < SHOW + PICK:
            j = k - SHOW
            band(fb, [f"{i + 1} {reply_text(r)}" for i, r in enumerate(g.opts)],
                 hi=g.chosen if g.chosen != 255 else None, timer=17 * (PICK - j) // PICK)
        else:
            said = reply_text(g.opts[g.chosen]) if g.chosen != 255 else "..."
            band(fb, ["COUNT BINFACE:", said, "  NAILED IT!" if g.chosen == g.right else "  OOF."])
    elif g.mode == T_KO and g.end > 6:
        band(fb, ["", " BIN THERE, DONE THAT." if not g.f.hp else "  THE COUNT IS BINNED."])
    elif g.mode == T_END:
        band(fb, ENDING[min(g.end // PAGE, len(ENDING) - 1)])
    elif g.mode == T_FIGHT and g.t < 8:
        band(fb, ["", f"   ROUND {g.round + 1}: {o['name']}"])
    elif g.mode != T_WALK:
        hud(fb, g)
    return fb


def to_image(fb):
    img = np.zeros((H, W), bool)
    for b in range(8):
        for x in range(W):
            v = fb[b][XOFF + x]
            for r in range(8): img[8 * b + r, x] = bool(v & BIT[r])
    return img


def rom_data():
    global FONT
    FONT = font()
    return dict(spr=sprite_data(), bg=background(), font=FONT, title=image_bytes(title_image()))


class Bot:
    """A stand-in player making key bits each tick (as game.CountBot, on the same random generator
    as nothing: its own, so the game's random numbers stay the game's)."""
    def __init__(s, seed=99): s.r = RNG(seed)

    def keys(s, g):
        r = s.r()
        if g.mode == T_TITLE: return K_EXE if g.title_ticks > 5 else 0
        if g.mode == T_END: return K_EXE if g.end > 200 else 0
        if g.mode == T_SB:
            if g.sk == SHOW + 8: return (K_1, K_2, K_3)[g.right if r < 190 else mod3(g.right + 1)]
            return 0
        if g.mode != T_FIGHT: return 0
        c, f = g.c, g.f
        if g.winding(f) and HIGHMOVE[f.move] and r < 128: return K_SH
        if f.x - c.x > 20: return K_R
        r = s.r()
        if r < 56: return (K_EXE, K_EXE, K_U, K_D, K_D)[mod3(s.r()) + (s.r() & 1)]
        return 0


def play(nticks=3000, seed=99):
    data = rom_data()
    g, bot = Game(), Bot(seed)
    frames, keys = [], []
    for _ in range(nticks):
        k = bot.keys(g); keys.append(k); g.tick(k)
        frames.append(to_image(render(g, data)))
    return frames, keys, g


if __name__ == "__main__":
    import os
    data = rom_data()
    spr = data["spr"]
    print(f"sprites {sum(len(v) for v in spr.values())} B, background {len(data['bg'])} B, font {len(data['font'])} B, title {len(data['title'])} B")
    frames, keys, g = play(2600)
    M.save_gif(frames[::1], os.path.join(M.HERE, "binface-nmodel.gif"), ms=100)
    print(f"{len(frames)} ticks; ended in mode {g.mode}, round {g.round}")

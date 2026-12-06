"""Raucous Euro-scene take on the beat-driven demo for the FX-7000G (reference model, 96x64).

A stylised guy in a trench coat sprays a tag on a brick wall in time to the beat,
"PUMP IT UP" punches in a word a beat over a pumping boombox, a b-boy windmills
on top of a keyboard whose keys play the melody, then the keyboard flips to the
top of the screen in inverse while everything shakes and flashes.
All art is drawn procedurally here (original).
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import W, H, BAYER, to_image, text_bitmap

FPB = 6
SS = 4                                            # supersampling for polygon art
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

KICK = "K.SKK.S.K.SKK.SA"                          # drum pattern (one letter a beat)
MELODY = [0, 4, 7, 11, 12, 11, 7, 4, 2, 5, 9, 12, 14, 12, 9, 5]   # keyboard notes, one a half-beat
SONG = [("tag", 32), ("pump", 16), ("break", 32), ("scratch", 16), ("invert", 32), ("pump", 16)]
SCROLL = text_bitmap("   SPIN THE DECK ...  CUT IT ... BACK IT UP ... DROP THE NEEDLE ...  "
                     "HACKED IN 1985 ON A PROPER CASIO ...  ", 13, 14)
NFRAMES = sum(n for _, n in SONG) * FPB


def env(f):
    """Section, frame-in-section, kick and snare envelopes, accent flag."""
    b = f // FPB; n = 0
    for name, nb in SONG:
        if b < n + nb: break
        n += nb
    kick = snare = 0.0
    for back in range(12):
        g = f - back
        if g < 0 or g % FPB: continue
        c = KICK[(g // FPB) % 16]
        if c in "KA" and not kick: kick = math.exp(-back / 3)
        if c == "S" and not snare: snare = math.exp(-back / 2.5)
    accent = f % FPB == 0 and KICK[b % 16] == "A"
    return name, f - n * FPB, kick, snare, accent


# ------------------------------------------------------------------ drawing helpers
def canvas():
    im = Image.new("1", (W * SS, H * SS), 0)
    return im, ImageDraw.Draw(im)


def down(im):
    a = np.array(im.convert("L").resize((W, H), Image.BOX)) / 255
    return (a > 0.5).astype(np.uint8)


def poly(d, pts, x0, y0, s=1.0, flip=False, fill=1):
    d.polygon([((x0 + (-x if flip else x) * s) * SS, (y0 + y * s) * SS) for x, y in pts], fill=fill)


def limb(d, a, b, w, fill=1):
    d.line([(a[0] * SS, a[1] * SS), (b[0] * SS, b[1] * SS)], fill=fill, width=int(w * SS))
    for p in (a, b):
        r = w * SS / 2
        d.ellipse([p[0] * SS - r, p[1] * SS - r, p[0] * SS + r, p[1] * SS + r], fill=fill)


def text(s, size, slant=0.0):
    font = ImageFont.truetype(BOLD, size * SS)
    w = int(font.getlength(s)) + 4 * SS; h = int(size * 1.3 * SS)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((2 * SS, h // 2), s, font=font, fill=255, anchor="lm")
    if slant:
        im = im.transform((w + int(h * slant), h), Image.AFFINE, (1, -slant, 0, 0, 1, 0))
        im = im.transform(im.size, Image.AFFINE, (1, 0, -h * slant, 0, 1, 0))
    return (np.array(im.resize((im.width // SS, h // SS), Image.BOX)) > 110).astype(np.uint8)


def stamp(px, bm, x0, y0, ink=1, border=1, shadow=0):
    h, w = bm.shape
    ys, xs = np.nonzero(bm)
    def put(dx, dy, v):
        yy, xx = ys + y0 + dy, xs + x0 + dx
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        px[yy[ok], xx[ok]] = v
    for s in range(1, shadow + 1): put(s, s, ink)
    for dx in range(-border, border + 1):
        for dy in range(-border, border + 1): put(dx, dy, 1 - ink)
    put(0, 0, ink)


# ------------------------------------------------------------------ the tagger
COAT = [(-6, 12), (6, 12), (8, 22), (11, 38), (2, 38), (0, 30), (-2, 38), (-11, 38), (-8, 22)]   # flared trench coat
HAT = [(-8, 4), (8, 4), (8, 5), (-8, 5)], [(-5, -1), (5, -1), (5, 4), (-5, 4)]


def tagger(d, x, y, t, reach):
    """Trench coat, wide-brim hat, shades, one arm up with a spray can (faces right)."""
    poly(d, COAT, x, y)
    d.rectangle([(x - 4) * SS, (y + 5) * SS, (x + 4) * SS, (y + 12) * SS], fill=1)     # head and collar
    for h in HAT: poly(d, h, x, y)
    d.rectangle([(x - 1) * SS, (y + 7) * SS, (x + 5) * SS, (y + 8) * SS], fill=0)      # shades
    d.line([(x * SS, (y + 15) * SS), ((x + 2) * SS, (y + 30) * SS)], fill=0, width=SS)  # lapel / coat split
    d.line([((x - 7) * SS, (y + 22) * SS), ((x + 8) * SS, (y + 22) * SS)], fill=0, width=SS)  # belt
    sh = (x + 4, y + 14)
    hand = (sh[0] + 9 * math.cos(reach), sh[1] - 9 * math.sin(reach))
    limb(d, sh, hand, 3)
    d.rectangle([hand[0] * SS, (hand[1] - 4) * SS, (hand[0] + 2) * SS, hand[1] * SS], fill=1)   # can
    return hand[0] + 3, hand[1] - 3


TAG = text("FRESH", 16, slant=0.35)


def bricks(px, dark):
    for y in range(H):
        for x in range(W):
            mortar = y % 6 == 0 or (x + (y // 6 % 2) * 6) % 12 == 0
            if mortar or (dark > BAYER[y % 4, x % 4]): px[y, x] = 1


def scene_tag(f, kick, snare):
    """He walks up and paints the piece in stages on the beat: sketch, fill, 3D, shine."""
    import wildstyle as WS
    px = np.zeros((H, W), np.uint8)
    bricks(px, 0.0)
    beats = f / FPB
    t = beats - 2
    PX, PY = 24, 6
    if t > 0:
        ink, paint, tip = WS.piece(t, f)
        if t > 24: PY += -round(2 * kick)                                  # finished: it pumps to the beat
        ys, xs = np.nonzero(paint)
        Y, X = ys + PY, xs + PX
        ok = (Y >= 0) & (Y < H) & (X < W)
        px[Y[ok], X[ok]] = ink[ys[ok], xs[ok]]
    else:
        tip = None
    painting = 0 < t < 20
    if tip is None or not painting:                                      # can works across the face while filling
        tip = (8 + (f * 7) % 60, 6 + 22 * abs(math.sin(f * 0.3)))
    nx, ny = tip[0] + PX, tip[1] + PY
    im, d = canvas()
    gx = min(12, -12 + beats * 12) if t < 21 else 12 - (beats - 23) * 8
    reach = max(-0.7, min(1.4, math.atan2(-(ny - 38), max(1, nx - gx - 4))))
    hand = tagger(d, gx, 24 - round(2 * kick), f, reach if t < 21 else -0.6)
    stamp(px, down(im), 0, 0, ink=1, border=1)
    if 0 < t < 21:                                                       # spray mist from the can to the nozzle point
        r = np.random.default_rng(f)
        for _ in range(16):
            u = r.uniform(0, 1)
            X = int(hand[0] + (nx - hand[0]) * u + r.normal(0, 1)); Y = int(hand[1] + (ny - hand[1]) * u + r.normal(0, 1.5))
            if 0 <= X < W and 0 <= Y < H: px[Y, X] = 1
    if beats >= 27:
        stamp(px, text("1985", 9), 4, 48 - round(3 * kick), border=1)
    return px


# ------------------------------------------------------------------ PUMP IT UP over a boombox
WORDS = ["PUMP", "IT", "UP!", "UP!"]


def boombox(d, cx, cy, kick):
    d.rounded_rectangle([(cx - 30) * SS, (cy - 12) * SS, (cx + 30) * SS, (cy + 14) * SS], 3 * SS, fill=1)
    d.line([((cx - 16) * SS, (cy - 12) * SS), ((cx - 12) * SS, (cy - 18) * SS), ((cx + 12) * SS, (cy - 18) * SS),
            ((cx + 16) * SS, (cy - 12) * SS)], fill=1, width=2 * SS)                        # handle
    d.rectangle([(cx - 8) * SS, (cy - 6) * SS, (cx + 8) * SS, (cy + 4) * SS], fill=0)      # cassette window
    d.ellipse([(cx - 4) * SS, (cy - 3) * SS, (cx - 1) * SS, cy * SS], fill=1)
    d.ellipse([(cx + 1) * SS, (cy - 3) * SS, (cx + 4) * SS, cy * SS], fill=1)
    for sx in (-20, 20):
        r = 8 + 3 * kick
        d.ellipse([(cx + sx - r) * SS, (cy + 1 - r) * SS, (cx + sx + r) * SS, (cy + 1 + r) * SS], fill=0)
        r2 = 5 + 2.5 * kick
        d.ellipse([(cx + sx - r2) * SS, (cy + 1 - r2) * SS, (cx + sx + r2) * SS, (cy + 1 + r2) * SS], fill=1)
        d.ellipse([(cx + sx - 1.5) * SS, (cy - 0.5) * SS, (cx + sx + 1.5) * SS, (cy + 2.5) * SS], fill=0)


def scene_pump(f, kick, snare):
    b, sub = divmod(f, FPB)
    px = np.zeros((H, W), np.uint8)
    # speed lines radiating from the centre, rotating
    yy, xx = np.mgrid[0:H, 0:W]
    ang = np.arctan2(yy - 32, xx - 48) + f * 0.08
    px |= ((np.floor(ang * 16 / math.pi) % 2 == 0) & ((xx * 0 + 0.35) > BAYER[yy % 4, xx % 4])).astype(np.uint8)
    im, d = canvas()
    boombox(d, 48, 44 - 3 * kick, kick)
    box = down(im)
    px[box == 1] = 1
    px[np.nonzero(box == 0)] &= 1
    word = WORDS[b % 4]
    zoom = 1 + 1.2 * (1 - sub / FPB) ** 2                               # slams in each beat
    bm = text(word, round(14 * zoom), slant=0.2)
    h, w = bm.shape
    stamp(px, bm, 48 - w // 2, 15 - h // 2, ink=1, border=2, shadow=1)
    if sub == 0 and b % 4 == 2: px ^= 1
    return px


# ------------------------------------------------------------------ b-boy on a keyboard
WHITE = 7                                            # key width
NKEYS = W // WHITE + 1


def keyboard(px, y0, pressed, invert=False, h=14):
    kb = np.zeros((h, W), np.uint8)
    for k in range(NKEYS):
        x = k * WHITE
        kb[:, x:x + 1] = 1                                              # key edge
        if k in pressed: kb[2:, x + 1:x + WHITE] = 1                     # pressed white key goes dark
        if k % 7 not in (2, 6):                                         # black key between this and next
            kb[:h * 6 // 10, x + WHITE - 1:x + WHITE + 2] = 0 if (k + 100) in pressed else 1
    kb[0, :] = 1; kb[-1, :] = 1
    if invert: kb = 1 - kb[::-1]
    px[y0:y0 + h, :] = kb[:, :W]


def bboy(d, x, y, t, freeze):
    """Windmill: shoulders on the floor, legs sweeping round in a wide V."""
    if freeze:                                                           # air freeze on the accent
        hip = (x, y - 14)
        limb(d, (x - 3, y), hip, 6)                                      # arm planted
        limb(d, hip, (x + 13, y - 30), 4); limb(d, hip, (x - 12, y - 26), 4)
        d.ellipse([(x - 7) * SS, (y - 5) * SS, (x - 1) * SS, (y + 1) * SS], fill=1)   # head
        return
    head = (x - 7 * math.cos(t), y - 3)
    hip = (x + 5 * math.cos(t), y - 8 - 3 * abs(math.sin(t)))
    limb(d, head, hip, 6)
    d.ellipse([(head[0] - 3.5) * SS, (head[1] - 3) * SS, (head[0] + 3.5) * SS, (head[1] + 3) * SS], fill=1)
    d.rectangle([(head[0] - 3.5) * SS, (head[1] - 3) * SS, (head[0] + 3.5) * SS, (head[1] - 1) * SS], fill=1)  # cap
    for s in (-1, 1):                                                    # legs
        a = t + s * 0.55
        knee = (hip[0] + 10 * math.cos(a), hip[1] - 9 * abs(math.sin(a)) - 3)
        foot = (hip[0] + 19 * math.cos(a * 1.1), hip[1] - 18 * abs(math.sin(a)) - 5)
        limb(d, hip, knee, 4); limb(d, knee, foot, 3)
        d.rectangle([(foot[0] - 2.5) * SS, (foot[1] - 1.5) * SS, (foot[0] + 2.5) * SS, (foot[1] + 1.5) * SS], fill=1)
    arm = (head[0] + 9 * math.cos(t + 2), y)
    limb(d, head, arm, 3)


def scene_break(f, kick, snare, accent, invert):
    px = np.zeros((H, W), np.uint8)
    b, sub = divmod(f, FPB)
    note = MELODY[(f * 2 // FPB) % 16]
    pressed = {note % NKEYS, (note + 4) % NKEYS} if sub < 4 else set()
    if snare > 0.5: pressed |= {100 + (note + 2) % NKEYS}
    if invert:
        keyboard(px, 0, pressed, invert=True)
        floor = 49
    else:
        keyboard(px, 50, pressed)
        floor = 49
    im, d = canvas()
    freeze = KICK[b % 16] == "A" and sub < 4
    bboy(d, 48 + 20 * math.sin(f * 0.04), floor - 1, f * 0.55, freeze)
    fig = down(im)
    if invert: fig = np.roll(fig[::-1], -1, axis=0)                     # hanging upside down from the keys
    stamp(px, fig, 0, 0, ink=1, border=1)
    # scroller squashed into the gap, words in a hard sine
    if invert:
        h, w = SCROLL.shape
        for x in range(W):
            col = SCROLL[:, (x + f * 3) % w][:13]
            y0 = 47 + round((2 + 3 * kick) * math.sin(x * 0.2 + f * 0.4))
            for y in range(h):
                if 0 <= y0 + y < H: px[y0 + y, x] = col[y] if y < 13 else px[y0 + y, x]
    else:
        t = text("B-BOY  BREAK", 11)
        stamp(px, t, 48 - t.shape[1] // 2 + round(3 * math.sin(f * 0.5)), 4 - round(3 * kick), border=1, shadow=1)
    return px


# ------------------------------------------------------------------ the record deck
CUTS = [1, 1, -1, 1, 1, -1, -1, 1]          # scratch direction each half-beat (forward / back)


def deck_angle(f):
    """Record position: steady spin, but on scratch bars a hand drags it back and forth."""
    a = 0.0
    for g in range(f):
        b, sub = divmod(g, FPB)
        if (b // 4) % 2:                                                 # scratch bar
            hb = (g * 2) // FPB
            a += 0.55 * CUTS[hb % 8] * math.sin(math.pi * ((g * 2) % FPB) / FPB) * 1.6
        else:
            a += 0.35                                                    # 33 rpm-ish at 12 fps
    return a


def scene_scratch(f, kick, snare):
    px = np.zeros((H, W), np.uint8)
    b, sub = divmod(f, FPB)
    scratching = (b // 4) % 2 == 1
    a = deck_angle(f)
    cx, cy, R = 40, 33, 27
    im, d = canvas()
    d.rectangle([(cx - 34) * SS, 2 * SS, (cx + 54) * SS, 63 * SS], outline=1, width=SS)      # plinth
    d.ellipse([(cx - R - 2) * SS, (cy - R - 2) * SS, (cx + R + 2) * SS, (cy + R + 2) * SS], fill=1)   # platter
    for r in range(R, 9, -3):                                            # grooves
        d.ellipse([(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS], outline=0, width=SS // 2)
    for k in range(3):                                                   # light glint across the grooves, turning with the disc
        g = a + k * 2.1
        d.line([((cx + 11 * math.cos(g)) * SS, (cy + 11 * math.sin(g)) * SS),
                ((cx + (R - 1) * math.cos(g)) * SS, (cy + (R - 1) * math.sin(g)) * SS)], fill=0, width=SS)
    d.ellipse([(cx - 9) * SS, (cy - 9) * SS, (cx + 9) * SS, (cy + 9) * SS], fill=0)          # label
    d.pieslice([(cx - 9) * SS, (cy - 9) * SS, (cx + 9) * SS, (cy + 9) * SS],
               math.degrees(a), math.degrees(a) + 90, fill=1)                                  # label marking spins
    d.ellipse([(cx - 1.5) * SS, (cy - 1.5) * SS, (cx + 1.5) * SS, (cy + 1.5) * SS], fill=1)  # spindle
    # tone arm from the top right pivot onto the outer grooves
    piv = (cx + 44, 10)
    d.ellipse([(piv[0] - 4) * SS, (piv[1] - 4) * SS, (piv[0] + 4) * SS, (piv[1] + 4) * SS], fill=1)
    hd = (cx + 15, cy + 13)
    limb(d, piv, (cx + 38, cy + 14), 2); limb(d, (cx + 38, cy + 14), hd, 2)
    d.rectangle([(hd[0] - 4) * SS, (hd[1] - 2) * SS, (hd[0] + 1) * SS, (hd[1] + 3) * SS], fill=1)
    # pitch fader
    fy = 40 + round(6 * math.sin(f * 0.05))
    d.line([((cx + 46) * SS, 30 * SS), ((cx + 46) * SS, 58 * SS)], fill=1, width=SS)
    d.rectangle([(cx + 43) * SS, (fy - 1) * SS, (cx + 49) * SS, (fy + 2) * SS], fill=1)
    deck = down(im)
    px |= deck
    if scratching:                                                       # the hand on the record, dragging it
        hb = (f * 2) // FPB
        ha = a + 2.4
        hx, hy = cx + 19 * math.cos(ha), cy + 19 * math.sin(ha)
        im2, d2 = canvas()
        limb(d2, (hx, hy), (hx - 30, hy + 40), 6)                        # forearm off the bottom of the screen
        d2.ellipse([(hx - 5) * SS, (hy - 4) * SS, (hx + 5) * SS, (hy + 5) * SS], fill=1)
        for k in range(3):                                               # fingers
            fa = ha + 0.5 * (k - 1)
            limb(d2, (hx, hy), (hx + 6 * math.cos(fa - 0.6), hy + 6 * math.sin(fa - 0.6)), 2)
        stamp(px, down(im2), 0, 0, ink=1, border=1)
        word = ("WIKKA", "WUB", "ZIKK", "WIKKA")[hb % 4]
        zoom = 1 + 0.6 * (1 - ((f * 2) % FPB) / FPB)
        t = text(word, round(8 * zoom))
        stamp(px, t, min(95 - t.shape[1], 70 - t.shape[1] // 2) + (2 if CUTS[hb % 8] < 0 else 0), 1, border=1, shadow=1)
    else:
        t = text("SPIN", 9)
        stamp(px, t, 93 - t.shape[1], 2 - round(2 * kick), border=1)
    return px


# ------------------------------------------------------------------ the show
def frame(f):
    name, g, kick, snare, accent = env(f)
    if name == "tag": px = scene_tag(g, kick, snare)
    elif name == "pump": px = scene_pump(g, kick, snare)
    elif name == "break": px = scene_break(g, kick, snare, accent, False)
    elif name == "scratch": px = scene_scratch(g, kick, snare)
    else: px = scene_break(g, kick, snare, accent, False)          # the break, photo-negative
    shake = round(2 * kick * (1 if name in ("pump", "invert") else 0.5))
    if shake: px = np.roll(px, shake if f % 2 else -shake, axis=0 if f % 4 < 2 else 1)
    if accent and name != "tag": px ^= 1
    if name == "invert" and (f // FPB) % 8 < 4: px ^= 1                 # inverted, flipping back on alternate bars
    return px


def demo(out="euro-model.gif"):
    frames = [to_image(frame(f)).convert("P") for f in range(NFRAMES)]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=75, loop=0, optimize=False)
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import sys
    if len(sys.argv) > 1:
        ims = [to_image(frame(int(a))) for a in sys.argv[1:]]
        s = Image.new("L", (298 * len(ims), 192), 128)
        for i, im in enumerate(ims): s.paste(im, (i * 298, 0))
        s.save("/tmp/claude-0/sheet.png")
    else:
        demo()

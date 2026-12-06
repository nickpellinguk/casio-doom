"""Reference model of an Amiga-style demo for the FX-7000G's 96x64 screen.

There is no sound hardware, so a tracker-style beat sequence stands in for the
music: every effect reads its intensity from the current beat, so the picture
moves as if to a soundtrack.  Effects: starfield, bouncing logo that squashes on
the kick, dithered raster bars, sine scroller, and a twisting ribbon of text.
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 96, 64
FPB = 6                                  # frames per beat (125 bpm at 80 ms a frame)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16

# ------------------------------------------------------------------ the "song"
# One letter a beat: K kick, S snare, A accent (kick + flash), . rest.
PATTERN = {
    "intro":  "K...K...K...K.S.",
    "groove": "K.S.K.S.K.S.KKS.",
    "build":  "K.SKK.S.K.SKKSSS",
    "drop":   "A.S.K.S.A.S.K.SS",
}
SONG = [("intro", 2), ("groove", 2), ("build", 1), ("drop", 3), ("groove", 1)]
SECTIONS = [(name, PATTERN[name]) for name, reps in SONG for _ in range(reps)]
NBEATS = sum(len(p) for _, p in SECTIONS)


def beat_info(f):
    """Section name, beat letter, frames since that beat's hit, and envelopes."""
    b, sub = divmod(f, FPB)
    n = 0
    for name, pat in SECTIONS:
        if b < n + len(pat):
            hit = pat[b - n]
            break
        n += len(pat)
    kick = 0.0; snare = 0.0
    # envelope from the most recent kick / snare (decays over 2 beats)
    for back in range(0, 12):
        g = f - back
        if g < 0: break
        bb, ss = divmod(g, FPB)
        if ss: continue
        letter = letter_at(bb)
        if letter in "KA" and not kick: kick = math.exp(-back / 4)
        if letter == "S" and not snare: snare = math.exp(-back / 3)
    return name, hit if sub == 0 else "", kick, snare


def letter_at(b):
    n = 0
    for _, pat in SECTIONS:
        if b < n + len(pat): return pat[b - n]
        n += len(pat)
    return "."


# ------------------------------------------------------------------ text bitmaps
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def text_bitmap(s, size, h):
    font = ImageFont.truetype(FONT, size)
    w = int(font.getlength(s)) + 2
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((1, h // 2), s, font=font, fill=255, anchor="lm")
    return (np.array(im) > 110).astype(np.uint8)


SCROLL = text_bitmap("   HELLO FROM 1985 ...  NO SOUND CHIP, SO WATCH THE BEAT ...  "
                     "TWIST AND SHOUT ...  GREETINGS TO EVERY SCENER WITH A CALCULATOR ...  ", 13, 14)
LOGO = text_bitmap("FX-7000G", 17, 18)


# ------------------------------------------------------------------ effects
def stars(n=40, seed=3):
    r = np.random.default_rng(seed)
    return r.uniform(0, W, n), r.integers(0, H, n), r.choice([0.5, 1, 2], n)


STARS = stars()


def draw_stars(px, f, speed):
    x, y, v = STARS
    xs = ((x - f * v * speed) % W).astype(int)
    px[y, xs] = 1


def raster_bars(px, f, kick):
    """Three dithered bars sweeping up and down; brightness swells on the kick."""
    yy = np.arange(H)[:, None]
    lvl = np.zeros((H, 1))
    for i in range(3):
        c = H / 2 + (20 + 6 * kick) * math.sin(f * 0.09 + i * 2.1)
        lvl = np.maximum(lvl, np.clip(1 - abs(yy - c) / 5, 0, 1) * (0.55 + 0.3 * kick))
    bars = (lvl > BAYER[yy % 4, np.arange(W)[None, :] % 4]).astype(np.uint8)
    px |= bars


def blit(px, bm, x0, y0, outline=True):
    """Draw a bitmap in black with a 1-pixel white border (so it reads over bars)."""
    h, w = bm.shape
    for dy, dx, val in ([(a, b, 0) for a in (-1, 0, 1) for b in (-1, 0, 1)] if outline else []) + [(0, 0, 1)]:
        ys, xs = np.nonzero(bm)
        ys = ys + y0 + dy; xs = xs + x0 + dx
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        px[ys[ok], xs[ok]] = val


def logo(px, f, kick, drop_in):
    """Bounces once a beat, squashing when it lands on the kick."""
    t = (f % FPB) / FPB
    hgt = (1 - drop_in) * 50 + 10 * (1 - (2 * t - 1) ** 2) * (1 - 0.3 * kick)
    squash = 1 + 0.5 * kick if t < 0.34 else 1
    bm = LOGO
    h, w = bm.shape
    nh = max(4, round(h / squash)); nw = min(W, round(w * squash ** 0.5))
    ys = (np.arange(nh) * h / nh).astype(int); xs = (np.arange(nw) * w / nw).astype(int)
    bm = bm[ys][:, xs]
    blit(px, bm, (W - nw) // 2, round(24 - nh - hgt + h))


def scroller(px, f, kick, snare, base, amp0):
    """Big text scrolling left; each column bobs on a sine whose height follows the beat."""
    h, w = SCROLL.shape
    amp = amp0 * (0.4 + 0.9 * kick) + 3 * snare
    off = f * 2
    out = np.zeros_like(px); mask = np.zeros_like(px)
    for x in range(W):
        col = SCROLL[:, (x + off) % w]
        y0 = round(base + amp * math.sin(x * 0.11 + f * 0.25))
        for y in range(-1, h + 1):
            yy = y0 + y
            if 0 <= yy < H:
                c = col[y] if 0 <= y < h else 0
                n = col[max(y - 1, 0)] | col[min(y + 1, h - 1)] if 0 <= y < h else col[0 if y < 0 else h - 1]
                if c or n: mask[yy, x] = 1; out[yy, x] = c
    px[mask == 1] = out[mask == 1]


def twister(px, f, kick, cx, width=26):
    """A square ribbon twisting down the screen.  Each row shows the prism at its own angle;
    the four faces carry different patterns, shaded by how far they turn away."""
    rw = width / 2
    spin = f * 0.12 + 0.6 * kick
    for y in range(H):
        a = spin + 1.4 * math.sin(y * 0.06 + f * 0.07)
        xs = [rw * math.sin(a + k * math.pi / 2) for k in range(4)]
        for k in range(4):
            x0, x1 = xs[k], xs[(k + 1) % 4]
            if x1 <= x0: continue                                   # facing away
            bright = (x1 - x0) / (2 * rw * 0.7071)                  # 1 when square on
            lo, hi = int(math.ceil(cx + x0)), int(math.ceil(cx + x1))
            for x in range(lo, hi):
                if not 0 <= x < W: continue
                u = (x - cx - x0) / (x1 - x0)
                v = int(y + f * 0.8)
                pat = (0, (v // 3) & 1, ((int(u * 6) + v // 3) & 1), (u < 0.25 or u > 0.75))[k]
                shade = (1 - bright) * 0.8 > BAYER[y % 4, x % 4]
                px[y, x] = 1 if (x == lo or x == hi - 1 or pat or shade) else 0


# ------------------------------------------------------------------ the show
def frame(f):
    name, hit, kick, snare = beat_info(f)
    px = np.zeros((H, W), np.uint8)
    if name == "intro":
        draw_stars(px, f, 1 + 2 * kick)
        logo(px, f, kick, min(1, f / (FPB * 12)))
    elif name == "groove":
        raster_bars(px, f, kick)
        scroller(px, f, kick, snare, 26, 10)
    elif name == "build":
        draw_stars(px, f, 3)
        twister(px, f, kick, 48)
    else:  # drop: everything
        raster_bars(px, f, kick)
        twister(px, f, kick, 16 + round(8 * math.sin(f * 0.05)), 22)
        scroller(px, f, kick, snare, 40, 12)
    if hit == "A" or (name == "build" and hit == "S" and f % (FPB * 4) >= FPB * 3):
        px ^= 1                                                       # flash
    return px


def to_image(px, scale=3):
    im = Image.fromarray(((1 - px) * 255).astype(np.uint8), "L")
    return im.resize((W * scale, H * scale), Image.NEAREST)


def demo(out="demo-model.gif"):
    frames = [to_image(frame(f)).convert("P") for f in range(NBEATS * FPB)]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=False)
    print(f"{len(frames)} frames, {NBEATS} beats -> {out}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    demo()

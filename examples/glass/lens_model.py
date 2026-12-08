"""Magnifying glass over scrolling typewriter text: the picture model.

A line of typewriter text scrolls right to left through the middle of the
screen (rows TY..TY+TH-1). A round magnifying glass sits over it. Every screen
pixel under the glass shows the paper pixel at a fixed offset from itself: the
glass magnifies by M0 in the middle, and an aspheric term brings the
magnification back down to 1 at the rim, so the magnified text squeezes and
bends round the edge and meets the text outside. Because the offsets are fixed, the native player only has to add the
scroll position.

frame(s) -> 64 x 96 array, 1 = black, for scroll position s (text columns).
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MESSAGE = " Greetings from the Casio demo scene "
FONT = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"
INK = 90                           # threshold of the 2x rendering
FONTSIZE, CELL = 13, 8             # nominal 1x size and cell; everything comes from a 2x rendering
HTOP, HH = 5, 24                   # rows of the 2x rendering kept (its ink)
TY, TH = 24, 16                    # text strip rows (bands 3 and 4)
CX, CY = 47.5, 31.5                # glass centre (between pixel centres: symmetric)
RG = 19.0                          # glass radius (pixels); the rim ring is RG..RR
RR = 22.0
M0 = 2.0                           # magnification at the centre
ASPH = 3.0                         # aspheric power: higher keeps the middle flat and squeezes the edge harder


def render_fine():
    """The message at 2x (26 px type, 16 px cells), 2 TH rows; 1 = ink."""
    font = ImageFont.truetype(FONT, 2 * FONTSIZE)
    im = Image.new("L", (2 * CELL * len(MESSAGE), 2 * TH), 255)
    d = ImageDraw.Draw(im)
    for i, ch in enumerate(MESSAGE):
        d.text((2 * CELL * i, 2), ch, font=font, fill=0)
    return (np.array(im) < INK).astype(np.uint8)


def text_strip():
    """TH x W array, 1 = black: the paper's text, the 2x rendering halved (2 of 4 inked)."""
    a = render_fine(); h, w = a.shape
    return (a.reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3)) >= 2).astype(np.uint8)


def text_fine():
    """HH x 2W array: the 2x rendering the glass magnifies (row r is paper row (r + HTOP) / 2)."""
    return render_fine()[HTOP:HTOP + HH]


def source(x, y):
    """Fine-text pixel (column offset from 2x, fine row) seen at screen pixel (x, y), None for the rim;
    (0, -1) outside the glass."""
    dx, dy = x + .5 - CX - .5, y + .5 - CY - .5
    r = math.hypot(dx, dy)
    if r >= RR: return 0, -1
    if r >= RG: return None
    q = r / RG
    rs = r / M0 * (1 + (M0 - 1) * q ** ASPH)       # source radius: 1/M0 in the middle, 1 at the rim (squeezed edge)
    k = rs / r if r > 0 else 1 / M0
    u, v = CX + .5 + dx * k, CY + .5 + dy * k
    return int(math.floor(2 * u)) - 2 * x, int(math.floor(2 * (v - TY))) - HTOP


def table():
    """{(x, y): (du, v) or None} for every pixel within the rim's outer radius."""
    t = {}
    for y in range(64):
        for x in range(96):
            if math.hypot(x - CX, y - CY) < RR + 1:
                t[(x, y)] = source(x, y)
    return t


HANDLE = ((62.0, 46.0), (84.0, 61.0), 3.2)   # handle: from, to, half width


def background():
    """64 x 96, 1 = black: paper, the rim of the glass and its handle (no text)."""
    img = np.zeros((64, 96), np.uint8)
    (x0, y0), (x1, y1), hw = HANDLE
    ux, uy = x1 - x0, y1 - y0; L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
    for y in range(64):
        for x in range(96):
            px, py = x + .5 - x0, y + .5 - y0
            t = px * ux + py * uy; n = -px * uy + py * ux
            if -1 <= t <= L and abs(n) <= hw:
                img[y, x] = 0 if (abs(n + 1.2) < .7 and 2 < t < L - 2) else 1     # black, with a highlight
            r = math.hypot(x - CX, y - CY)
            if RG <= r < RR: img[y, x] = 1
            elif r < RG: img[y, x] = 0
    img[63, :] = 0; img[:, 95] = 0
    return img


def frame(s, strip=None, tab=None, bg=None, fine=None):
    strip = text_strip() if strip is None else strip
    fine = text_fine() if fine is None else fine
    tab = table() if tab is None else tab
    bg = background() if bg is None else bg
    W = strip.shape[1]
    img = bg.copy()
    for x in range(96):
        for y in range(TY, TY + TH):
            if math.hypot(x - CX, y - CY) >= RR: img[y, x] = strip[y - TY, (x + s) % W]
    for (x, y), st in tab.items():
        if st is None or not (0 <= st[1] < HH) or x > 95: continue
        if math.hypot(x - CX, y - CY) >= RG: continue
        du, v = st
        img[y, x] = fine[v, (2 * (x + s) + du) % (2 * W)]
    return img


if __name__ == "__main__":
    st, tb = text_strip(), table()
    ims = [frame(s, st, tb) for s in (0, 40, 80)]
    out = np.hstack([np.pad(1 - i, 2, constant_values=0) for i in ims]) * 255
    Image.fromarray(out.astype(np.uint8)).resize((out.shape[1] * 4, out.shape[0] * 4), Image.NEAREST).save(
        os.environ.get("OUT", "lens-model.png"))

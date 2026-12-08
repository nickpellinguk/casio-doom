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

MESSAGE = "  Greetings from the Casio demo scene ...  "
FONT = "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"
FONTSIZE = 15
TY, TH = 24, 16                    # text strip rows (bands 3 and 4)
CX, CY = 47.5, 31.5                # glass centre (between pixel centres: symmetric)
RG = 19.0                          # glass radius (pixels); the rim ring is RG..RR
RR = 22.0
M0 = 2.0                           # magnification at the centre
ASPH = 3.0                         # aspheric power: higher keeps the middle flat and squeezes the edge harder


def text_strip():
    """TH x W array, 1 = black, of the message; W is a whole number of columns."""
    font = ImageFont.truetype(FONT, FONTSIZE)
    w = int(font.getlength(MESSAGE)) + 1
    im = Image.new("L", (w, TH), 255)
    ImageDraw.Draw(im).text((0, -2), MESSAGE, font=font, fill=0)
    return (np.array(im) < 110).astype(np.uint8)


def source(x, y):
    """Paper pixel (column offset du from x, row v) seen at screen pixel (x, y), or None for the rim."""
    dx, dy = x + .5 - CX - .5, y + .5 - CY - .5
    r = math.hypot(dx, dy)
    if r >= RR: return 0, y
    if r >= RG: return None
    q = r / RG
    rs = r / M0 * (1 + (M0 - 1) * q ** ASPH)       # source radius: 1/M0 in the middle, 1 at the rim (squeezed edge)
    k = rs / r if r > 0 else 1 / M0
    u, v = CX + .5 + dx * k, CY + .5 + dy * k
    return int(math.floor(u)) - x, int(math.floor(v))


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


def frame(s, strip=None, tab=None, bg=None):
    strip = text_strip() if strip is None else strip
    tab = table() if tab is None else tab
    bg = background() if bg is None else bg
    W = strip.shape[1]
    img = bg.copy()
    for x in range(96):
        for y in range(TY, TY + TH):
            if math.hypot(x - CX, y - CY) >= RR: img[y, x] = strip[y - TY, (x + s) % W]
    for (x, y), st in tab.items():
        if st is None or not (TY <= st[1] < TY + TH) or x > 94 or y > 62: continue
        du, v = st
        img[y, x] = strip[v - TY, (x + du + s) % W]
    return img


if __name__ == "__main__":
    st, tb = text_strip(), table()
    ims = [frame(s, st, tb) for s in (0, 40, 80)]
    out = np.hstack([np.pad(1 - i, 2, constant_values=0) for i in ims]) * 255
    Image.fromarray(out.astype(np.uint8)).resize((out.shape[1] * 4, out.shape[0] * 4), Image.NEAREST).save(
        os.environ.get("OUT", "lens-model.png"))

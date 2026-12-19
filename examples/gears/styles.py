"""Gears looks: the same frame in several 1-bit styles, as stills side by side.

Uses model.py's polygon renderer, then maps each surface to a tone at LCD resolution:
  white, black, and two knight's-pattern tones (pixels a knight's move apart: (x + 2y) mod 5 == 0,
  1 in 5 black for light grey, 4 in 5 for dark grey), plus edge lines where surfaces meet.
Writes gears-styles.png.
"""
import numpy as np
from PIL import Image, ImageDraw
import model as M

W, H, SS = M.W, M.H, M.SS
yy, xx = np.mgrid[0:H, 0:W]
KNIGHT = (xx + 2 * yy) % 5 == 0              # 1 in 5, every dot a knight's move from the next
TONE = {"white": np.zeros((H, W), bool), "black": np.ones((H, W), bool),
        "light": KNIGHT, "dark": ~KNIGHT}

CLASSIC = [(M.gear(1.0, 4.0, 1.0, 20, 0.7), (-3.0, -2.0), 1, 0),
           (M.gear(0.5, 2.0, 2.0, 10, 0.7), (3.1, -2.0), -2, -9),
           (M.gear(1.3, 2.0, 0.5, 10, 0.7), (-3.1, 4.2), -2, -25)]
CHUNKY = [(M.gear(1.0, 4.0, 1.0, 10, 1.2), (-3.0, -2.0), 1, 0),       # half the teeth, deeper
          (M.gear(0.5, 2.0, 2.0, 5, 1.2), (3.1, -2.0), -2, -51),
          (M.gear(1.3, 2.0, 0.5, 5, 1.2), (-3.1, 4.2), -2, 0)]


def surfaces(gears, zoom, dx, dy, view, angle=6):
    M.GEARS, M.ZOOM, M.DX, M.DY = gears, zoom, dx, dy
    fid, shade = M.render(angle, view)
    # per LCD pixel: the surface covering most of it, and its mean shade
    f4 = fid.reshape(H, SS, W, SS).transpose(0, 2, 1, 3).reshape(H, W, SS * SS)
    s4 = shade.reshape(H, SS, W, SS).transpose(0, 2, 1, 3).reshape(H, W, SS * SS)
    maj = np.zeros((H, W), int); sh = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            v, c = np.unique(f4[y, x], return_counts=True); m = v[np.argmax(c)]
            maj[y, x] = m; sh[y, x] = s4[y, x][f4[y, x] == m].mean()
    edge = np.zeros((H, W), bool)
    edge[:-1] |= maj[:-1] != maj[1:]; edge[1:] |= maj[:-1] != maj[1:]
    edge[:, :-1] |= maj[:, :-1] != maj[:, 1:]
    kind = np.where(maj < 0, 0, maj % 10000)          # 0 background, 1 front, 2 back, 3 rim, 4 bore
    return kind, sh, edge


def paint(kind, sh, edge, bg, face, rim, bore, line="black"):
    """rim: a tone, or (lit, mid, unlit) tones chosen by the light."""
    img = TONE[bg].copy()
    img[kind == 1] = TONE[face][kind == 1]; img[kind == 2] = TONE[face][kind == 2]
    if isinstance(rim, tuple):
        t = np.where(sh > 0.6, 0, np.where(sh > 0.3, 1, 2))
        for i, tn in enumerate(rim):
            m = (kind == 3) & (t == i); img[m] = TONE[tn][m]
    else: img[kind == 3] = TONE[rim][kind == 3]
    img[kind == 4] = TONE[bore][kind == 4]
    if line: img[edge & (kind > 0)] = line == "black"
    g = kind > 0; nb = np.zeros_like(g)                 # the silhouette: against the background's colour
    nb[1:] |= ~g[:-1]; nb[:-1] |= ~g[1:]; nb[:, 1:] |= ~g[:, :-1]; nb[:, :-1] |= ~g[:, 1:]
    img[g & nb] = bg != "black"
    return img


def classic_view(): return surfaces(CLASSIC, 3.9, 7, 1, (20, 30, 0))
def chunky_view(): return surfaces(CHUNKY, 4.0, 6, 2, (32, 25, 0))


STYLES = [
    ("now: white faces, black sides", classic_view, dict(bg="white", face="white", rim="black", bore="black")),
    ("black faces, white sides", classic_view, dict(bg="white", face="black", rim="white", bore="black", line="white")),
    ("knight faces, lit sides", classic_view, dict(bg="white", face="light", rim=("white", "light", "black"), bore="black")),
    ("on black: white faces, knight sides", classic_view, dict(bg="black", face="white", rim=("white", "light", "dark"), bore="black", line="black")),
    ("chunky: knight faces, lit sides", chunky_view, dict(bg="white", face="light", rim=("white", "light", "black"), bore="black")),
    ("chunky on black", chunky_view, dict(bg="black", face="white", rim=("white", "light", "dark"), bore="black", line="black")),
]

if __name__ == "__main__":
    S, PAD, LAB = 3, 10, 16
    cols, rows = 2, (len(STYLES) + 1) // 2
    sheet = Image.new("L", (cols * (W * S + PAD) + PAD, rows * (H * S + PAD + LAB) + PAD), 255)
    d = ImageDraw.Draw(sheet); cache = {}
    for i, (name, view, kw) in enumerate(STYLES):
        if view not in cache: cache[view] = view()
        img = paint(*cache[view], **kw)
        im = Image.fromarray(np.where(img, 35, 215).astype(np.uint8)).resize((W * S, H * S), Image.NEAREST)
        x = PAD + (i % cols) * (W * S + PAD); y = PAD + (i // cols) * (H * S + PAD + LAB)
        d.text((x, y), f"{chr(65 + i)}  {name}", fill=0); sheet.paste(im, (x, y + LAB))
    sheet.save("gears-styles.png")
    print("gears-styles.png")

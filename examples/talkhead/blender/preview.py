"""96x64 1-bit preview: rendered checker head frames over a generated rolling background."""
import glob, math, numpy as np
from PIL import Image
W, H, HH = 96, 64, 54            # screen, head height in pixels

def head(yaw, jaw):
    im = Image.open(f'out/y{yaw:+03d}_j{jaw:02d}.png').convert('RGBA')
    a = np.asarray(im).astype(float) / 255
    ys, xs = np.nonzero(a[..., 3] > 0.5)
    return a, (ys.min(), ys.max())

# common crop/scale so the head doesn't breathe between frames
ext = [head(y, j)[1] for y in range(-40, 41, 10) for j in (0, 15, 30)]
top, bot = min(e[0] for e in ext), max(e[1] for e in ext)
S = HH / (bot - top + 1)

def head1(yaw, jaw):
    a, _ = head(yaw, jaw)
    sz = (round(a.shape[1] * S), round(a.shape[0] * S))
    lum = np.asarray(Image.fromarray((a[..., 0] * a[..., 3] * 255).astype(np.uint8)).resize(sz, Image.BOX)) / 255
    eyew = np.asarray(Image.fromarray(((a[..., 0] - a[..., 1]).clip(0) * a[..., 3] * 255).astype(np.uint8)).resize(sz, Image.BOX)) / 255
    al = np.asarray(Image.fromarray((a[..., 3] * 255).astype(np.uint8)).resize(sz, Image.BOX)) / 255
    t = round(top * S)
    lum, al, eyew = lum[t:t + HH], al[t:t + HH], eyew[t:t + HH]
    mask = al > 0.5
    ink = (lum / np.maximum(al, 1e-3)) > 0.5
    # rim: mask pixels next to background go black; and a 1px black halo outside
    pad = np.pad(mask, 1)
    edge = mask & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    halo = mask.copy()
    for _ in range(0):                                 # no halo needed without a background
        p = np.pad(halo, 1); halo = halo | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    halo &= ~mask
    ink = ink & ~edge
    # eyes: the visible white gets a 1px black outline around it
    ew = (eyew / np.maximum(al, 1e-3)) > 0.4
    pe = np.pad(ew, 1)
    ring = (pe[:-2, 1:-1] | pe[2:, 1:-1] | pe[1:-1, :-2] | pe[1:-1, 2:]) & ~ew
    ink = (ink | ew) & ~ring
    return mask | halo, ink & mask        # mask (incl. halo), white pixels

yy, xx = np.mgrid[0:H, 0:W]
def background(t):
    """A square tunnel rolling towards you: depth bands XOR angle sectors, with a slow roll."""
    x, y = xx - 47.5, (yy - 31.5) * 1.3
    r = t * 0.06
    xr, yr = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
    d = 64 / np.maximum(np.maximum(abs(xr), abs(yr)), 1)
    ang = np.arctan2(yr, xr)
    ring = ((d + t * 0.35) % 1) < 0.22               # thin receding rings
    ray = ((ang * 6 / math.pi + t * 0.02) % 1) < 0.10 # thin radiating lines
    return ring | ray

frames = []
for t in range(96):
    yaw = int(round(40 * math.sin(t * 2 * math.pi / 96) / 10)) * 10
    jaw = (0, 15, 30, 15, 0, 0, 30, 15, 0, 15, 30, 0)[(t // 2) % 12] if (t // 24) % 2 == 0 else 0
    m, ink = head1(yaw, jaw)
    hw = m.shape[1]; x0 = (W - hw) // 2 + int(round(6 * math.sin(t * 2 * math.pi / 64)))
    scr = np.ones((H, W), bool)                      # no background: blank (unlit) screen
    y0 = H - HH
    xs = slice(max(x0, 0), min(x0 + hw, W)); cs = slice(xs.start - x0, xs.stop - x0)
    region = scr[y0:y0 + HH, xs]
    region[m[:, cs]] = ink[:, cs][m[:, cs]]
    frames.append(Image.fromarray(np.where(scr, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST))
frames[0].save('out/preview.gif', save_all=True, append_images=frames[1:], duration=80, loop=0)
frames[12].save('out/preview_still.png'); frames[40].save('out/preview_still2.png')
# a real-size pose sheet
sheet = np.zeros((HH * 3 + 8, 9 * 70), bool)
for i, y in enumerate(range(-40, 41, 10)):
    for j, jw in enumerate((0, 15, 30)):
        m, ink = head1(y, jw); w = min(m.shape[1], 70)
        sheet[j * (HH + 4):j * (HH + 4) + HH, i * 70:i * 70 + w] = np.where(m, ink, True)[:, :w]
Image.fromarray(np.where(sheet, 200, 40).astype(np.uint8)).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save('out/sheet_1bit.png')
print('ok', S)

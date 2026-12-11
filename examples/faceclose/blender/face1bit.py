"""Full-screen 1-bit conversion of the 4x close-up renders: True = black LCD pixel."""
import sys, os, numpy as np
from PIL import Image, ImageDraw

def to1bit(path):
    a = np.asarray(Image.open(path).convert('RGBA')).astype(float) / 255
    def down(ch): return np.asarray(Image.fromarray((ch * 255).astype(np.uint8)).resize((96, 64), Image.BOX)) / 255
    al = down(a[..., 3])
    lum = down(a[..., 0] * a[..., 3] + (1 - a[..., 3]))            # off the face: blank (white)
    eyew = down((a[..., 0] - a[..., 1]).clip(0) * a[..., 3])
    black = lum < 0.5
    mask = al > 0.5                                                 # silhouette: 1px black edge
    pm = np.pad(mask, 1)
    black |= mask & ~(pm[:-2, 1:-1] & pm[2:, 1:-1] & pm[1:-1, :-2] & pm[1:-1, 2:])
    ew = eyew / np.maximum(al, 1e-3) > 0.4                          # eye whites, outlined
    pe = np.pad(ew, 1)
    ring = (pe[:-2, 1:-1] | pe[2:, 1:-1] | pe[1:-1, :-2] | pe[1:-1, 2:]) & ~ew
    return (black & ~ew) | ring

if __name__ == '__main__':
    d, names = sys.argv[1], sys.argv[2:]
    S = 3; cols = 4; rows = (len(names) + cols - 1) // cols
    sheet = Image.new('L', (cols * (96 * S + 8), rows * (64 * S + 20)), 60); dr = ImageDraw.Draw(sheet)
    out = {}
    for i, n in enumerate(names):
        b = to1bit(f'{d}/{n}.png'); out[n] = b
        im = Image.fromarray(np.where(b, 40, 200).astype(np.uint8)).resize((96 * S, 64 * S), Image.NEAREST)
        x, y = (i % cols) * (96 * S + 8), (i // cols) * (64 * S + 20)
        sheet.paste(im, (x, y + 16)); dr.text((x + 2, y + 2), n, fill=255)
    sheet.save(f'{d}/sheet.png'); np.savez_compressed(f'{d}/faces.npz', **out)

#!/usr/bin/env python3
"""Pipe racer: the look, as a reference model. Inside a pipe, a pixel's appearance depends only on
its depth along the pipe and its angle around it, both fixed per bend shape. So each bend shape is a
pre-built map of 2-bit depth and 2-bit angle (four 1-bit planes), and a frame is

    pixel = depth_stripe(depth + run phase) XOR angle_stripe(angle + spin phase)   (or dark: the far end)

which native code makes with LDM of the planes and AND / OR / XOR runs: no per-pixel work at run time.
Moving forward advances the run phase (rings rush at you), twisting the pipe advances the spin phase.

Bends: the pipe's centreline curves off toward (bx, by); a ring at depth z has screen radius F R / z and
its centre is displaced by F (bx, by) z (the curve's offset grows with z^2, seen at depth z). Splits: two
openings at the far end, pre-built per distance slot. All original. 1 = dark."""
import math

W, H = 96, 56                       # the view: bands 0..6 (band 7: the panel)
CX, CY = 47.5, 27.5
F, R = 30.0, 1.6                    # focal length (pixels), pipe radius
ZMAX = 10.0                         # beyond: the dark far end
DK, AK = 3.0, 12                    # depth stripes per unit depth; angle stripes around the pipe


def ring_at(px, py, bx, by):
    """The depth z whose ring passes through pixel (px, py), and the angle there (None: the far end)."""
    lo, hi = 0.3, ZMAX                   # radius minus distance falls with z: bisect
    def f(z):
        cx, cy = CX + F * bx * z, CY + F * by * z
        return F * R / z - math.hypot(px - cx, py - cy)
    if f(hi) > 0: return None
    if f(lo) < 0: return lo, math.atan2(py - CY, px - CX)
    for _ in range(30):
        m = (lo + hi) / 2
        if f(m) > 0: lo = m
        else: hi = m
    z = (lo + hi) / 2
    cx, cy = CX + F * bx * z, CY + F * by * z
    return z, math.atan2(py - cy, px - cx)


def build_map(bx, by, levels=4):
    """-> per pixel (depth index, angle index) or None (far end); depth index cycles over 4 * levels."""
    m = []
    for y in range(H):
        row = []
        for x in range(W):
            r = ring_at(x + 0.5, y + 0.5, bx, by)
            if r is None: row.append(None); continue
            z, a = r
            row.append((int(z * DK * levels) % (4 * levels), int((a / (2 * math.pi) + 1) * AK * levels) % (4 * levels)))
        m.append(row)
    return m


def render(m, run, spin, levels=4):
    """run, spin: phases in 1/levels of a stripe. Stripes are 2 states of `levels` steps each."""
    px = [[1] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            v = m[y][x]
            if v is None: continue
            d, a = v
            ds = ((d - run) // (2 * levels)) & 1
            as_ = ((a + spin) // (2 * levels)) & 1
            fade = (x + y) & 1 if v[0] >= 0 else 0
            px[y][x] = ds ^ as_
    return px


def to_image(px, scale=3):
    from PIL import Image
    im = Image.new("L", (W, len(px)), 255)
    for y, row in enumerate(px):
        for x, v in enumerate(row):
            if v: im.putpixel((x, y), 0)
    return im.resize((W * scale, len(px) * scale), Image.NEAREST)


def demo(out="pipe-model.gif"):
    """A run: straight, bend right, straight, bend up, bend left, with the pipe spinning slowly."""
    plan = [(0, 0)] * 20 + [(0.01 * k, 0) for k in range(1, 6)] + [(0.05, 0)] * 25 + \
           [(0.01 * k, 0) for k in range(4, -1, -1)] + [(0, -0.01 * k) for k in range(1, 6)] + [(0, -0.05)] * 25 + \
           [(-0.01 * k, -0.01 * (5 - k)) for k in range(6)] + [(-0.05, 0)] * 25 + [(0.01 * k - 0.05, 0) for k in range(6)]
    cache, frames = {}, []
    for i, (bx, by) in enumerate(plan):
        key = (round(bx, 4), round(by, 4))
        if key not in cache: cache[key] = build_map(bx, by)
        frames.append(to_image(render(cache[key], 3 * i, i // 2)).convert("P"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=True)
    print(f"{len(frames)} frames, {len(cache)} maps -> {out}")


if __name__ == "__main__":
    demo()

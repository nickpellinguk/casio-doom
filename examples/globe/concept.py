#!/usr/bin/env python3
"""Concept render: a rotating globe with continents and country borders, 96 x 64, 1-bit, no dither.

Land is black, sea white; country borders are 1-pixel white lines through the land; the globe's limb is a black
circle. The axis is tilted 23.4 degrees (as the Earth's), and the globe turns once in NF frames.

Map data: Natural Earth 1:110m admin-0 countries (public domain), fetched as GeoJSON:
    curl -L -o countries.geojson \\
      https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson
    python3 examples/globe/concept.py countries.geojson     -> examples/globe/concept.gif, concept.png
"""
import os, sys, json, math
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 96, 64
R = 30.0                                   # globe radius, pixels
CX, CY = 47.5, 31.5
TILT = math.radians(23.4)
NF = 72                                    # frames a turn
UP = 4                                     # draw at 4x, then reduce by majority


def load(path):
    """Outer rings of every country, in radians, each tagged with its country's index (1..)."""
    rings = []
    for ci, f in enumerate(json.load(open(path))["features"], 1):
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for p in polys:
            for ring in p[:1]:                               # outer rings only (110m has no holes of note)
                rings.append((ci, np.radians(np.array(ring, float))))
    return rings


def densify(ring, step=math.radians(2)):
    """Add points along long edges so they bend with the sphere."""
    out = []
    for a, b in zip(ring[:-1], ring[1:]):
        n = max(1, int(math.ceil(np.abs(b - a).max() / step)))
        for t in range(n): out.append(a + (b - a) * t / n)
    out.append(ring[-1])
    return np.array(out)


def to_xyz(ll):
    lon, lat = ll[:, 0], ll[:, 1]
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)


def view(xyz, rot):
    """Turn the globe by rot about its axis, then tilt the axis toward the viewer's right. Returns (screen x right,
    screen y up, depth toward the viewer)."""
    c, s = math.cos(rot), math.sin(rot)
    x, y, z = xyz[:, 0] * c - xyz[:, 1] * s, xyz[:, 0] * s + xyz[:, 1] * c, xyz[:, 2]
    # x toward the viewer, y right, z up; tilt about the viewer axis
    ct, st = math.cos(TILT), math.sin(TILT)
    sy, sz = y * ct - z * st, y * st + z * ct
    return sy, sz, x


def clip_ring(ring_xyz, rot):
    """Project the front-facing part of a ring; where it goes behind, follow the limb round (so the land fills
    correctly). Returns screen points at UP scale."""
    sx, sy, d = view(ring_xyz, rot)
    pts = []
    n = len(d)
    for i in range(n):
        j = (i + 1) % n
        if d[i] >= 0: pts.append((sx[i], sy[i]))
        if (d[i] >= 0) != (d[j] >= 0):                     # crossing the limb: the point on it
            t = d[i] / (d[i] - d[j])
            px, py = sx[i] + (sx[j] - sx[i]) * t, sy[i] + (sy[j] - sy[i]) * t
            m = math.hypot(px, py) or 1
            pts.append((px / m, py / m))
    if not pts: return None
    # where consecutive points both lie on the limb with a hidden stretch between, walk the limb round
    out = []
    for k, p in enumerate(pts):
        out.append(p)
        q = pts[(k + 1) % len(pts)]
        if abs(math.hypot(*p) - 1) < 1e-6 and abs(math.hypot(*q) - 1) < 1e-6:
            a0, a1 = math.atan2(p[1], p[0]), math.atan2(q[1], q[0])
            da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            for t in np.linspace(0, 1, 12)[1:-1]:
                a = a0 + da * t; out.append((math.cos(a), math.sin(a)))
    return [((CX + R * x) * UP, (CY - R * y) * UP) for x, y in out]


MW, MH = 2048, 1024                         # the land map, equirectangular


def land_map(rings_ll):
    im = Image.new("I", (MW, MH), 0); d = ImageDraw.Draw(im)
    for ci, rg in rings_ll:
        lon, lat = np.degrees(rg[:, 0]), np.degrees(rg[:, 1])
        d.polygon(list(zip((lon + 180) / 360 * MW, (90 - lat) / 180 * MH)), fill=ci)
    return np.array(im)


def frame(rings, lmap, rot):
    # each screen pixel, sampled UP x UP times: back onto the sphere, un-tilt, un-turn, to lon/lat, to the map
    o = (np.arange(UP) + 0.5) / UP
    xs = (np.arange(W)[:, None] + o[None]).ravel(); ys = (np.arange(H)[:, None] + o[None]).ravel()
    X, Y = np.meshgrid((xs - CX - 0.5) / R, (CY + 0.5 - ys) / R)
    inside = X * X + Y * Y < 1
    D = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    ct, st = math.cos(TILT), math.sin(TILT)
    y, z, x = X * ct + Y * st, -X * st + Y * ct, D          # un-tilt (view() tilts by +TILT)
    c, s = math.cos(-rot), math.sin(-rot)
    x, y = x * c - y * s, x * s + y * c                     # un-turn
    lon = np.arctan2(y, x); lat = np.arcsin(np.clip(z, -1, 1))
    mi = np.clip(((math.pi / 2 - lat) / math.pi * MH).astype(int), 0, MH - 1)
    mj = ((lon + math.pi) / (2 * math.pi) * MW).astype(int) % MW
    cid = np.where(inside, lmap[mi, mj], 0)
    a = (cid > 0).reshape(H, UP, W, UP).mean((1, 3)) > 0.5
    # each pixel's country: the most common among its samples
    blk = cid.reshape(H, UP, W, UP).transpose(0, 2, 1, 3).reshape(H, W, UP * UP)
    own = np.array([[np.bincount(v).argmax() if v.any() else 0 for v in row] for row in blk])
    own = np.where(a, own, 0)
    # borders: a land pixel whose country differs from its right or lower neighbour (also land), in white
    bd = np.zeros_like(a)
    bd[:, :-1] |= a[:, :-1] & a[:, 1:] & (own[:, :-1] != own[:, 1:]) & (own[:, 1:] > 0)
    bd[:-1] |= a[:-1] & a[1:] & (own[:-1] != own[1:]) & (own[1:] > 0)
    ink = a & ~bd
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - CX, yy - CY)
    ink[(r > R - 0.5) & (r <= R + 0.5)] = True
    ink[r > R + 0.5] = False
    return ink


def save_gif(fr, path, ms=80):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fr]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    ll = load(sys.argv[1])
    lmap = land_map(ll)
    rings = None
    fr = [frame(rings, lmap, 2 * math.pi * f / NF) for f in range(NF)]
    save_gif(fr, os.path.join(HERE, "concept.gif"))
    pick = fr[::NF // 8][:8]
    sheet = np.vstack([np.hstack([np.pad(f, 1, constant_values=True) for f in pick[r * 4:(r + 1) * 4]]) for r in range(2)])
    Image.fromarray(np.where(sheet, 40, 200).astype(np.uint8)).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(os.path.join(HERE, "concept.png"))

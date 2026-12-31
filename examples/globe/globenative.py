#!/usr/bin/env python3
"""A rotating globe, live on the NM-320: continents black, country borders white, the limb a black circle.

With the axis upright, every screen row is one latitude. So each row y has its own 256-byte map page: the land
along that latitude in 128 longitude cells (2.8 degrees each), written twice over so an index up to 254 wraps
for free, and pre-masked with row y's bit in the LCD byte (land = that bit, sea and borders = 0). Each pixel
(x, y) keeps one fixed number, c0: the longitude cell it shows when the globe is at rest. The spin F (0..127)
sits in I0's low byte, the row's page in I0's high byte, and the pixel is one 18-cycle ld_ro: map_y[F + c0].

Per frame (straight to the LCD, no bitmap):
  per band, the 8-column chunks the globe touches, each:
    8 rows: the row's page into $78, its 8 c0 into $08..$0F, 8 lookups into $48..$4F, ORed into $00..$07
    AND the disc mask, OR the limb ring, send the 8 bytes; zeros for the chunks either side
  F -= STEP (the globe turns west to east)

    python3 globenative.py rec MS      run the loop ROM for MS ms, check every shown frame, write globe.gif
    python3 globenative.py rom         out/rom-globe
Map data: Natural Earth 1:110m admin-0 countries (public domain). The cells derived from it are kept in
globe-cells.bin; with GLOBE_GEOJSON=path they are made again from the GeoJSON.
"""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
for p in (HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")):
    sys.path.insert(0, p)
import native as N            # doom/native.py: make_rom
from asm import Asm, CMD, DAT
import drawkernel as DK

W, H = 96, 64
R = 30.0                       # globe radius, pixels; centre (48, 32), between pixels
CX, CY = 48.0, 32.0
NL = 128                       # longitude cells
STEP = 1                       # cells a frame
CODE = 0x1800
STREAM = 0x2000                # the per-group data (rom1)
ROWS = [y for y in range(H) if abs(CY - y - 0.5) < R]
PAGES = [p for p in range(0x80, 0xC0) if p not in (0x9F, 0xA0, 0xB1)][:len(ROWS)]    # the kept firmware's pages
assert len(PAGES) == len(ROWS)
PAGE = dict(zip(ROWS, PAGES))
CELLS = os.path.join(HERE, "globe-cells.bin")


def lcdmask(w): return (0x8 >> (w % 4)) << (4 * (w // 4))


# ---- geometry: the disc, the ring, each pixel's c0
yy, xx = np.mgrid[0:H, 0:W]
U = (xx + 0.5 - CX) / R; V = (CY - yy - 0.5) / R
RR = np.hypot(U, V) * R
INSIDE = RR < R - 0.5
RING = (RR >= R - 0.5) & (RR < R + 0.5)
RHO = np.sqrt(np.clip(1 - V * V, 1e-9, 1))
C0 = np.where(INSIDE, np.round(np.arcsin(np.clip(U / RHO, -1, 1)) / (2 * math.pi / NL)).astype(int) % NL, 0)


# ---- the map cells: a country id for each (row, longitude cell)
def cells_from_geojson(path):
    from PIL import Image, ImageDraw
    MW, MH = 4096, 2048
    im = Image.new("I", (MW, MH), 0); d = ImageDraw.Draw(im)
    for ci, f in enumerate(json.load(open(path))["features"], 1):
        g = f["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            ring = np.array(poly[0], float)
            d.polygon(list(zip((ring[:, 0] + 180) / 360 * MW, (90 - ring[:, 1]) / 180 * MH)), fill=ci)
    m = np.array(im)
    out = np.zeros((len(ROWS), NL), np.uint8)
    for i, y in enumerate(ROWS):
        lat = math.asin((CY - y - 0.5) / R)
        mi = min(MH - 1, int((math.pi / 2 - lat) / math.pi * MH))
        for j in range(NL):                                  # the cell's most common id along its width
            js = ((j + (np.arange(16) + 0.5) / 16) / NL * MW).astype(int) % MW
            out[i, j] = np.bincount(m[mi, js]).argmax()
    return out


def cells():
    if os.environ.get("GLOBE_GEOJSON"):
        c = cells_from_geojson(os.environ["GLOBE_GEOJSON"]); c.tofile(CELLS); return c
    return np.fromfile(CELLS, np.uint8).reshape(len(ROWS), NL)


def map_pages(c):
    """Row y's page: land (not border) = row y's LCD bit, twice over."""
    land = c > 0
    bd = np.zeros_like(land)
    bd |= land & np.roll(land, -1, 1) & (c != np.roll(c, -1, 1))              # east
    bd[:-1] |= land[:-1] & land[1:] & (c[:-1] != c[1:])                        # the row below
    ink = land & ~bd
    # the grid, dotted, on the sea: meridians every 45 degrees (on alternate rows), parallels at 0, 30 and 60
    # degrees north and south (the nearest row; on alternate cells)
    lat = np.degrees(np.arcsin([(CY - y - 0.5) / R for y in ROWS]))
    par = {int(np.argmin(abs(lat - t))) for t in (-60, -30, 0, 30, 60)}
    grid = np.zeros_like(land)
    for i, y in enumerate(ROWS):
        if y % 2 == 0: grid[i, ::NL // 8] = True
        if i in par: grid[i, ::2] = True
    ink |= grid & ~land
    pages = {}
    for i, y in enumerate(ROWS):
        row = bytes(lcdmask(y % 8) if v else 0 for v in ink[i])
        pages[y] = row + row
    return pages


def picture(pages, F):
    """The model: (64, 96) bool, True = ink, for spin F."""
    img = np.zeros((H, W), bool)
    for y in ROWS:
        pg = pages[y]
        for x in range(W):
            if INSIDE[y, x]: img[y, x] = pg[F + C0[y, x]] != 0
    return img | RING


# ---- the per-band chunk lists and the stream
def chunks(b):
    used = (INSIDE | RING)[8 * b:8 * b + 8].any(0)
    cs = [c for c in range(12) if used[8 * c:8 * c + 8].any()]
    return cs[0], cs[-1]


def stream():
    out = bytearray()
    for b in range(8):
        c0, c1 = chunks(b)
        for c in range(c0, c1 + 1):
            xs = range(8 * c, 8 * c + 8)
            for k in range(8):
                y = 8 * b + k
                # off the disc: any page whose land is this row's own bit (the mask then clears it)
                out.append(PAGE.get(y) or PAGE[next(r for r in ROWS if r % 8 == y % 8)])
                out += bytes(int(C0[y, x]) for x in xs)
            if interior(b, c): continue
            out += bytes(sum(lcdmask(k) for k in range(8) if INSIDE[8 * b + k, x]) for x in xs)
            out += bytes(sum(lcdmask(k) for k in range(8) if RING[8 * b + k, x]) for x in xs)
    return bytes(out)


# ---- code
def interior(b, c):
    """Chunk c of band b lies wholly inside the disc: no mask, no ring (and none in the stream)."""
    return bool(INSIDE[8 * b:8 * b + 8, 8 * c:8 * c + 8].all())


def emit_grp(a):
    """GRP: one 8 x 8 chunk from the stream at IY, sent to the LCD; GRPI, one wholly inside the disc."""
    a.label("GRPI"); a.ld(0x71, 0); a.jmp("grp0")
    a.label("GRP"); a.ld(0x71, 1)
    a.label("grp0")
    for k in range(8):
        a.ldm(0x78, 0x78, ireg=1)                                  # the row's page (I0 = page : F)
        a.ldm(0x08, 0x0F, ireg=1, bank1=False)                     # its 8 c0
        for i in range(8): a.ld_ro(0x48 + i, 0x08 + i)
        if k == 0:
            for i in range(8): a.movrr0(0x00 + i, 0x48 + i)
        else: a.orm0(0x00, 0x48, 8)
    a.sb(0x71, 1); a.jmp("grp1", cc="NZ")                          # GRPI: straight out
    a.ldm(0x50, 0x57, ireg=1); a.andm0(0x00, 0x50, 8)              # the disc
    a.ldm(0x50, 0x57, ireg=1); a.orm0(0x00, 0x50, 8)               # the ring
    a.label("grp1")
    for i in range(8): a.movrr(0x58 + i, 0x00 + i)
    a.stlem(0x58, 0x5F, DAT)
    a.rtn()


def zeros(a, n):
    if n:
        a.ldm_fill(0x58, 0x5F, 0)
        for _ in range(n): a.stlem(0x58, 0x5F, DAT)


def build_loop():
    a = Asm(CODE); a.pst("IE", 0)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)                     # the display on
    a.label("A")
    a.ld0(0x38, 0)                                                 # F lives in I0's low byte
    a.label("fr")
    a.ldw(1, STREAM)
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        c0, c1 = chunks(b)
        zeros(a, c0)
        for c in range(c0, c1 + 1): a.cal("GRPI" if interior(b, c) else "GRP")
        zeros(a, 11 - c1)
    a.label("SHOT")
    a.ad(0x38, (256 - STEP) & 0xFF); a.an0(0x38, NL - 1)
    a.label("B")
    a.jmp("fr")
    emit_grp(a)
    return a


def rom(a, name="rom-globe"):
    if os.environ.get("NMOPT", "all") not in ("off", "0", "none", ""):
        import nmopt                                               # tools/nmopt.py; NMOPT=off skips it
        nmopt.optimize([a], a.labels["GRP"], passes=nmopt.PASSES)
    b = a.assemble()
    s = stream()
    assert CODE + len(b) <= STREAM and STREAM + len(s) <= 0x4000, (len(b), len(s))
    pages = map_pages(cells())
    blobs = [(CODE, b), (STREAM, s)] + [(PAGE[y] << 8, pages[y]) for y in ROWS]
    return N.make_rom(blobs, name), len(b), len(s), pages


def record(dst, labels, ms):
    import subprocess, tempfile
    d = tempfile.mkdtemp()
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_SHOT=f"{labels['SHOT']:04X}")
    sc = os.path.join(d, "s.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {d}\nwait {ms}\nrecord off\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = [int(l.split()[2]) for l in out.splitlines() if l.startswith("SHOT ")]
    frames = []
    for i, c in enumerate(cyc):
        p = os.path.join(d, f"frame{i:05d}.pgm")
        if os.path.exists(p):
            b = open(p, "rb").read(); parts = b.split(maxsplit=4)
            w, h = int(parts[1]), int(parts[2])
            frames.append((c, np.frombuffer(parts[4][-w * h:], np.uint8).reshape(h, w)))
    return frames


def save_gif(frames, cycles, path, hz=910_000):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    t = [round((c - cycles[0]) * 100 / hz) for c in cycles] + [round((2 * cycles[-1] - cycles[-2] - cycles[0]) * 100 / hz)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(t, t[1:])], loop=0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "rec"
    a = build_loop(); dst, n, ns, pages = rom(a)
    print(dst, n, "bytes of code,", ns, "bytes of stream")
    if cmd == "rec":
        fr = record(dst, a.labels, int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
        cyc = np.diff([c for c, _ in fr])
        print(len(fr), "frames; cycles a frame", cyc.min(), int(cyc.mean()), cyc.max())
        pics = [picture(pages, F) for F in range(NL)]
        first = fr[0][1] < 128
        F0 = next(F for F in range(NL) if (pics[F] == first).all())
        ok = sum(bool(((img < 128) == pics[(F0 - STEP * i) % NL]).all()) for i, (c, img) in enumerate(fr))
        print(ok, "of", len(fr), f"shown frames match the model exactly (from F = {F0})")
        save_gif([img < 128 for _, img in fr], [c for c, _ in fr], os.path.join(HERE, "globe.gif"))

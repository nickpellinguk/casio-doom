#!/usr/bin/env python3
"""Native back end for the edge-flag teapot (fx-7000G, NM-320), measured on fxbench.

Python (edgeflag.py) does the front end for one view: projection, culling, grouping, and cutting
every edge into a segment record with x in 8.8 fixed point, biased so the toggled column is x's
high byte. The native code then does the rest of the frame:

- walk: per segment (8-byte record: entry address for row0 mod 8, rows, page offset, dx, x with
  the band's base folded in), one unrolled pass per row that XORs the row's bit into the byte for
  (band, column) and steps x by dx;
- fill: a running XOR along each band row, 8 bytes per chunk (the first group fills the frame);
- merge (later groups): in one pass per 8-byte chunk, fill the image and the mask (seeded with $FF,
  so inverted) and merge frame = frame AND NOT mask OR image with andm / orm;
- the LCD copy.

Buffers are in the LCD's own layout (a byte is 8 rows of one column; rows 0-3 are bits 3..0, rows
4-7 bits 7..4; 1 = black), 128 bytes per band so a band and its successor share a page.
`expected()` replays the same integer arithmetic in Python, so the RAM must match it exactly.
"""
import math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "tools"))
import edgeflag as E
import extrom
from asm import Asm, CMD, DAT

CODE = 0x8000                   # code
STREAM = 0x8800                 # frame data (ends before the kept firmware at $9FD0)
F, G, M = 0x40, 0x44, 0x48      # RAM pages: frame, image, mask (1K each)
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]


# ---------------------------------------------------------------- front end (Python, for now)

def groups(parts, cam):
    """edgeflag.render's grouping without the merged top: [[(part, sx, sy, img, mask)], ...]."""
    facing = E.OCTN @ cam[2] > 0
    gs, info = [], []
    for p in sorted(parts, key=lambda p: (p.ref - E.C0) @ cam[2]):
        sx, sy, _ = E.project(p.V, cam)
        ie, me, _ = E.edges(p, sx, sy, facing)
        vs = sorted({v for e in me | ie for v in e})
        if not vs: continue
        box = (math.floor(min(sx[vs])), math.floor(min(sy[vs])), math.ceil(max(sx[vs])), math.ceil(max(sy[vs])))
        hit = lambda b: not (b[2] < box[0] or box[2] < b[0] or b[3] < box[1] or box[3] < b[1])
        g = max([k + 1 for k, grp in enumerate(gs) if any(hit(info[n][5]) for n in grp)] + [0])
        if g == len(gs): gs.append([])
        gs[g].append(len(info)); info.append((p, sx, sy, me ^ ie, me, box))   # black = mask xor white
    return [[info[n] for n in g] for g in gs]


def segments(es, sx, sy):
    out = []
    for a, b in es:
        x0, y0, x1, y1 = sx[a], sy[a], sx[b], sy[b]
        if y0 > y1: x0, y0, x1, y1 = x1, y1, x0, y0
        j0, j1 = max(0, math.ceil(y0 - .5)), min(E.H, math.ceil(y1 - .5))
        if j1 <= j0: continue
        s = (x1 - x0)/(y1 - y0)
        X, DX = round((x0 + s*(j0 + .5 - y0))*256) + 127, round(s*256)
        for k in range(j1 - j0):                     # all toggles land on screen columns 0..94
            assert 0 <= (X + k*DX) >> 8 <= 94, "teapot off screen"
        while j1 - j0 > 255:
            out.append((j0, 255, DX, X)); X += 255*DX; j0 += 255
        out.append((j0, j1 - j0, DX, X))
    return out


ENTRY = {}                      # R0..R7 addresses, filled in by build_code()


def SEG(s):
    """Segment record, everything per-row-position precomputed: [entry lo, entry hi, rows, page
    offset, dx lo, dx hi, x lo, x hi + band base]."""
    row0, n, dx, X = s
    e = ENTRY[row0 & 7]
    return bytes([e & 0xFF, e >> 8, n, row0 >> 4, dx & 0xFF, (dx >> 8) & 0xFF, X & 0xFF,
                  ((X >> 8) + ((row0 >> 3) & 1)*128) & 0xFF])


def frame(parts, cam):
    """The frame stream, plus the plan for expected()."""
    st, plan = bytearray(), []
    rec = lambda s: bytes([s[0], s[1], s[2] & 0xFF, (s[2] >> 8) & 0xFF, s[3] & 0xFF, s[3] >> 8])
    term = bytes(8)
    for k, grp in enumerate(groups(parts, cam)):
        c0 = max(0, min(t[5][0] for t in grp)); c1 = min(94, max(t[5][2] for t in grp))
        r0 = max(0, min(t[5][1] for t in grp)); r1 = min(E.H - 1, max(t[5][3] for t in grp))
        b0, nb, nch = r0//8, r1//8 - r0//8 + 1, (c1 - c0 + 8)//8
        img = [s for p, sx, sy, bl, me, box in grp for s in segments(bl, sx, sy)]
        msk = [s for p, sx, sy, bl, me, box in grp for s in segments(me, sx, sy)] if k else []
        st += bytes([1 if k else 0, nb, nch, b0 >> 1, ((b0 & 1) << 7) + 1 + c0])
        st += b"".join(SEG(s) for s in img) + term
        if k: st += b"".join(SEG(s) for s in msk) + term
        plan.append((k, b0, nb, c0, nch, img, msk))
    st += bytes([0xFF])
    return bytes(st), plan


# ---------------------------------------------------------------- exact Python model of the native code

def expected(plan):
    ram = np.zeros(0x2000, np.uint8)
    adr = lambda page, b, col: (page - 0x40 + (b >> 1)) * 256 + (b & 1) * 128 + 1 + col

    def walk(page, segs):
        for row0, n, dx, X in segs:
            for k in range(n):
                r = row0 + k; ram[adr(page, r >> 3, ((X + k*dx) >> 8) & 0xFF)] ^= BIT[r & 7]

    def band_bytes(b0, nb, c0, nch):
        return [adr(F, b, c0) + i for b in range(b0, b0 + nb) for i in range(8*nch)]

    def fill(page, b0, nb, c0, nch, seed):
        for b in range(b0, b0 + nb):
            acc = seed
            for i in range(8*nch):
                a = adr(page, b, c0) + i; acc ^= ram[a]; ram[a] = acc

    for k, b0, nb, c0, nch, img, msk in plan:
        if not k:
            walk(F, img); fill(F, b0, nb, c0, nch, 0); continue
        for a in band_bytes(b0, nb, c0, nch):
            ram[a + (G - F)*256] = 0; ram[a + (M - F)*256] = 0
        walk(G, img); walk(M, msk)
        fill(G, b0, nb, c0, nch, 0); fill(M, b0, nb, c0, nch, 0xFF)
        for a in band_bytes(b0, nb, c0, nch):
            ram[a] = ram[a] & ram[a + (M - F)*256] | ram[a + (G - F)*256]
    return ram


def to_image(ram):
    img = np.full((64, 96), 255, np.uint8)
    for y in range(64):
        for x in range(96):
            b = y >> 3
            if ram[(b >> 1)*256 + (b & 1)*128 + 1 + x] & BIT[y & 7]: img[y, x] = 0
    return img


# ---------------------------------------------------------------- native code

def build_code():
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)               # display on
    a.label("A")
    # clear the frame buffer: 1K of zeros
    for r in range(0x68, 0x70): a.ld(r, 0)
    a.ldw(2, F*256 - 1); a.ld(0x64, 128)
    a.label("clrF"); a.stm(0x68, 0x6F, ireg=2); a.sb(0x64, 1); a.jmp("clrF", cc="NZ")
    a.ldw(1, STREAM)
    a.label("group")
    a.ldm(0x13, 0x17, ireg=1, bank1=False)                    # kind nb nch pgoff lo
    a.movrr(0x57, 0x13); a.sb(0x57, 0xFF); a.jmp("done", cc="NZ", neg=True)
    a.movrr(0x57, 0x13); a.an(0x57, 0xFF); a.jmp("later", cc="NZ")
    # first group: image straight into the frame, then fill
    a.ld0(0x07, F); a.cal("walk")
    a.ld0(0x07, F); a.ld0(0x00, 0); a.cal("fill")
    a.jmp("group")
    a.label("later")
    a.ld0(0x07, G); a.cal("clear"); a.ld0(0x07, M); a.cal("clear")
    a.ld0(0x07, G); a.cal("walk"); a.ld0(0x07, M); a.cal("walk")
    a.cal("merge")
    a.jmp("group")
    a.label("done")
    lcd(a)
    a.label("B"); a.jmp("B")

    emit_backend(a)
    return a


def emit_backend(a, walk=True):
    """Subroutines clear, fill, merge and walk (group header in bank-0 $13-$17, buffer page in $07)."""
    # ---- band iteration shared by clear/fill/merge: $60 page, $61 lo, $62 bands left
    def bands_begin(a, tag):
        a.movrr(0x60, 0x16); a.addrr(0x60, 0x07)              # page = base + pgoff
        a.movrr(0x61, 0x17); a.movrr(0x62, 0x14)
        a.label(tag)

    def bands_next(a, tag):
        a.sb(0x61, 0x80); a.movrr0(0x01, 0x61); a.movrr(0x57, 0x01); a.an(0x57, 0x80)
        nx = tag + "_n"; a.jmp(nx, cc="NZ"); a.sb(0x60, 0xFF); a.label(nx)
        a.sb(0x62, 1); a.jmp(tag, cc="NZ")

    def point(a, ireg, hi_reg, minus1):                       # pointer ireg = page:lo (or lo - 1)
        lo, hi = {0: (0x38, 0x78), 1: (0x39, 0x79), 2: (0x3A, 0x7A), 3: (0x3B, 0x7B)}[ireg]
        a.movrr0(0x01, hi_reg); a.movrr(hi, 0x01)
        a.movrr0(0x01, 0x61)
        if minus1:
            a.movrr(0x57, 0x01); a.sb(0x57, 1); a.movrr0(lo, 0x57)
        else:
            a.movrr(0x57, 0x01); a.movrr0(lo, 0x57)

    # ---- clear: zero the group's chunks in buffer $0F
    a.label("clear")
    bands_begin(a, "clb")
    point(a, 2, 0x60, True); a.movrr(0x64, 0x15)
    a.label("clc"); a.stm(0x68, 0x6F, ireg=2); a.sb(0x64, 1); a.jmp("clc", cc="NZ")
    bands_next(a, "clb")
    a.rtn()

    # ---- fill: running XOR along each band row, seed $00
    a.label("fill")
    a.movrr(0x65, 0x00)                                       # keep the seed
    bands_begin(a, "flb")
    point(a, 0, 0x60, False); point(a, 2, 0x60, True)
    a.movrr0(0x00, 0x65); a.movrr(0x64, 0x15)
    a.label("flc")
    a.ldm(0x48, 0x4F, ireg=0)
    a.xorrr(0x48, 0x00)
    for k in range(7):
        a.movrr0(0x02, 0x48 + k); a.xorrr(0x49 + k, 0x02)
    a.movrr0(0x00, 0x4F)
    a.stm(0x48, 0x4F, ireg=2)
    a.sb(0x64, 1); a.jmp("flc", cc="NZ")
    bands_next(a, "flb")
    a.rtn()

    # ---- merge: fill G and M (inverted) and merge F = F & ~M | G, one pass per 8-byte chunk.
    # Only I0, IY and IZ can index (ldm's fourth pointer is the stack): G and M are read through I0
    # (offset loads from page:00, offset in bank-0 $20, page switched per load), F through IY.
    a.label("merge")
    a.movrr(0x66, 0x39); a.movrr0(0x30, 0x79)                 # save the stream pointer (IY)
    a.ld0(0x07, F)
    bands_begin(a, "mgb")
    point(a, 1, 0x60, False); point(a, 2, 0x60, True)          # IY = F page:lo, IZ = one below
    a.movrr0(0x20, 0x61); a.ld0(0x38, 0)                      # offset = lo
    a.movrr0(0x01, 0x60); a.movrr(0x48, 0x01)
    a.sb(0x48, 0x100 - (G - F)); a.movrr0(0x05, 0x48)          # bank0 $05 = G page
    a.sb(0x48, 0x100 - (M - G)); a.movrr0(0x06, 0x48)          # bank0 $06 = M page
    a.ld0(0x00, 0); a.ld0(0x01, 0xFF)                         # fill seeds: image, inverted mask
    a.movrr(0x64, 0x15)
    a.label("mgc")
    a.movrr(0x78, 0x05); a.ldm_ro(0x48, 0x20, 8)              # image toggles -> running XOR
    a.xorrr(0x48, 0x00)
    for k in range(7): a.movrr0(0x02, 0x48 + k); a.xorrr(0x49 + k, 0x02)
    a.movrr0(0x00, 0x4F)
    a.movrr(0x78, 0x06); a.ldm_ro(0x50, 0x20, 8)              # mask toggles -> running XOR, inverted
    a.xorrr(0x50, 0x01)
    for k in range(7): a.movrr0(0x02, 0x50 + k); a.xorrr(0x51 + k, 0x02)
    a.movrr0(0x01, 0x57)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False)                    # frame
    a.andm0(0x08, 0x50, 8); a.orm0(0x08, 0x48, 8)
    a.stm(0x08, 0x0F, ireg=2, bank1=False); a.ad(0x20, 8)
    a.sb(0x64, 1); a.jmp("mgc", cc="NZ")
    a.ld0(0x07, F)
    bands_next(a, "mgb")
    a.movrr0(0x39, 0x66); a.movrr(0x79, 0x30)
    a.rtn()

    if not walk: return
    # ---- walk: segment records from IY into the buffer whose page base is in bank-0 $07
    a.label("walk")
    a.ld0(0x38, 1)                                            # I0 = page:01 while reading bytes
    a.label("wseg")
    a.ldm(0x08, 0x0F, ireg=1, bank1=False)                    # entry lo/hi, rows, page off, dx, x
    a.movrr(0x5D, 0x09); a.an(0x5D, 0xFF); a.jmp("wret", cc="NZ", neg=True)
    a.movrr(0x54, 0x0E); a.movrr(0x55, 0x0F); a.movrr(0x5E, 0x0A)
    a.movrr(0x78, 0x0B); a.addrr(0x78, 0x07); a.movrr(0x7A, 0x0B); a.addrr(0x7A, 0x07)
    a.ijmp(0x08, 0x5D)
    for k in range(8):
        a.label(f"R{k}")
        a.movrr0(0x3A, 0x55)                                  # IZ lo = column + base
        a.ld_ro(0x58, 0x3A)                                   # byte at page:1 + column + base
        a.xr(0x58, BIT[k])
        a.st_inc(0x58, 2)
        a.addm(0x54, 0x0C, 2)                                 # x += dx
        a.sb(0x5E, 1); a.jmp("wseg", cc="NZ", neg=True)
    a.sb(0x55, 0x80)                                          # next band: base flips
    a.movrr0(0x0E, 0x55); a.movrr(0x57, 0x0E); a.an(0x57, 0x80); a.jmp("R0", cc="NZ")
    a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.jmp("R0")            # odd -> even band: next page
    a.label("wret"); a.rtn()


def lcd(a):
    for bank in (0, 1):
        p1 = (0x4 << 1) | bank
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4*bank, 4*bank + 4):
            a.ldw(0, (F + (b >> 1))*256 + (b & 1)*128 + 1); a.ld(0x47, 12)
            a.label(f"lcd{b}"); a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
            a.sb(0x47, 1); a.jmp(f"lcd{b}", cc="NZ")


def build(stream):
    a = build_code(); code = a.assemble()
    assert CODE + len(code) <= STREAM and STREAM + len(stream) <= 0x9FD0, (len(code), len(stream))
    dst = os.path.join(ROOT, "out", "rom-teapot"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code), (STREAM, stream)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


def run(dst, labels, prof=None):
    sc = os.path.join(ROOT, "out", "teapot-bench.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_RAM="0000,C00")
    if prof: env["PROF"] = prof
    out = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = np.array([int(v, 16) for l in out.splitlines() if l.startswith("RAM") for v in l.split()[1:]], np.uint8)
    return cyc, ram


SECTIONS = [("A", "clear frame"), ("group", "group control"), ("clear", "clear"), ("fill", "fill"),
            ("merge", "fill + merge"), ("walk", "walk setup"), ("R0", "walk rows"), ("wret", "group control"),
            ("done", "LCD copy"), ("B", None)]


def profile(view, parts=None):
    parts = parts or E.model()
    a = build_code(); a.assemble(); ENTRY.update({k: a.labels[f'R{k}'] for k in range(8)})
    stream, plan = frame(parts, E.camera(*view))
    dst, labels, ncode = build(stream)
    pf = os.path.join(ROOT, "out", "teapot-prof.txt")
    cyc, ram = run(dst, labels, pf)
    want = expected(plan)
    ok = np.array_equal(ram[:0x400], want[:0x400])                     # the frame buffer
    marks = sorted((labels[l], n) for l, n in SECTIONS)
    per = {}
    for line in open(pf):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if not CODE <= adr < STREAM: continue
        n = next((n for m, n in reversed(marks) if m <= adr), None)
        if n: per[n] = per.get(n, 0) + c
    rows = sum(n for _, _, _, _, _, img, msk in plan for _, n, _, _ in img + msk)
    segs = sum(len(img) + len(msk) for *_, img, msk in plan)
    return dict(view=view, cycles=cyc, exact=ok, per=per, rows=rows, segs=segs, groups=len(plan),
                stream=len(stream), code=ncode, ram=ram, want=want)


if __name__ == "__main__":
    from PIL import Image
    parts = E.model(); shots = []
    for v in E.VIEWS:
        r = profile(v, parts)
        per = "  ".join(f"{k} {c/1000:.0f}k" for k, c in sorted(r['per'].items(), key=lambda kv: -kv[1]))
        print(f"{str(v):16s} {r['cycles']:7,} cycles ({910000/r['cycles']:.1f} fps)  exact={r['exact']}  "
              f"{r['segs']} segments, {r['rows']} rows, {r['groups']} groups, stream {r['stream']} B  | {per}")
        shots.append(to_image(r['ram']))
    sheet = np.vstack([np.hstack(shots[i:i + 4]) for i in range(0, len(shots), 4)])
    Image.fromarray(sheet).resize((sheet.shape[1]*3, sheet.shape[0]*3), Image.NEAREST).save(
        os.path.join(HERE, "native-views.png"))

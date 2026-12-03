#!/usr/bin/env python3
"""A vertical-scrolling shoot-'em-up starting point, in the spirit of FireTrack: a tiled background
scrolling under a player-controlled ship. Native, from external ROM.

Portrait: hold the calculator rotated a quarter turn clockwise, so the LCD's left edge is the top
of a 64-wide x 96-tall playfield. A game row is one LCD column (8 band bytes); a game column of
8 tiles is one LCD band.

Background: 8x8 tiles from a 256-row map that wraps. Each band has a 256-byte RAM ring holding
16 tile rows (128 level rows) twice over (at j and j + 128), so the 96 visible bytes are always one
contiguous run and scrolling is just the start offset. Only when the scroll crosses a tile row
are 8 new tiles copied in (8 bytes each, twice). Drawing streams each band 8 bytes at a time;
the groups the ship covers are patched with (bg & ~mask) | ink, from sprite data pre-shifted for
the ship's position across the bands and padded so its position along the band is just an offset.
"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "tools"))
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X

ROOT = Kn.ROOT
HOOK, CODE = Kn.HOOK, 0x1800
MAP, TILES, TPL, TPH, SPR, SPTL, SPTH = 0x0000, 0x0800, 0x0C00, 0x0C40, 0x0E00, 0x0D00, 0x0D20
BUF = 0x4100                 # 8 ring pages, band b at BUF + 256b
NT = 256                     # map rows (tile rows); the level wraps after 8*NT = 2048 rows
SX0, PY0 = 72, 24            # ship start: LCD column (game y) and LCD row of its top (game x = 48 - PY0)
SPEED = 2                    # ship pixels per frame
DELAY = 0


# ---------------- art (game orientation: row 0 is the top, '#' is black) ----------------
T = {
    "space": ["........"] * 8,
    "star":  ["........", "........", "........", "....#...", "........", "........", "........", "........"],
    "star2": ["........", ".#......", "........", "........", "........", "......#.", "........", "........"],
    "plate": ["########", "#......#", "#.#..#.#", "#......#", "#......#", "#.#..#.#", "#......#", "########"],
    "plate2": ["########", "#......#", "#.####.#", "#.#..#.#", "#.#..#.#", "#.####.#", "#......#", "########"],
    "vent":  ["########", "#......#", "#.####.#", "#......#", "#.####.#", "#......#", "#.####.#", "########"],
    "grid":  ["#.#.#.#.", "........", "#.#.#.#.", "........", "#.#.#.#.", "........", "#.#.#.#.", "........"],
    "edgeL": [".......#", "......##", ".....#.#", "....#..#", "....#..#", ".....#.#", "......##", ".......#"],
    "edgeR": ["#.......", "##......", "#.#.....", "#..#....", "#..#....", "#.#.....", "##......", "#......."],
    "dome":  ["########", "#..##..#", "#.#..#.#", "##.##.##", "##.##.##", "#.#..#.#", "#..##..#", "########"],
    "track": ["#......#", "#......#", "#......#", "#..##..#", "#..##..#", "#......#", "#......#", "#......#"],
}
NAMES = list(T)


def level_map():
    """map[t][c]: tile name for tile row t (0 = first, rows run upward) and column c (0 = left)."""
    m = []
    for t in range(NT):
        ph = 2*math.pi*t/NT
        c = 3.5 + 1.6*math.sin(ph) + 0.9*math.sin(3*ph + 1)          # deck centre (tile columns)
        w = 2.2 + 1.2*math.sin(2*ph + 0.5)                               # half-width
        lo, hi = round(c - w), round(c + w)
        row = []
        for col in range(8):
            h = (t*7 + col*13) % 23
            if col < lo - 1 or col > hi + 1:
                row.append("star" if h == 3 else "star2" if h == 11 else "space")
            elif col == lo - 1: row.append("edgeL")
            elif col == hi + 1: row.append("edgeR")
            elif t % 16 in (6, 7) and col == round(c): row.append("dome")
            elif (t // 4) % 5 == 2 and col in (lo, hi): row.append("vent")
            elif col == round(c) and t % 16 not in (6, 7): row.append("track")
            elif (t + col) % 5 == 0: row.append("plate2")
            elif (t // 8 + col) % 7 == 3: row.append("grid")
            else: row.append("plate")
        m.append(row)
    return m


SHIP = [                     # 16 x 16, game orientation (nose up); 'X' ink, 'o' white inside the mask
    ".......XX.......",
    "......XooX......",
    "......XooX......",
    ".....XoXXoX.....",
    ".....XoXXoX.....",
    "....XooXXooX....",
    "...XXooooooXX...",
    "..XoXooXXooXoX..",
    ".XooXoXXXXoXooX.",
    "XoooXoXooXoXoooX",
    "XooXXoXooXoXXooX",
    "XoXXXXXooXXXXXoX",
    "XX...XooooX...XX",
    "X....XXooXX....X",
    ".....X.XX.X.....",
    "................",
]


def level_image(m):
    """[row][gx] for level rows 0 .. 8*NT - 1 (row r, tile row r >> 3, tile line 7 - (r & 7))."""
    out = []
    for r in range(8*NT):
        line = []
        for c in range(8):
            line += [1 if ch == "#" else 0 for ch in T[m[r >> 3][c]][7 - (r & 7)]]
        out.append(line)
    return out


def model(lv, s, sx, py):
    """The 64 x 96 LCD image: pixel (x, y) shows game x = 63 - y of level row s + 95 - x; ship over it."""
    img = [[lv[(s + 95 - x) % (8*NT)][63 - y] for x in range(96)] for y in range(64)]
    for v in range(16):
        for u in range(16):
            ch = SHIP[v][u]
            if ch != ".": img[py + 15 - u][sx + v] = 1 if ch == "X" else 0
    return img


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


# ---------------- tables ----------------
def tables():
    m = level_map()
    tiles = bytearray()
    for nm in NAMES:                       # band byte per tile line, top line first (= highest row)
        for k in range(8):
            v = 0
            for w in range(8):             # band row w = game x 7 - w within the tile
                if T[nm][k][7 - w] == "#": v |= bit(w)
            tiles.append(v)
    mp = bytearray(8*256)
    for b in range(8):
        for t in range(NT): mp[b*256 + t] = NAMES.index(m[t][7 - b])
    tpl = bytes((TILES + 8*i) & 0xFF for i in range(len(NAMES))); tph = bytes((TILES + 8*i) >> 8 for i in range(len(NAMES)))
    spr, sptl, spth = bytearray(), bytearray(32), bytearray(32)
    for sh in range(8):                    # ship top at LCD row 8*k0 + sh
        for k in range(3):
            mask, ink = bytearray(32), bytearray(32)
            for i in range(32):
                v = i - 8                  # ship column (LCD x - sx); pads either side
                mk = ik = 0
                if 0 <= v < 16:
                    for u in range(16):
                        y = sh + 15 - u - 8*k
                        if 0 <= y < 8 and SHIP[v][u] != ".":
                            mk |= bit(y)
                            if SHIP[v][u] == "X": ik |= bit(y)
                mask[i] = ~mk & 0xFF; ink[i] = ik
            p = SPR + len(spr); spr += mask + ink; sptl[4*sh + k], spth[4*sh + k] = p & 0xFF, p >> 8
    return m, dict(map=bytes(mp), tiles=bytes(tiles), tpl=tpl, tph=tph, spr=bytes(spr), sptl=bytes(sptl), spth=bytes(spth))


# ---------------- native ----------------
# bank1 $60/$61 scroll s   bank0 $10 sx (LCD column of the ship's nose end), $11 py (LCD row of its top)
def emit_tilerow(a):
    """Subroutine: copy tile row T (bank0 $12) of every band into the rings at j = (-8T - 8) & 127 and + 128."""
    a.label("tilerow")
    a.movrr(0x57, 0x12); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57)   # 8T (low byte)
    a.ld(0x56, 0xF8); a.movrr0(0x1E, 0x57); a.subrr(0x56, 0x1E); a.an(0x56, 0x7F)   # base = (-8T - 8) & 127
    a.movrr0(0x13, 0x56)
    a.ld0(0x19, 0)
    a.label("tb")
    a.movrr(0x57, 0x19); a.sb(0x57, (-(MAP >> 8)) & 0xFF); a.ld0(0x38, 0); a.movrr0(0x1E, 0x57); a.movrr(0x78, 0x1E)
    a.ld_ro(0x58, 0x12)                                                      # tile index
    a.movrr0(0x14, 0x58)
    a.ldw(0, TPL); a.ld_ro(0x59, 0x14); a.ldw(0, TPH); a.ld_ro(0x5A, 0x14)
    a.movrr0(0x39, 0x59); a.movrr0(0x1E, 0x5A); a.movrr(0x79, 0x1E)
    a.ldm(0x48, 0x4F, ireg=1, bank1=True)
    a.movrr(0x57, 0x19); a.sb(0x57, (-(BUF >> 8)) & 0xFF)                                 # ring page
    for second in (False, True):                                             # stm pre-increments
        if second:
            a.movrr(0x56, 0x13); a.sb(0x56, 0x81); a.movrr0(0x3A, 0x56); a.movrr0(0x1E, 0x57); a.movrr(0x7A, 0x1E)
        else:
            nc = Kn.L("nc")
            a.movrr(0x56, 0x13); a.movrr0(0x1E, 0x57); a.movrr(0x7A, 0x1E)
            a.sb(0x56, 1); a.jmp(nc, cc="C", neg=True); a.sb(0x7A, 1)
            a.label(nc); a.movrr0(0x3A, 0x56)
        a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("tb", cc="NZ", neg=True)
    a.rtn()


def emit_keys(a):
    """Portrait (rotated clockwise): left arrow = up the playfield (LCD column -), right = down,
    up arrow = right across it (LCD row -), down = left."""
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x17, 0x45)
    for bitm, reg, d, lim in ((0x08, 0x10, -SPEED, 0), (0x10, 0x10, SPEED, 80),
                              (0x20, 0x11, -SPEED, 0), (0x40, 0x11, SPEED, 48)):
        no, ok = Kn.L("k"), Kn.L("ko")
        a.movrr(0x45, 0x17); a.an(0x45, bitm); a.jmp(no, cc="NZ", neg=True)
        a.movrr(0x57, reg)
        if d < 0:
            a.sb(0x57, -d); a.jmp(ok, cc="C", neg=True); a.ld(0x57, lim)
        else:
            a.sb(0x57, (-d) & 0xFF); a.ld(0x56, lim); a.movrr0(0x1E, 0x57); a.subrr(0x56, 0x1E)
            a.jmp(ok, cc="C", neg=True); a.ld(0x57, lim)
        a.label(ok); a.movrr0(reg, 0x57)
        a.label(no)


def emit_draw(a):
    """Stream the 8 bands from the rings at o = (32 - s) & 127, patching the ship's groups."""
    a.ld(0x57, 32); a.movrr0(0x1E, 0x60); a.subrr(0x57, 0x1E); a.an(0x57, 0x7F); a.movrr0(0x1A, 0x57)   # o
    a.movrr(0x57, 0x10); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.movrr0(0x1B, 0x57)   # g0
    a.movrr(0x57, 0x10); a.an(0x57, 7); a.ld(0x56, 8); a.movrr0(0x1E, 0x57); a.subrr(0x56, 0x1E); a.movrr0(0x1C, 0x56)   # 8 - (sx & 7)
    a.movrr(0x57, 0x11); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.movrr0(0x15, 0x57)   # band of the ship top
    a.ld0(0x19, 0)
    a.label("band")
    nb, b1 = Kn.L("nb"), Kn.L("b1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    a.movrr(0x57, 0x19); a.sb(0x57, (-(BUF >> 8)) & 0xFF); a.movrr0(0x1E, 0x57); a.movrr(0x7A, 0x1E)
    a.movrr(0x57, 0x1A); a.movrr0(0x3A, 0x57)                                 # I2 = ring + o
    # ship band k = band - top band (0..2)?  sprite pointers I0 = mask + 8 - (sx & 7), I1 = I0 + 32
    no = Kn.L("ns")
    a.ld0(0x16, 0)
    a.movrr(0x57, 0x19); a.subrr(0x57, 0x15)                                  # k = band - ship top band
    a.movrr0(0x1E, 0x57); a.movrr(0x58, 0x1E); a.sb(0x58, 3); a.jmp(no, cc="C", neg=True)
    a.ld0(0x16, 1)
    a.movrr(0x58, 0x11); a.an(0x58, 7); a.clc(); a.rou(0x58); a.clc(); a.rou(0x58)   # 4 * shift + k
    a.movrr0(0x1E, 0x57); a.addrr(0x58, 0x1E); a.movrr0(0x14, 0x58)
    a.ldw(0, SPTL); a.ld_ro(0x5A, 0x14); a.ldw(0, SPTH); a.ld_ro(0x5B, 0x14)
    a.addrr(0x5A, 0x1C)
    a.movrr0(0x38, 0x5A); a.movrr0(0x1E, 0x5B); a.movrr(0x78, 0x1E)            # I0 = mask
    a.sb(0x5A, 0xE0); a.movrr0(0x39, 0x5A); a.movrr(0x79, 0x1E)                 # I1 = ink
    a.label(no)
    a.ld(0x47, 12); a.ld0(0x1F, 0)
    lp, send = Kn.L("g"), Kn.L("sd")
    a.label(lp)
    a.ldm(0x48, 0x4F, ireg=2, bank1=True)
    a.movrr(0x57, 0x16); a.an(0x57, 1); a.jmp(send, cc="NZ", neg=True)
    a.movrr(0x57, 0x1F); a.subrr(0x57, 0x1B); a.sb(0x57, 3); a.jmp(send, cc="C", neg=True)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=1, bank1=False)
    a.andm(0x48, 0x00); a.orm(0x48, 0x08)
    a.label(send)
    a.stlem(0x48, 0x4F, DAT)
    a.ad(0x1F, 1); a.sb(0x47, 1); a.jmp(lp, cc="NZ")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)


def build(stop_after=None):
    m, tb = tables()
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld(0x60, 0); a.ld(0x61, 0); a.ld0(0x10, SX0); a.ld0(0x11, PY0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.ld0(0x12, 0)
    a.label("init"); a.cal("tilerow")
    a.ad(0x12, 1); a.movrr(0x57, 0x12); a.sb(0x57, 13); a.jmp("init", cc="NZ")
    a.label("frame"); a.label("A")
    emit_keys(a)
    emit_draw(a)
    a.label("B")
    if DELAY:
        a.ld(0x50, DELAY); a.label("dl"); a.ld(0x51, 0xFF); a.label("di")
        a.sb(0x51, 1); a.jmp("di", cc="NZ"); a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.ld0(0x20, 1); a.ld0(0x21, 0); a.addm(0x60, 0x20, 2); a.an(0x61, 0x07)   # s += 1 (mod 2048)
    a.movrr0(0x1E, 0x60); a.movrr(0x57, 0x1E); a.an(0x57, 7); a.jmp("frame", cc="NZ")
    a.movrr0(0x1E, 0x60); a.movrr(0x4A, 0x1E); a.movrr0(0x1E, 0x61); a.movrr(0x4B, 0x1E)   # T = (s >> 3) + 12
    for _ in range(3): a.clc(); a.rod(0x4B); a.rod(0x4A)
    a.sb(0x4A, 0xF4); a.movrr0(0x12, 0x4A); a.cal("tilerow")
    a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    emit_tilerow(a)
    code = a.assemble()
    assert CODE + len(code) <= 0x3000, len(code)
    dst = os.path.join(ROOT, "out", "rom-firetrack"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (MAP, tb["map"]), (TILES, tb["tiles"]), (TPL, tb["tpl"]), (TPH, tb["tph"]),
                   (SPR, tb["spr"]), (SPTL, tb["sptl"]), (SPTH, tb["spth"])])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), m


def run(nframes, keys=""):
    """Run nframes frames (keys: an fxbench script fragment played meanwhile), then halt;
    returns (cycles of the last frame, image, (s, sx, py))."""
    labels, dst, cs, m = build(stop_after=nframes)
    shot = os.path.join(ROOT, "out", "firetrack.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="60,61,10,11")
    sc = os.path.join(ROOT, "out", "firetrack.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\n{keys}wait {300 + nframes*40}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, D.read_pgm(shot), (rd[0x60] | rd[0x61] << 8, rd[0x10], rd[0x11]), cs, m


def record_gif(path=os.path.join(ROOT, "media", "firetrack.gif"), ms=50):
    """Fly for a while at the calculator's real speed, weaving, and save it as a GIF (portrait)."""
    from PIL import Image
    labels, dst, *_ = build()
    rec = os.path.join(ROOT, "out", "firetrack-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    moves = [("LEFT", 400), ("UP", 500), ("RIGHT", 300), ("DOWN", 900), ("LEFT", 200), ("UP", 700),
             ("RIGHT", 500), ("DOWN", 400), ("UP", 300), ("LEFT", 300), ("DOWN", 300), ("RIGHT", 300)]
    body = "".join(f"wait 600\nhold {t}\ngap 0\npress {k}\n" for k, t in moves) + "wait 1000\n"
    sc = os.path.join(ROOT, "out", "firetrack-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\nrecord {rec} {ms}\n{body}record off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").transpose(Image.Transpose.ROTATE_270)
              .resize((64*3, 96*3), Image.NEAREST).convert("P") for f in files]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {path}")


if __name__ == "__main__":
    if "gif" in sys.argv[1:]: record_gif(); sys.exit()
    ok = True; lv = None
    for n, keys in ((0, ""), (5, ""), (37, ""), (200, ""), (300, "hold 300\npress RIGHT\nhold 500\npress UP\n")):
        cyc, got, (s, sx, py), cs, m = run(n, keys)
        lv = lv or level_image(m)
        want = model(lv, s, sx, py)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"after {n:3d} frames: s={s} ship=({sx},{py}) pixel diffs {diff}   frame {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {cs} bytes; all exact: {ok}")

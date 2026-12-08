#!/usr/bin/env python3
"""The game build: span-caster walls (nspan.py) and the sprite chequer floor (nfloor8.py).

Per frame: input (native.emit_input: turn, step, slide), CAST (the span caster: CV per column),
the column render (nspan.emit_render: CV -> bitmap, the wall bottoms WBA and WMAX for the floor),
the floor, the copy to the LCD.

ROM: a few tables stay at fixed addresses (LOG/EXP/SIN, the render's tables, ZMAP, WBK); everything
else (the caster's aligned pages and columns, its records, the floor's tables, the game tables) is
placed in what is left. test() checks single frames: CV against nspan.spec and the screen against
the floor model over the walls' own wall bottoms.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import native as N, nwalls as NW, nspan as SP, nfloor8 as F, rcast as RCS, zfix as M, nceil as CE
import extrom as E
from asm import Asm, CMD, DAT
from mac import *

CODE_END = 0x4000                                    # $1800..: main code, then the floor's piece routines and block
SP.FC, SP.STK = 0x5000, 0x5200                          # (RAM: clear of the floor buffers at $5A08..)
N.PPLO, N.PPHI = 0x76, 0x77                           # demo key pointer (the caster uses bank-1 $66..$68)


def usable():
    rom = bytearray(open(os.path.join(N.ROOT, "rom", "rom1.bin"), "rb").read()); E.wipe(rom)
    ok = lambda c: rom[E.rom_offset(c)] == 0xFF and not any(a <= E.rom_offset(c) < b for a, b in E.KEEP)
    out = []
    for c in list(range(0, 0x1800)) + list(range(0x8000, 0xC000)):
        if ok(c):
            if out and out[-1][1] == c: out[-1][1] = c + 1
            else: out.append([c, c + 1])
    return out


def take(free, a, n):
    """Remove [a, a + n) from the free list (it must be free)."""
    for i, (lo, hi) in enumerate(free):
        if lo <= a and a + n <= hi:
            free[i:i + 1] = [r for r in ([lo, a], [a + n, hi]) if r[1] > r[0]]; return a
    raise AssertionError(f"{a:04X}+{n} not free")


def alloc(free, n, page=False):
    for lo, hi in free:
        a = lo if not page else (lo + 0xFF) & ~0xFF
        if page and (a & 0xFF) + n > 0x100: continue
        if a + n <= hi: return take(free, a, n)
    raise AssertionError("ROM full")


def pages(free, n):
    """n consecutive whole pages."""
    for lo, hi in free:
        a = (lo + 0xFF) & ~0xFF
        if a + 0x100 * n <= hi: return take(free, a, 0x100 * n)
    raise AssertionError("no pages")


def relocate(free):
    """Place the caster's pages and rebind its module constants to them."""
    p0 = pages(free, len(NW.KEYS)) >> 8; tp = [p0 + i for i in range(len(NW.KEYS))]   # (consecutive: grey by x & 3)
    NW.PAGES = {key: p for key, p in zip(NW.KEYS, tp)}
    NW.TMAP = pages(free, 2)
    SP.WMP = pages(free, 1)
    SP.HT = pages(free, 8)
    NW.TMAPS[:] = [[NW.page_of(RCS.TYPEMAP[band][t], par) for band in range(len(RCS.TYPEMAP)) for t in range(32)] for par in (0, 1)]
    SP.GPAGE = NW.TMAPS[0][0]
    SP.FLAT = [[max(set(NW.TMAPS[p][b * 32:b * 32 + 32]), key=NW.TMAPS[p][b * 32:b * 32 + 32].count) for b in range(6)] for p in (0, 1)]
    NW.RBASE = alloc(free, 32); SP.NQ = NW.RBASE + 8
    free.sort()


def layout():
    """-> (fixed and data blobs, the free list left)."""
    ct = bytearray(); P = M.planes()
    for k in range(256): ct += bytes(P[b][k] if (k < 2 * M.NH + M.GREY_BELOW or k == 255) else 0xFF for b in range(8))
    ft = N.floor_tables()
    fixed = N.tables() + [(N.GREYT, bytes(M.GREYB)), (N.MFROMT, bytes(M.MASKFROM)),
                          (N.COLTAB + 8 * 255, bytes(ct[8 * 255:])),       # (only the empty column is drawn from here)
                          (N.LJLO, bytes(256)), (N.LLZ, bytes(256)), (N.EJLO, bytes(16))] + [(N.WBK, SP.wbe_table()), (N.GREYWT, ft[N.GREYWT])]
    free = usable()
    for a, b in fixed: take(free, a, len(b))
    take(free, N.ZMAP, 144)
    relocate(free)
    # the caster's columns and records (nwalls' allocator: region 4 is the record base)
    NW.COLBYTES = 7                                                      # (band 7 is the panel)
    NW.FREE[:] = [[0, 0]] * 4 + [[NW.RBASE, NW.RBASE + 8]] + [list(f) for f in free]
    SP.FREE[:] = NW.FREE
    db, zm = SP.data_blobs()
    global WMPB; WMPB = next(b for a_, b in db if a_ == SP.WMP)
    db = [(a, b) for a, b in db if a != N.ZMAP] + [(N.ZMAP, bytes(zm))]
    for a, b in db:
        if a not in [p << 8 for p in NW.PAGES.values()] + [NW.TMAP, NW.TMAP + 0x100, SP.WMP, SP.HT, NW.RBASE, SP.NQ, SP.NQ + 8, N.ZMAP]:
            take(free, a, len(b))
    # game tables (AKT, DIRT: no page crossing)
    N.AKT = alloc(free, 16, page=True); N.DIRT = alloc(free, 64, page=True)
    blobs = [(a, b) for a, b in fixed if a not in (N.LJLO, N.LLZ, N.EJLO)] + db
    blobs += N.game_tables()
    # ceiling lights
    T = CE.tables(); where = {"WMP": SP.WMP}
    for lo, hi in free:                                                   # masks at $xx20: band b's base + wb, no carry
        a = (lo + 0xDF) & ~0xFF | 0x20
        if a - 0x100 >= lo: a -= 0x100
        if a + 128 <= hi: where["MK"] = take(free, a, 128); break
    PS = ("DT",)                              # (indexed: no page crossing)
    for key in PS: where[key] = alloc(free, len(T[key]), page=True)
    for key, v in T.items():
        if key != "MK" and key not in PS: where[key] = alloc(free, len(v))
    adr = lambda ks: bytes(where[k] & 0xFF for k in ks) + bytes(where[k] >> 8 for k in ks)
    lk, sk = [("L", k) for k in range(4)], [("S", i) for i in range(CE.NB)]
    for name, ks in (("LLO", lk), ("SLO", sk)):
        t = adr(ks); n = len(ks)
        where[name] = alloc(free, n, page=True); where[name.replace("LO", "HI")] = alloc(free, n, page=True)
        blobs += [(where[name], t[:n]), (where[name.replace("LO", "HI")], t[n:])]
    blobs += [(where[k], v) for k, v in T.items()]
    global CEIL; CEIL = where
    return blobs, free, zm


CEIL = {}
LXA = [0, 0]                                         # LOG's block (address, size)
RXA = [0, 0]                                         # the face-list routines' block (address, size)
REGIONS = os.environ.get("WALLS", "regions") == "regions"   # WALLS=cast: the span caster
import regions as RG
DEMO = 0x4000                                        # RAM: the demo keys (preloaded into ram.bin)


def build(name="rom-game", game=None, demo=None, pose=None, floor=True, lights=True):
    """game = (px, py, view) with the keyboard, or demo key bytes; pose = (px, py, view): one frame."""
    blobs, free, zm = layout()
    import panel as PN
    padr = alloc(free, 96); blobs = blobs + [(padr, PN.panel_bytes())]
    import gun as GU
    gadr = alloc(free, 16 * GU.NCH * len(GU.BANDS)); blobs = blobs + [(gadr, GU.chunks())]
    if SP.HATCH: SP.GMT = alloc(free, 256, page=True); blobs = blobs + [(SP.GMT, SP.gm_table())]
    N.QSQ = 0x4400                                                       # (RAM, built at start: below the bitmap, above the demo keys)
    if REGIONS: blobs = blobs + RG.place(free, alloc, pages, take)
    a = Asm(N.CODE)
    assert N.CODE & 0xFF == 0
    a.jmp("START"); N.emit_exp_ends(a)                                  # (EXP's endings: one page, unpadded)
    a.label("START")
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld(0x40, 0x92); a.ld(0x41, 0); a.ld(0x42, 3); a.stlem(0x40, 0x42, CMD)   # the panel: controller 1, row 3 (band 7)
    a.ld0(0x39, padr & 0xFF); a.ld(0x79, padr >> 8); a.ld(0x47, 12)
    a.ldw(2, N.WBA + 96); a.ldm_fill(0x48, 0x4F, 63); a.stm(0x48, 0x4F, ireg=2)   # columns 95..102: wb 63 (lights: no mask)
    a.label("pnl"); a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp("pnl", cc="NZ")
    N.emit_qsq_init(a)
    px, py, k = pose or game
    ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(N.KVIEW, k); a.ld(N.KLATCH, 0); a.ld(N.KPREV, 0)
    if demo is not None: a.ld(N.PPLO, DEMO & 0xFF); a.ld(N.PPHI, DEMO >> 8)   # (the demo keys: preloaded RAM)
    live = pose is None and demo is None
    a.label("A")
    a.label("FRAME")
    if pose is None: N.emit_input(a, demo is not None)
    a.cal("CAST")
    if live: N.poll_keys(a)
    a.label("RENDER"); SP.emit_render(a, True, wmax=not REGIONS)
    if lights: a.cal("LIGHTS")
    if floor: a.cal(N.FLOOR)
    if live: N.poll_keys(a)
    a.label("GUN"); GU.emit(a, gadr)
    a.label("COPY"); N.emit_copy(a)
    if pose is not None: a.label("B0"); a.label("B"); a.jmp("B")
    else: a.jmp("FRAME"); a.label("B"); a.jmp("B")
    if REGIONS:                                                           # the face-list routines: in free ROM
        ra = Asm(0); RG.emit(ra, SP.CELL0, SP.FA, SP.FL, SP.FH); rn = len(ra.assemble())
        radr = alloc(free, rn); ra = Asm(radr); RG.emit(ra, SP.CELL0, SP.FA, SP.FL, SP.FH)
        blobs = blobs + [(radr, ra.assemble())]; RXA[:] = [radr, rn]
        a.labels.update({k: v for k, v in ra.labels.items() if k[0].isupper()})
        for k in ("REGIONS", "LISTP"): a.labels[k] = ra.labels[k]
    la = Asm(0); N.emit_log(la); ln = len(la.assemble())                  # LOG: in free ROM, its entries in one page
    ladr = alloc(free, ln, page=True); la = Asm(ladr); N.emit_log(la); blobs = blobs + [(ladr, la.assemble())]
    a.labels.update({k: v for k, v in la.labels.items() if k == "LOG" or k.startswith("lg_s")}); LXA[:] = [ladr, ln]
    N.emit_exp(a, ends=False); SP.emit_frame(a, regions=(lambda *x: None) if REGIONS else None)
    if pose is None: N.emit_chk(a)
    N.emit_mul(a); CE.emit_lights(a, CEIL)
    code = a.assemble()
    assert N.CODE + len(code) <= N.SPRA, f"main code ends at {N.CODE + len(code):04X}"
    free += [[N.CODE + len(code), N.SPRA], [N.STRIPS, CODE_END]]          # (the floor block ends before STRIPS)
    F.regions = lambda: [tuple(f) for f in free if f[1] - f[0] >= 8]
    fcode, fblobs, _ = F.floor_block()
    blobs += N.log_tables(a.labels) + N.exp_tables(a.labels) + [(N.CODE, code), (N.FLOOR, fcode)] + fblobs
    dst = N.make_rom(blobs, name)
    if demo is not None:                                                  # the demo keys: in unused RAM ($4000..)
        assert len(demo) + 1 <= N.QSQ - DEMO
        p = os.path.join(dst, "ram.bin"); ram = bytearray(open(p, "rb").read())
        ram[DEMO - 0x4000:DEMO - 0x4000 + len(demo) + 1] = bytes(demo) + b"\xff"; open(p, "wb").write(ram)
    lab = dict(a.labels)
    left = sum(hi - lo for lo, hi in free) - sum(len(b) for adr, b in fblobs if not N.CODE <= adr < CODE_END)
    return dst, lab, len(code), zm, left


def test(views):
    """CV against nspan.spec; the screen against the light and floor models applied over the same frame without them."""
    import drawkernel as D, panel as PN
    ok = True; cy = []
    for px, py, k in views:
        dst, lab, n, zm, left = build("rom-game1", pose=(px, py, k))
        shot = "/tmp/claude-0/g1.pgm"
        cyc, ram = N.run(dst, lab, ram=(N.CV + 1, 2 * M.W), shot=shot); cy.append(cyc)
        got_scr = D.read_pgm(shot)
        want = RG.spec(px, py, k) if REGIONS else SP.spec(px, py, k, zm); got = [(ram[2 * x], ram[2 * x + 1]) for x in range(M.W)]
        bad = sum(g != w for g, w in zip(got, want))
        d2, l2, *_ = build("rom-game0", pose=(px, py, k), floor=False, lights=False)
        _, wb = N.run(d2, l2, ram=(N.WBA + 1, 96), shot=shot); walls = D.read_pgm(shot)
        scr = {b: bytearray([0] + [sum(M.lcd_bits(1 << r) for r in range(8) if 8 * b + r < 56 and walls[8 * b + r][x]) for x in range(95)] + [0])
               for b in range(8)}
        CE.spec(px, py, k, wb, scr)
        F.spec(F.build_tables(), px, py, k, wb[:95] + [63], scr)              # (column 95 is off screen)
        exp = [[1 if scr[y // 8][1 + x] & M.lcd_bits(1 << (y % 8)) else 0 for x in range(95)] for y in range(56)]
        import gun as GU; GU.apply(exp)
        exp += PN.panel_rows()                                              # rows 56..62: the panel
        exp = [r[:95] for r in exp]
        pd = sum(got_scr[y][x] != exp[y][x] for y in range(63) for x in range(95))
        print(f"({px / 256:.2f}, {py / 256:.2f}, {22.5 * k:5.1f}): {cyc} cycles, CV differs in {bad} columns, pixels {pd}")
        ok &= bad == 0 and pd == 0
    print(f"main code {n} bytes, ROM free {left} bytes; all exact: {ok}; cycles mean {sum(cy) / len(cy):.0f} max {max(cy)}")
    return ok


if __name__ == "__main__":
    test([(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)])

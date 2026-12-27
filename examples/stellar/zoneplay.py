"""(An FX-8000G demo: about 5.4 KB of the 8 KB RAM; not for the 2 KB fx-7000G.) The ramps level, playable: zonewalknative.py's renderer driven by the keys.

LEFT and RIGHT turn 11.25 degrees a frame while held, UP and DOWN walk forward and back, 7 and 9 walk forward
turning. The camera keeps a quarter cell from walls (its four corners are tested, an axis at a time, so it
slides along them), climbs a step up of at most half a cell (the ramps' slope), and drops off any ledge.
The eye is 1.5 above the floor: a zone's floor is flat, or (the ramps) rises or falls half a cell a cell.

Tables (ROM): per cell (32 j + i, rows 0..27) its zone ($FF: solid); per zone its floor kind and base
(floor = base, or base +- coordinate / 2); per view (32) its step (dx, dz).

    RAMPS=1 python3 examples/stellar/zoneplay.py          # builds out/rom-zoneplay; checks a scripted walk's screens
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["RAMPS"] = "1"
import numpy as np
import dungeon as D
import zoneportal as ZP
import zonewalknative as W
from zonewalknative import (ZN, N, Asm, L, ld16, mov16, add16, sub16, test8, PX, EYH, B, b1, SN, Z, ZCAM,
                            CODE, CODE2, CODE3, CODE4, CODE5, CODE6, HYBC, PLT, TCR)
from zonewalknative import emit_frame_start, emit_walk, emit_sprojc, tog_tables, cache_tables, side_records, hybrid_tables
from mac import cmp16

CELLZ, ZK, DIRT, KEYT = 0x9200, 0x9780, 0xBB00, 0xB018      # ROM: per cell its zone; per zone kind, base; per view dx, dz; a script
FLC = 0x8260                                                 # ROM: FLOOR, FITS (past CODE5)
ST = 0x5A90                                                  # RAM: px, pz (16-bit), view, -, floor (16-bit), keys seen, script offset
NV, STEP, RAD, CLIMB, EYE = 32, 48, 64, 128, 384
K_L, K_R, K_U, K_D, K_7, K_9 = 0x08, 0x10, 0x20, 0x40, 0x01, 0x04


def tables():
    cz = bytearray([0xFF] * 896)
    for (i, j), z in ZP.ZONE_OF.items():
        assert 0 <= i < 28 and 0 <= j < 28; cz[32 * j + i] = z
    zk = bytearray(4 * len(ZP.ZONES))
    for z, (x0, z0, x1, z1) in enumerate(ZP.ZONES):
        c = D.CELLS[(x0, z0)]
        if c[0] == "R":
            _, ax, p0, p1, f0, f1, *_ = c; s = 1 if f1 > f0 else -1
            assert abs(f1 - f0) * 2 == p1 - p0                      # half a cell a cell
            kind, base = (1 if ax == "x" else 3) + (s < 0), round(256 * f0) - s * 128 * p0
        else: kind, base = 0, round(256 * c[0])
        zk[4 * z:4 * z + 4] = bytes([kind, base & 0xFF, (base >> 8) & 0xFF, 0])
    dt = bytearray()
    for v in range(NV):
        an = 2 * math.pi * v / NV; dx, dz = round(STEP * math.sin(an)), round(STEP * math.cos(an))
        dt += bytes([dx & 0xFF, (dx >> 8) & 0xFF, dz & 0xFF, (dz >> 8) & 0xFF])
    return bytes(cz), bytes(zk), bytes(dt)


CZ, ZKB, DT = tables()


# ---------------------------------------------------------------- the model
def floor(x, z):
    """(zone, floor) at (x, z) in 1/256 cell, or None (solid)."""
    i, j = (x >> 8) & 0xFF, (z >> 8) & 0xFF
    if i >= 28 or j >= 28: return None
    zc = CZ[32 * j + i]
    if zc == 0xFF: return None
    kind, base = ZKB[4 * zc], ZKB[4 * zc + 1] | ZKB[4 * zc + 2] << 8
    c = (x if kind in (1, 2) else z) >> 1
    return zc, (base + (0 if kind == 0 else c if kind in (1, 3) else -c)) & 0xFFFF


def fits(x, z, lim):
    for sx in (RAD, -RAD):
        for sz in (RAD, -RAD):
            f = floor((x + sx) & 0xFFFF, (z + sz) & 0xFFFF)
            if f is None or f[1] > lim: return False
    return True


def start():
    px, pz, a, _ = ZN.M.pose(0); return dict(px=px, pz=pz, v=round(a * NV / 1024) % NV, f=floor(px, pz)[1])


def step(s, k):
    s = dict(s)
    if k & (K_L | K_7): s["v"] = (s["v"] - 1) % NV
    if k & (K_R | K_9): s["v"] = (s["v"] + 1) % NV
    sg = 1 if k & (K_U | K_7 | K_9) else -1 if k & K_D else 0
    if sg:
        dx, dz = [int.from_bytes(DT[4 * s["v"] + o:4 * s["v"] + o + 2], "little", signed=True) for o in (0, 2)]
        lim = s["f"] + CLIMB
        nx = (s["px"] + sg * dx) & 0xFFFF
        if fits(nx, s["pz"], lim): s["px"] = nx
        nz = (s["pz"] + sg * dz) & 0xFFFF
        if fits(s["px"], nz, lim): s["pz"] = nz
    s["f"] = floor(s["px"], s["pz"])[1]
    return s


def pose(s): return s["px"], s["pz"], (s["v"] * 1024 // NV), s["f"] + EYE


# ---------------------------------------------------------------- native
def ld8(a, r, adr): a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)
def st8(a, r, adr): a.ldw(0, adr - 1); a.stm(r, r, ireg=0, bank1=True)


def emit_floor(a):
    """FLOOR: bank-0 x ($00, $01), z ($02, $03) -> bank-1 $56: 0, the zone at bank-0 $06, the floor at $04, $05;
    else 1 (solid)."""
    a.label("FLOOR"); sol = L("fs")
    a.movrr(0x57, 0x01); a.sb(0x57, 28); a.jmp(sol, cc="C", neg=True)
    a.movrr(0x58, 0x03); a.sb(0x58, 28); a.jmp(sol, cc="C", neg=True)
    a.movrr(0x58, 0x03); b1(a, 0x59, 0x58); a.shr(0x59, 3); a.sb(0x59, (-(CELLZ >> 8)) & 0xFF)
    a.an(0x58, 7); a.shl(0x58, 5); a.addrr(0x58, 0x01)
    a.movrr0(0x38, 0x58); b1(a, 0x78, 0x59); a.ld_io(0x06, 0, 0)
    a.movrr(0x57, 0x06); a.xr(0x57, 0xFF); a.jmp(sol, cc="NZ", neg=True)
    a.movrr(0x57, 0x06); a.shl(0x57, 2); a.sb(0x57, (-(ZK & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ZK >> 8)
    a.ld_io(0x07, 0, 0); a.ld_io(0x04, 0, 1); a.ld_io(0x05, 0, 2)
    a.ld(0x56, 0)
    a.movrr(0x57, 0x07); a.an(0x57, 0xFF); a.jmp("FL_x", cc="NZ", neg=True)
    zx = L("fz"); a.movrr(0x5A, 0x00); a.movrr(0x5B, 0x01); a.sb(0x57, 3); a.jmp(zx, cc="C"); a.movrr(0x5A, 0x02); a.movrr(0x5B, 0x03)
    a.label(zx); a.shr16(0x5A, 0x5B, 1); a.movrr0(0x0A, 0x5A); a.movrr0(0x0B, 0x5B)     # c / 2
    a.movrr(0x57, 0x07); a.an(0x57, 1); ng = L("fn"); a.jmp(ng, cc="NZ", neg=True)          # kinds 1, 3: +
    add16(a, 0x04, 0x0A); a.jmp("FL_x")
    a.label(ng); sub16(a, 0x04, 0x0A); a.jmp("FL_x")
    a.label(sol); a.ld(0x56, 1)
    a.label("FL_x"); a.rtn()
    # FITS: candidate bank-0 x $20, z $22 against limit $18 -> bank-1 $56: 0 fits
    a.label("FITS")
    for sx in (RAD, -RAD):
        for sz in (RAD, -RAD):
            ld16(a, 0x24, sx & 0xFFFF); ld16(a, 0x26, sz & 0xFFFF); a.cal("CORN"); a.an(0x56, 0xFF); a.jmp("FT_x", cc="NZ")
    a.label("FT_x"); a.rtn()
    # CORN: the corner (x + $24, z + $26): bank-1 $56 = 0 when open and its floor <= the limit
    a.label("CORN")
    mov16(a, 0x00, 0x20); add16(a, 0x00, 0x24); mov16(a, 0x02, 0x22); add16(a, 0x02, 0x26)
    a.cal("FLOOR"); a.an(0x56, 0xFF); a.jmp("CN_x", cc="NZ")
    cmp16(a, 0x18, 0x04); a.jmp("CN_x", cc="C", neg=True); a.ld(0x56, 1)                    # limit < floor
    a.label("CN_x"); a.rtn()


def poll(a):                                     # the keys held now -> ST + 8 (or'd)
    ld8(a, 0x46, ST + 8)
    a.pst("KO", 0x44); a.gst_ki(0x45); a.an(0x45, 0x78); a.movrr0(0x1D, 0x45); a.orrr(0x46, 0x1D)
    a.pst("KO", 0x81); a.gst_ki(0x45); a.an(0x45, 0x05); a.movrr0(0x1D, 0x45); a.orrr(0x46, 0x1D)
    st8(a, 0x46, ST + 8)


def emit_update(a, scripted):
    """The keys -> the state at ST (px $10, pz $12, view $14, floor $16 in bank 0 while here)."""
    a.ldw(1, ST); a.ldm(0x10, 0x17, ireg=1, bank1=False)
    if scripted:
        ld8(a, 0x40, ST + 9); a.movrr0(0x1C, 0x40); a.ld(0x41, KEYT & 0xFF); a.addrr(0x41, 0x1C)
        a.movrr0(0x38, 0x41); a.ld(0x78, KEYT >> 8); a.ld_io(0x0C, 0, 0)
        a.movrr(0x57, 0x0C); a.xr(0x57, 0xFF); a.jmp("B", cc="NZ", neg=True)          # the end: stop
        a.sb(0x40, 0xFF); st8(a, 0x40, ST + 9); a.movrr(0x46, 0x0C)
    else:
        poll(a); ld8(a, 0x46, ST + 8)
    a.ld(0x47, 0); st8(a, 0x47, ST + 8); a.movrr0(0x1D, 0x46); a.movrr0(0x1E, 0x46)    # bank-0 $1D, $1E: the keys
    def key(bits, no): a.movrr(0x57, 0x1D); a.an(0x57, bits); a.jmp(no, cc="NZ", neg=True)
    n1, n2 = L("tl"), L("tr")
    key(K_L | K_7, n1); a.movrr(0x57, 0x14); a.sb(0x57, 1); a.an(0x57, NV - 1); a.movrr0(0x14, 0x57); a.label(n1)
    key(K_R | K_9, n2); a.movrr(0x57, 0x14); a.sb(0x57, 0xFF); a.an(0x57, NV - 1); a.movrr0(0x14, 0x57); a.label(n2)
    nm, fw, go = L("nm"), L("fw"), L("go")
    key(K_U | K_7 | K_9, fw); a.ld0(0x1E, 1); a.jmp(go)
    a.label(fw); key(K_D, nm); a.ld0(0x1E, 0)
    a.label(go)
    a.movrr(0x57, 0x14); a.shl(0x57, 2); a.movrr0(0x38, 0x57); a.ld(0x78, DIRT >> 8); a.ldm(0x0C, 0x0F, ireg=0, bank1=False)
    ld16(a, 0x24, CLIMB); mov16(a, 0x18, 0x16); add16(a, 0x18, 0x24)
    for d, c in ((0x0C, 0x20), (0x0E, 0x22)):
        sk, sb_, mv = L("ms"), L("mb"), L("mv")
        mov16(a, 0x20, 0x10); mov16(a, 0x22, 0x12)
        a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(sb_, cc="NZ", neg=True)
        add16(a, c, d); a.jmp(mv)
        a.label(sb_); sub16(a, c, d)
        a.label(mv); a.cal("FITS"); a.an(0x56, 0xFF); a.jmp(sk, cc="NZ")
        mov16(a, 0x10, 0x20); mov16(a, 0x12, 0x22)
        a.label(sk)
    a.label(nm)
    mov16(a, 0x00, 0x10); mov16(a, 0x02, 0x12); a.cal("FLOOR"); mov16(a, 0x16, 0x04)
    a.ldw(0, ST - 1); a.stm(0x10, 0x17, ireg=0, bank1=False)
    a.movrr(0x40, 0x06); st8(a, 0x40, ZCAM)
    # the pose: PX, PZ, 32 view, floor + eye
    mov16(a, PX, 0x10); mov16(a, PX + 2, 0x12)
    a.movrr(0x57, 0x14); b1(a, 0x58, 0x57); a.shl(0x57, 5); a.shr(0x58, 3); a.movrr0(PX + 4, 0x57); a.movrr0(PX + 5, 0x58)
    ld16(a, 0x24, EYE); mov16(a, EYH, 0x16); add16(a, EYH, 0x24)


def build(name="rom-zoneplay", keys=None, s0=None):
    s0 = s0 or start()
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    init = [s0["px"], s0["pz"], s0["v"], s0["f"]]
    for k, v in enumerate(init):
        a.ld(0x40, v & 0xFF); a.ld(0x41, v >> 8); a.ldw(0, ST + 2 * k - 1); a.stm(0x40, 0x41, ireg=0, bank1=True)
    a.ld(0x40, 0); st8(a, 0x40, ST + 8)
    a.ld(0x40, 0); st8(a, 0x40, ST + 9)
    a.label("A")
    emit_update(a, keys is not None)
    Z.emit_vsetup(a); emit_frame_start(a)
    if keys is None: poll(a)
    a.cal("WALK")
    if keys is None: poll(a)
    a.label("FW"); W.emit_finish(a)
    a.label("FD"); a.jmp("A")
    a.label("B"); a.jmp("B")
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a); Z.emit_clip(a)
    f = Asm(CODE6); h = Asm(HYBC); emit_walk(a, o=f, w=h)
    b = Asm(CODE2); B.emit_subs(b); fl = Asm(FLC); emit_floor(fl)
    d = Asm(CODE4); Z.emit_edge(d, stream=False); e = Asm(CODE5); Z.emit_eside(e); emit_sprojc(e)
    g = Asm(Z.CELLS); g2 = Asm(Z.CELLS2); Z.emit_cells(g, g2); y = Asm(Z.YSHT); Z.emit_ysh(y)
    c = Asm(CODE3); SN.emit_arith(c)
    for x in (b, c, d, e, f, g, g2, y, h, fl): a.labels.update(x.labels)
    for x in (b, c, d, e, f, g, g2, y, h, fl): x.labels.update(a.labels)
    code, code2, code3, code4, code5, code6 = a.assemble(), b.assemble(), c.assemble(), d.assemble(), e.assemble(), f.assemble()
    g.assemble(); Z.cell_table(g, a.labels); code7 = bytes(g.buf)
    code8 = g2.assemble(); assert Z.CELLS2 + len(code8) <= PLT
    y.assemble(); Z.yq_table(y, a.labels); code9 = bytes(y.buf)
    codefl = fl.assemble(); assert FLC + len(codefl) <= 0x8400, hex(FLC + len(codefl))
    codeh = h.assemble(); assert HYBC + len(codeh) <= 0x9FD0 and CODE6 + len(code6) <= TCR
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    blobs = [(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (CODE5, code5), (CODE6, code6), (Z.CELLS, code7),
             (Z.CELLS2, code8), (Z.YSHT, code9), (HYBC, codeh), (FLC, codefl), (CELLZ, CZ), (ZK, ZKB), (DIRT, DT), (SN.QSQ, SN.qsq_bytes())]
    if keys is not None: assert len(keys) < 200; blobs.append((KEYT, bytes(keys) + b"\xff"))
    dst = ZN.make_rom(blobs + ZN.rom_tables(a.labels) + Z.vtables() + tog_tables() + cache_tables() + side_records()
                      + hybrid_tables(), name)
    return dst, a.labels


def plan():
    """The loop by the keys: steer at dungeon.py's WAY points, turning while walking (7, 9) when off course."""
    s, out, ways = start(), [], [(round(256 * x), round(256 * z)) for x, z in D.WAY[1:]] + [(round(256 * D.WAY[0][0]), round(256 * D.WAY[0][1]))]
    for tx, tz in ways:
        for _ in range(400):
            dx, dz = tx - s["px"], tz - s["pz"]
            if dx * dx + dz * dz < 80 ** 2: break
            want = round(math.atan2(dx, dz) / (2 * math.pi) * NV) % NV; d = (want - s["v"]) % NV
            k = K_U if d == 0 else K_9 if d < NV // 2 else K_7
            if abs(((d + NV // 2) % NV) - NV // 2) > 3: k = K_R if d < NV // 2 else K_L
            out.append((s, k)); s = step(s, k)
    return out, s


def test(keys, s0=None, shot="/tmp/claude-0/zp.pgm"):
    """A scripted walk from s0: the screen once the script ends, against the model's."""
    from PIL import Image
    import zonestep as S
    dst, lab = build("rom-zoneplay-test", keys, s0)
    N.run(dst, dict(lab), shot=shot, script="wait 2500\npress AC\nwait %d\n" % (2000 + 700 * len(keys)))
    s = s0 or start()
    for k in keys: s = step(s, k)
    img = np.array(Image.open(shot).convert("L"))
    if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
    d = int(((img < 128) != S.render(*pose(s), S.sectors())).sum())
    print(f"{len(keys)} keys: pose {pose(s)}, zone {floor(s['px'], s['pz'])[0]}, {d} pixels differ", flush=True); return d


if __name__ == "__main__":
    pl, end = plan(); zs = []
    for st, k in pl:
        z = floor(st["px"], st["pz"])[0]
        if not zs or zs[-1][0] != z: zs.append((z, len(zs) and pl.index((st, k))))
    print("plan:", len(pl), "frames; zones in order", [z for z, _ in zs], "; back at", pose(end), flush=True)
    ok = True
    for n in range(0, len(pl), 120):                     # each stretch from the plan's state, its keys, checked at its end
        seg = pl[n:n + 120]; ok &= test([k for _, k in seg], seg[0][0]) == 0
    dst, _ = build()
    print("rom:", os.path.normpath(dst), "exact:", ok)

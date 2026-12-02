"""Native balloons and daggers (mirrors trogg.py: spawn_hazards, random, random_x, spawn,
update_movers). Movers live in RAM at MOV (16 bytes each:
active, pause, X frac/lo/hi, Y frac/lo/hi, vx lo/hi, vy lo/hi); the generator and timers at HZ.
Each tick the movers are also written into the collision object table (after the level's
objects) as deadly entries, so the existing hit test handles them."""
import trogg as T
import logic as G
from mac import *

MOV, HZ = 0x5100, 0x5200
NM = T.MAX_MOVERS


def emit_init(a):                   # level (re)start: no movers, seed, timers 0
    a.ldw(2, MOV - 1); a.ld(0x56, 0); a.ld(0x5E, 16 * NM)
    a.label("hz_clr"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("hz_clr", cc="NZ")
    a.ldw(2, HZ - 1)
    for v in (T.RNG_SEED[0], T.RNG_SEED[1], 0, 0): a.ld(0x56, v); a.st_inc(0x56, 2)
    # the movers' collision entries (after the level's objects): dead until one is spawned
    G.hdr(a, G.H_NOBJ, 0x1E); mov8(a, 0x23, 0x1E); a.ld(0x65, NM)
    a.label("hz_ce"); G.obj_ptr(a, 0x23, 2, pre=True)
    for _ in range(6): a.ld(0x56, 0); a.st_inc(0x56, 2)                   # (l, t, img, kind: 0; alive 0 at +6)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.movrr(0x57, 0x23); a.sb(0x57, 0xFF); a.movrr0(0x23, 0x57); a.sb(0x65, 1); a.jmp("hz_ce", cc="NZ")


def emit_hazards(a, spawn="hz_spawn"):
    """'hazards': called every tick after Trogg moves. img_*: collision image offsets (8*index)."""
    a.label("hazards")
    a.ldw(0, HZ); a.ldm(0x10, 0x13, ireg=0, bank1=False)                 # rng lo, hi, bal, dag timers
    for tm, kind, period in ((0x12, T.MV_BALLOON, T.BAL_TIME), (0x13, T.MV_DAGGER, T.DAG_TIME)):
        sp, no = L("hs"), L("hn")
        test8(a, tm); a.jmp(sp, cc="NZ", neg=True)
        a.movrr(0x57, tm); a.sb(0x57, 1); a.movrr0(tm, 0x57); a.jmp(no, cc="NZ")
        a.label(sp)
        a.ld0(0x22, kind); a.cal(spawn); a.ld0(tm, period)
        a.label(no)
    a.ldw(2, HZ - 1)
    for r in (0x10, 0x11, 0x12, 0x13): a.movrr(0x56, r); a.st_inc(0x56, 2)
    # ---- move them, and write their collision entries
    G.hdr(a, G.H_NOBJ, 0x1E)
    mov8(a, 0x23, 0x1E)                                                 # entry index
    a.ld(0x65, NM); a.ld0(0x22, 0)                                      # count, record offset
    a.label("hz_mv")
    a.movrr(0x57, 0x22); a.movrr0(0x38, 0x57); a.ld(0x78, MOV >> 8)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)   # (img, xo, yo, sprite at 12..15)
    gone, wr, ent = L("hg"), L("hw"), L("he")
    nxt = L("hx")
    test8(a, 0x00); a.jmp(nxt, cc="NZ", neg=True)                      # empty: its entry is already dead
    pz = L("hp")
    test8(a, 0x01); a.jmp(pz, cc="NZ", neg=True)
    a.movrr(0x57, 0x01); a.sb(0x57, 1); a.movrr0(0x01, 0x57); a.jmp(wr)
    a.label(pz)
    # X += vx, Y += vy (24-bit, velocities sign-extended): bank0 $1A..$1C, $1D..$1F
    for v, d, bk in ((0x08, 0x1A, 0x42), (0x0A, 0x1D, 0x45)):
        mov8(a, d, v); mov8(a, d + 1, v + 1); a.ld0(d + 2, 0)
        sx = L("sx"); test8(a, v + 1, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld0(d + 2, 0xFF)
        a.label(sx)
        src = 0x02 if v == 0x08 else 0x05
        for k in range(3): a.movrr(bk + k, src + k)
        a.addm(bk, d, 3)
        for k in range(3): a.movrr0(src + k, bk + k)
    kb, kf = L("kb"), L("kf")
    a.movrr(0x57, 0x00); a.xr(0x57, T.MV_FLYING); a.jmp(kf, cc="NZ")
    # flying meanie: gone off the left of the level, or MOVER_RANGE from Trogg
    test8(a, 0x04, 0x80); a.jmp(gone, cc="NZ")
    mov16(a, 0x18, 0x03); sub16(a, 0x18, 0x26)                         # x - tx
    pn = L("pn"); test8(a, 0x19, 0x80); a.jmp(pn, cc="NZ", neg=True)
    a.movrr(0x40, 0x18); a.movrr(0x41, 0x19); a.inv(0x40); a.inv(0x41); a.movrr0(0x18, 0x40); a.movrr0(0x19, 0x41)
    add16i(a, 0x18, 1, k=0x1A)
    a.label(pn)
    ld16(a, 0x1A, T.MOVER_RANGE); cmp16(a, 0x18, 0x1A); a.jmp(gone, cc="C", neg=True); a.jmp(wr)
    a.label(kf)
    a.movrr(0x57, 0x00); a.xr(0x57, T.MV_BALLOON); a.jmp(kb, cc="NZ")
    test8(a, 0x07, 0x80); a.jmp(gone, cc="NZ"); a.jmp(wr)            # balloon: gone above the top
    a.label(kb)                                                         # dagger: bottom, or x < -10
    test8(a, 0x07, 0x80); a.jmp("hz_dx", cc="NZ")                    # (above the top: just x)
    G.hdr(a, G.H_H, 0x18, 0x19); cmp16(a, 0x06, 0x18); a.jmp(gone, cc="C", neg=True)
    a.label("hz_dx")
    mov16(a, 0x18, 0x03); add16i(a, 0x18, 10, k=0x1A); test8(a, 0x19, 0x80); a.jmp(gone, cc="NZ"); a.jmp(wr)
    a.label(gone); a.ld0(0x00, 0)
    a.label(wr)                                                         # write bytes 0..7 back
    a.movrr(0x57, 0x22); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.ld(0x7A, MOV >> 8)
    nb = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb)
    for k in range(8): a.movrr(0x56, k); a.st_inc(0x56, 2)
    a.label(ent)                                                        # collision entry
    # l = x - xo, t = y - yo, img, kind 3, alive (image, origin from the record)
    mov8(a, 0x18, 0x0D); a.ld0(0x19, 0); mov8(a, 0x1A, 0x0E); a.ld0(0x1B, 0); mov8(a, 0x1C, 0x0C)
    mov16(a, 0x14, 0x03); sub16(a, 0x14, 0x18); mov16(a, 0x16, 0x06); sub16(a, 0x16, 0x1A)
    G.obj_ptr(a, 0x23, 2, pre=True)
    for r in (0x14, 0x15, 0x16, 0x17, 0x1C): a.movrr(0x56, r); a.st_inc(0x56, 2)
    a.ld(0x56, T.MEANIE); a.st_inc(0x56, 2)
    a.ld(0x56, 0); al = L("al"); test8(a, 0x00); a.jmp(al, cc="NZ", neg=True); a.ld(0x56, 1)
    a.label(al); a.st_inc(0x56, 2)
    a.label(nxt)
    a.movrr(0x57, 0x22); a.sb(0x57, 0xF0); a.movrr0(0x22, 0x57)        # next record (+16)
    a.movrr(0x57, 0x23); a.sb(0x57, 0xFF); a.movrr0(0x23, 0x57)        # next entry
    a.sb(0x65, 1); a.jmp("hz_mv", cc="NZ")
    a.rtn()


def emit_spawn(a, rx="hz_rx", tail_bal=(0, 0, 0, 0), tail_dag=(0, 0, 0, 0)):
    # ---- spawn: kind in bank0 $22 (generator in $10, $11)
    a.label("hz_spawn")
    a.ld0(0x23, 16 * (NM - 1))                                          # find a free slot, 11..0
    a.ld(0x65, NM)
    a.label("hz_find")
    a.movrr(0x57, 0x23); a.movrr0(0x38, 0x57); a.ld(0x78, MOV >> 8); a.ldm(0x00, 0x00, ireg=0, bank1=False)
    fr = L("fr")
    test8(a, 0x00); a.jmp(fr, cc="NZ", neg=True)
    a.movrr(0x57, 0x23); a.sb(0x57, 16); a.movrr0(0x23, 0x57)
    a.sb(0x65, 1); a.jmp("hz_find", cc="NZ"); a.rtn()
    a.label(fr)
    dg, go = L("dg"), L("go")
    a.movrr(0x57, 0x22); a.xr(0x57, T.MV_BALLOON); a.jmp(dg, cc="NZ")
    mov16(a, 0x18, 0x26)                                                # balloon: mid = tx
    a.cal(rx)
    G.hdr(a, G.H_H, 0x00, 0x01); add16i(a, 0x00, 0x10000 - 4, k=0x02)  # y = h - 4
    rec = [T.MV_BALLOON, T.PAUSE, 0, None, None, 0, ("y", 0), ("y", 1), 0, 0, T.BAL_VY & 0xFF, (T.BAL_VY >> 8) & 0xFF]
    a.jmp(go)
    a.label(dg)                                                         # dagger: aimed ahead
    a.movrr(0x57, 0x36); a.sb(0x57, 4); a.movrr0(0x02, 0x57); a.ld0(0x03, 0)
    hp = L("hp"); a.jmp(hp, cc="C", neg=True); a.ld0(0x02, 0)
    a.label(hp)
    # P = 85 h = h + 4h + 16h + 64h
    mov16(a, 0x00, 0x02)
    for _ in range(3):
        for _ in range(2):
            a.movrr(0x40, 0x02); a.movrr(0x41, 0x03); a.clc(); a.rou(0x40); a.rou(0x41)
            a.movrr0(0x02, 0x40); a.movrr0(0x03, 0x41)
        add16(a, 0x00, 0x02)
    # mid = tx + h + (85h >> 8)
    a.movrr(0x57, 0x36); a.sb(0x57, 4); a.movrr0(0x02, 0x57); a.ld0(0x03, 0)
    hq = L("hq"); a.jmp(hq, cc="C", neg=True); a.ld0(0x02, 0)
    a.label(hq)
    mov16(a, 0x18, 0x26); add16(a, 0x18, 0x02); mov8(a, 0x02, 0x01); a.ld0(0x03, 0); add16(a, 0x18, 0x02)
    a.cal(rx)
    ld16(a, 0x00, 4)
    a.label(go)
    # record: kind, pause, X (0, x), Y (0, y), vx, vy  -> MOV + slot
    a.movrr(0x57, 0x23); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.ld(0x7A, MOV >> 8)
    nb3 = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb3, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb3)
    a.movrr(0x56, 0x22); a.st_inc(0x56, 2)
    a.ld(0x56, T.PAUSE); a.st_inc(0x56, 2)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.movrr(0x56, 0x20); a.st_inc(0x56, 2); a.movrr(0x56, 0x21); a.st_inc(0x56, 2)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.movrr(0x56, 0x00); a.st_inc(0x56, 2); a.movrr(0x56, 0x01); a.st_inc(0x56, 2)
    vb = L("vb")
    a.movrr(0x57, 0x22); a.xr(0x57, T.MV_BALLOON); a.jmp(vb, cc="NZ", neg=True)
    for v in (T.DAG_VX & 0xFF, (T.DAG_VX >> 8) & 0xFF, T.DAG_VY & 0xFF, (T.DAG_VY >> 8) & 0xFF) + tuple(tail_dag):
        a.ld(0x56, v & 0xFF); a.st_inc(0x56, 2)
    a.rtn()
    a.label(vb)
    for v in (0, 0, T.BAL_VY & 0xFF, (T.BAL_VY >> 8) & 0xFF) + tuple(tail_bal):
        a.ld(0x56, v & 0xFF); a.st_inc(0x56, 2)
    a.rtn()


def emit_rand(a):
    # ---- random_x: $20,$21 = mid ($18,$19) + t - spread/2, t = 9 random bits <= spread
    a.label("hz_rx")
    a.cal("hz_rnd")
    mov8(a, 0x1A, 0x10); a.movrr(0x57, 0x11); a.an(0x57, 1); a.movrr0(0x1B, 0x57)
    ld16(a, 0x1C, T.SPREAD); cmp16(a, 0x1C, 0x1A); a.jmp("hz_rx", cc="C")
    mov16(a, 0x20, 0x18); add16(a, 0x20, 0x1A); add16i(a, 0x20, (0x10000 - (T.SPREAD >> 1)) & 0xFFFF, k=0x1C)
    a.rtn()

    # ---- the xorshift step on $10 (lo), $11 (hi)
    a.label("hz_rnd")
    c1, c2 = L("c1"), L("c2")
    a.movrr(0x56, 0x10); a.clc(); a.rod(0x56)                           # lo >> 1
    test8(a, 0x11, 0x01); a.jmp(c1, cc="NZ", neg=True); a.xr(0x56, 0x80)
    a.label(c1)
    a.movrr(0x55, 0x10); a.an(0x55, 0x01)                              # c2 = lo & 1 (kept in $55)
    a.xorrr(0x56, 0x11); a.movrr0(0x11, 0x56)                          # hi = a1
    a.movrr(0x57, 0x11); a.clc(); a.rod(0x57)
    a.movrr0(0x1D, 0x55); a.movrr(0x54, 0x1D); a.an(0x54, 0xFF); a.jmp(c2, cc="NZ", neg=True); a.xr(0x57, 0x80)
    a.label(c2)
    a.xorrr(0x57, 0x10); a.movrr0(0x10, 0x57)                          # lo = a2
    a.movrr(0x56, 0x11); a.xorrr(0x56, 0x10); a.movrr0(0x11, 0x56)     # hi ^= lo
    a.rtn()


def emit_draw_movers(a, draws="draws"):
    """Each frame: draw (saving) every mover with 0 <= x < 1024."""
    a.label("draw_movers")
    a.ld0(0x23, 0); a.ld(0x6D, NM)
    a.label("dm_lp")
    a.movrr(0x57, 0x23); a.movrr0(0x38, 0x57); a.ld(0x78, MOV >> 8)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    nx = L("dn")
    test8(a, 0x00); a.jmp(nx, cc="NZ", neg=True)
    test8(a, 0x04, 0xFC); a.jmp(nx, cc="NZ")                            # x < 0 or x >= 1024
    for dst, lo, hi in ((0x10, 0x03, 0x04), (0x11, 0x06, 0x07)):
        a.movrr(0x58, lo); a.movrr(0x59, hi)
        for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    mov8(a, 0x12, 0x0F)
    a.cal(draws)
    a.label(nx)
    a.movrr(0x57, 0x23); a.sb(0x57, 0xF0); a.movrr0(0x23, 0x57)
    a.sb(0x6D, 1); a.jmp("dm_lp", cc="NZ")
    a.rtn()

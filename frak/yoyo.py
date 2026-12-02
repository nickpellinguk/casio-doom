"""Native yoyo (mirrors trogg.py: start_yoyo, yoyo_out, yoyo_back, yoyo_position, yoyo_collide),
and its drawing. Runs from RAM (see frakrom.py). State at YO: t, p, x lo/hi, y lo/hi, db, doyoyo."""
import trogg as T
import logic as G
import fengine as E
import hazards as H
from mac import *

YO = 0x5300


def yo_ld(a): a.cal("yo_ldr")
def yo_st(a): a.cal("yo_str")


def emit_yoyo(a, IMGC, restore_one):
    a.label("yo_ldr"); a.ldw(0, YO); a.ldm(0x00, 0x07, ireg=0, bank1=False); a.rtn()
    a.label("yo_str"); a.ldw(2, YO - 1)
    for r in range(8): a.movrr(0x56, r); a.st_inc(0x56, 2)
    a.rtn()
    # ---- position: yo_x = tx +- (p + 12) (one further left if there are tenths), yo_y = ty - 11
    a.label("yo_pos")
    mov8(a, 0x08, 0x01); a.ld0(0x09, 0); add16i(a, 0x08, 12, k=0x0A)
    rt = L("rt"); test8(a, 0x30); a.jmp(rt, cc="NZ", neg=True)
    mov16(a, 0x02, 0x26); sub16(a, 0x02, 0x08)
    nt = L("nt"); test8(a, 0x00); a.jmp(nt, cc="NZ", neg=True); add16i(a, 0x02, 0xFFFF, k=0x0A)
    a.label(nt); a.jmp("yo_py")
    a.label(rt); mov16(a, 0x02, 0x26); add16(a, 0x02, 0x08)
    a.label("yo_py"); mov16(a, 0x04, 0x36); add16i(a, 0x04, 0x10000 - 11, k=0x0A)
    a.rtn()
    # ---- start: out, length 1 for this tick's position, then 0
    a.label("start_yoyo")
    yo_ld(a)
    a.ld0(0x2F, T.YOYO_OUT); a.ld0(0x00, 0); a.ld0(0x01, 1)
    a.cal("yo_pos"); yo_st(a); a.cal("yo_coll"); yo_ld(a)
    sh = L("sh")
    a.movrr0(0x1D, 0x53); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(sh, cc="NZ", neg=True)
    a.ld0(0x2F, T.YOYO_BACK); a.ld0(0x06, 1)
    a.label(sh); a.ld0(0x01, 0); yo_st(a); a.rtn()
    # ---- out: longer while the key is held (to YOYO_MAX), back when let go, on a hit, or at the left edge
    a.label("yoyo_out")
    yo_ld(a); a.ld0(0x0E, 0)                                            # turn
    ch, mv = L("ch"), L("mv")
    test8(a, 0x07); a.jmp(ch, cc="NZ", neg=True)
    a.movrr(0x57, 0x01); a.sb(0x57, T.YOYO_MAX); a.jmp(ch, cc="C", neg=True)
    a.movrr(0x57, 0x00); a.sb(0x57, 0xFD); a.movrr0(0x00, 0x57)        # t += 3
    nc = L("nc"); a.sb(0x57, 10); a.jmp(nc, cc="C"); a.movrr0(0x00, 0x57)
    a.movrr(0x57, 0x01); a.sb(0x57, 0xFF); a.movrr0(0x01, 0x57)
    a.label(nc)
    a.movrr(0x57, 0x01); a.sb(0x57, 0xFF); a.movrr0(0x01, 0x57); a.jmp(mv)   # p += 1
    a.label(ch); a.ld0(0x0E, 1)
    a.label(mv)
    a.cal("yo_pos"); yo_st(a)
    a.ldw(2, YO + 7); a.movrr(0x56, 0x0E); a.st_inc(0x56, 2)           # turn -> YO+8
    a.cal("yo_coll"); yo_ld(a)
    bk = L("bk")
    a.movrr0(0x1D, 0x53); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(bk, cc="NZ")
    a.ldw(0, YO + 8); a.ldm(0x08, 0x08, ireg=0, bank1=False)
    test8(a, 0x08); a.jmp(bk, cc="NZ")
    test8(a, 0x03, 0x80); a.jmp(bk, cc="NZ")                          # yo_x < 0
    a.movrr(0x57, 0x03); a.an(0x57, 0xFF); a.jmp("yo_ok", cc="NZ")
    a.movrr(0x57, 0x02); a.sb(0x57, 2); a.jmp(bk, cc="C")              # yo_x < 2
    a.label("yo_ok"); a.rtn()
    a.label(bk); a.ld0(0x2F, T.YOYO_BACK); a.ld0(0x06, 1); yo_st(a); a.rtn()
    # ---- back: shorter by 1.3, home at 0
    a.label("yoyo_back")
    yo_ld(a)
    a.movrr(0x57, 0x00); a.sb(0x57, 3); a.movrr0(0x00, 0x57)
    a.movrr(0x56, 0x01); a.sb(0x56, 1); a.movrr0(0x01, 0x56)
    nb = L("nb")
    a.movrr(0x57, 0x00); a.an(0x57, 0x80); a.jmp(nb, cc="NZ", neg=True)  # t < 0: t += 10, p -= 1
    a.movrr(0x57, 0x00); a.sb(0x57, 0xF6); a.movrr0(0x00, 0x57)
    a.movrr(0x56, 0x01); a.sb(0x56, 1); a.movrr0(0x01, 0x56)
    a.label(nb)
    home, go = L("hm"), L("go")
    test8(a, 0x01, 0x80); a.jmp(home, cc="NZ")
    a.movrr(0x57, 0x01); a.orrr(0x57, 0x00); a.an(0x57, 0xFF); a.jmp(go, cc="NZ")
    a.label(home)
    a.ld0(0x2F, T.STAND); a.ld0(0x00, 0); a.ld0(0x01, 0); yo_st(a); a.rtn()
    a.label(go)
    a.cal("yo_pos"); yo_st(a); a.cal("yo_coll"); a.rtn()

    # ---- the yoyo's box against meanies (knocked flying) and movers (balloons, daggers destroyed)
    # biased (x ^ $8000) so the 16-bit compares are signed
    a.label("yo_coll")
    a.ld(0x53, 0)
    a.cal("yc_box")
    G.hdr(a, G.H_NOBJ, 0x1E)
    nob = L("nob"); test8(a, 0x1E); a.jmp(nob, cc="NZ", neg=True)
    a.movrr(0x65, 0x1E)
    a.movrr(0x57, 0x1E); a.sb(0x57, 1); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57)
    a.movrr0(0x1D, 0x57); a.movrr(0x63, 0x1D)                          # record offset of the last object
    a.label("yc_lp")
    a.movrr0(0x38, 0x63); a.ld(0x78, G.OBJ_RAM >> 8); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    nx = L("ynx")
    test8(a, 0x06); a.jmp(nx, cc="NZ", neg=True)
    a.movrr(0x57, 0x05); a.xr(0x57, T.MEANIE); a.jmp(nx, cc="NZ")
    # image record: h, ..., w (byte 7)
    a.movrr(0x57, 0x04); a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    def hit(skip): a.cal("yc_hit"); test8(a, 0x1E); a.jmp(skip, cc="NZ", neg=True)
    mov16(a, 0x16, 0x00); mov16(a, 0x0A, 0x02); mov8(a, 0x09, 0x0F); hit(nx)
    # hit: gone from the level (its background back), and launched flying
    a.ld(0x53, 1)
    a.movrr0(0x3A, 0x63); a.ld(0x7A, G.OBJ_RAM >> 8)
    for _ in range(5): a.movrr(0x57, 0x3A); a.sb(0x57, 0xFF); a.movrr0(0x3A, 0x57)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    # flying mover: x = l + xo, y = t + yo, from slot 11 down (none free: it just vanishes)
    mov8(a, 0x24, 0x0D); a.ld0(0x25, 0); add16(a, 0x00, 0x24)
    mov8(a, 0x24, 0x0E); a.ld0(0x25, 0); add16(a, 0x02, 0x24)
    a.movrr0(0x1E, 0x63); a.movrr(0x57, 0x1E)
    for _ in range(3): a.clc(); a.rod(0x57)
    a.movrr0(0x1F, 0x57)                                               # object index (for its save info)
    a.ld0(0x23, 16 * (T.MAX_MOVERS - 1)); a.ld(0x66, T.MAX_MOVERS)
    a.label("yf_find")
    a.movrr(0x57, 0x23); a.movrr0(0x38, 0x57); a.ld(0x78, H.MOV >> 8); a.ldm(0x1E, 0x1E, ireg=0, bank1=False)
    fr, nofree = L("fr"), L("nf")
    test8(a, 0x1E); a.jmp(fr, cc="NZ", neg=True)
    a.movrr(0x57, 0x23); a.sb(0x57, 16); a.movrr0(0x23, 0x57)
    a.sb(0x66, 1); a.jmp("yf_find", cc="NZ"); a.jmp(nofree)
    a.label(fr)
    a.movrr(0x57, 0x23); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.ld(0x7A, H.MOV >> 8)
    nb2 = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb2, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb2)
    for v in (T.MV_FLYING, 0, 0): a.ld(0x56, v); a.st_inc(0x56, 2)
    a.movrr(0x56, 0x00); a.st_inc(0x56, 2); a.movrr(0x56, 0x01); a.st_inc(0x56, 2)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.movrr(0x56, 0x02); a.st_inc(0x56, 2); a.movrr(0x56, 0x03); a.st_inc(0x56, 2)
    a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.ld(0x56, T.YOYO_HIT_SPEED); vr = L("vr"); test8(a, 0x30); a.jmp(vr, cc="NZ", neg=True)
    a.ld(0x56, (256 - T.YOYO_HIT_SPEED) & 0xFF)
    a.label(vr); a.st_inc(0x56, 2)
    a.ld(0x56, 0); a.st_inc(0x56, 2); a.st_inc(0x56, 2)
    a.movrr(0x56, 0x04); a.st_inc(0x56, 2)                            # img
    a.movrr(0x56, 0x0D); a.st_inc(0x56, 2); a.movrr(0x56, 0x0E); a.st_inc(0x56, 2)   # xo, yo
    a.movrr(0x56, 0x07); a.st_inc(0x56, 2)                            # sprite (object record byte 7)
    a.label(nofree)
    # its background back: save info [sp lo, sp hi, pieces] at SAVE_TAB + 4 * index
    a.movrr(0x57, 0x1F); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57)
    a.movrr0(0x39, 0x57); a.ld(0x79, G.SAVE_TAB >> 8)
    a.ldm(0x5A, 0x5C, ireg=1, bank1=True)
    a.movrr0(0x1D, 0x5A); a.movrr(0x76, 0x1D); a.movrr0(0x1D, 0x5B); a.movrr(0x77, 0x1D)
    a.movrr0(0x1D, 0x5C); a.movrr(0x66, 0x1D)
    a.label("yc_pp"); a.cal(restore_one); a.sb(0x66, 1); a.jmp("yc_pp", cc="NZ")
    a.cal("yc_box")
    a.label(nx)
    a.movrr0(0x1D, 0x63); a.movrr(0x57, 0x1D); a.sb(0x57, 8); a.movrr0(0x1D, 0x57); a.movrr(0x63, 0x1D)
    a.sb(0x65, 1); a.jmp("yc_lp", cc="NZ")
    a.label(nob)
    # movers, 11..0: anything but a flying meanie is destroyed
    a.ld0(0x23, 16 * (T.MAX_MOVERS - 1)); a.ld(0x65, T.MAX_MOVERS)
    a.label("ym_lp")
    a.movrr(0x57, 0x23); a.movrr0(0x38, 0x57); a.ld(0x78, H.MOV >> 8)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    mn = L("mn")
    test8(a, 0x00); a.jmp(mn, cc="NZ", neg=True)
    # image: h at IMGC + img, w at + 7
    a.movrr(0x57, 0x0C); a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x08, 0x08, ireg=0, bank1=False)
    a.movrr(0x57, 0x0C); a.sb(0x57, 0xF9); a.movrr0(0x38, 0x57); a.ldm(0x09, 0x09, ireg=0, bank1=False)
    mov8(a, 0x24, 0x0D); a.ld0(0x25, 0); mov16(a, 0x16, 0x03); sub16(a, 0x16, 0x24)   # left
    mov8(a, 0x24, 0x0E); a.ld0(0x25, 0); mov16(a, 0x0A, 0x06); sub16(a, 0x0A, 0x24)   # top
    hit(mn)
    a.ld(0x53, 1)
    a.movrr(0x57, 0x00); a.xr(0x57, T.MV_FLYING); a.jmp(mn, cc="NZ", neg=True)
    a.movrr(0x57, 0x23); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.ld(0x7A, H.MOV >> 8)
    nb3 = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb3, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb3); a.ld(0x56, 0); a.st_inc(0x56, 2)
    a.label(mn)
    a.movrr(0x57, 0x23); a.sb(0x57, 16); a.movrr0(0x23, 0x57)
    a.sb(0x65, 1); a.jmp("ym_lp", cc="NZ")
    a.rtn()

    a.label("yc_hit")                 # l $16, t $0A, w $09, h $08 against the yoyo ($10 x, $12 y)
    a.ld0(0x1E, 0); ms = L("ms")
    for src, pos, ext, lo, hi in ((0x16, 0x10, 0x09, 62, 68), (0x0A, 0x12, 0x08, 58, 65)):
        mov16(a, 0x18, src); sub16(a, 0x18, pos); add16i(a, 0x18, 64, k=0x1A)   # d + 64
        test8(a, 0x19); a.jmp(ms, cc="NZ"); test8(a, 0x18, 0x80); a.jmp(ms, cc="NZ")
        a.movrr(0x57, 0x18); a.sb(0x57, hi); a.jmp(ms, cc="C", neg=True)       # too far right / below
        a.movrr(0x57, 0x18); a.addrr(0x57, ext); a.sb(0x57, lo); a.jmp(ms, cc="C")   # too far left / above
    a.ld0(0x1E, 1)
    a.label(ms); a.rtn()
    a.label("yc_box"); yo_ld(a); mov16(a, 0x10, 0x02); mov16(a, 0x12, 0x04); a.rtn()



def emit_yoyo_draw(a, draws, sid):
    def q(dst, src):                 # dst (bank0 byte) = src pair >> 2
        a.movrr(0x58, src); a.movrr(0x59, src + 1)
        for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    yo_ld = lambda a: (a.ldw(0, YO), a.ldm(0x00, 0x07, ireg=0, bank1=False))
    # ---- drawing: the string (a row from his hand to the yoyo) and the yoyo, saved on the side stack
    a.label("yo_draw")
    a.movrr(0x57, 0x2F); a.sb(0x57, T.YOYO_OUT); a.jmp("yd_go", cc="C", neg=True)
    a.rtn()
    a.label("yd_go")
    yo_ld(a)
    # hand: tx +- 12 ; row = (yo_y - 1) >> 2 ; columns from min to max of hand>>2, yo_x>>2
    hl = L("hl"); mov16(a, 0x08, 0x26); add16i(a, 0x08, 12, k=0x0A)
    test8(a, 0x30); a.jmp(hl, cc="NZ", neg=True); mov16(a, 0x08, 0x26); add16i(a, 0x08, 0x10000 - 12, k=0x0A)
    a.label(hl)
    q(0x10, 0x08); q(0x11, 0x02)                                        # hand qx, yoyo qx
    mov16(a, 0x0C, 0x04); add16i(a, 0x0C, 0xFFFF, k=0x0A); q(0x12, 0x0C)   # row
    sw = L("sw"); a.movrr(0x57, 0x11); a.subrr(0x57, 0x10); a.jmp(sw, cc="C", neg=True)
    mov8(a, 0x0E, 0x10); mov8(a, 0x10, 0x11); mov8(a, 0x11, 0x0E)     # x0 <= x1
    a.label(sw)
    # side-stack entry: the band's bytes, then [X0, page, w, 1]
    a.movrr(0x57, 0x12); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57)
    a.sb(0x57, (256 - E.BM) & 0xFF); a.movrr0(0x19, 0x57)              # page
    # the bit for the row, in the LCD's order: T[1 << (row & 7)]
    a.ld(0x5D, 1); a.movrr(0x57, 0x12); a.an(0x57, 7); a.movrr0(0x1E, 0x57)
    sl = L("sl"); a.label(sl); test8(a, 0x1E); a.jmp(sl + "d", cc="NZ", neg=True)
    a.clc(); a.rou(0x5D); a.movrr(0x57, 0x1E); a.sb(0x57, 1); a.movrr0(0x1E, 0x57); a.jmp(sl)
    a.label(sl + "d")
    a.movrr0(0x38, 0x5D); a.ld(0x78, E.TT >> 8); a.ldm(0x5D, 0x5D, ireg=0, bank1=True)
    a.movrr0(0x1B, 0x5D)                                                # bit
    a.movrr(0x57, 0x11); a.subrr(0x57, 0x10); a.sb(0x57, 0xFF); a.movrr0(0x1A, 0x57)   # w
    mov8(a, 0x16, 0x10); mov8(a, 0x20, 0x1A); E.emit_split(a); E.emit_save_band(a)
    a.movrr(0x5E, 0x1A)
    a.label("yd_col")
    a.movrr(0x57, 0x16); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x19); a.ldm(0x56, 0x56, ireg=1, bank1=True)
    a.orrr(0x56, 0x1B); E.emit_bm_store(a, 0)
    a.movrr(0x57, 0x16); a.sb(0x57, 0xFF); a.movrr0(0x16, 0x57)
    a.sb(0x5E, 1); a.jmp("yd_col", cc="NZ")
    a.movrr(0x60, 0x10); a.movrr(0x61, 0x19); a.movrr(0x62, 0x1A); a.ld(0x5F, 1)
    a.movrr0(0x3A, E.SP_LO); a.movrr0(0x1D, E.SP_HI); a.movrr(0x7A, 0x1D)
    for r in (0x60, 0x61, 0x62, 0x5F): a.st_inc(r, 2)
    a.movrr(E.SP_LO, 0x3A); a.movrr0(0x1D, 0x7A); a.movrr(E.SP_HI, 0x1D)
    # the yoyo
    q(0x10, 0x02); q(0x11, 0x04); a.ld0(0x12, sid); a.jmp(draws)



def emit_glue(a, standing):
    a.label("yo_keys")                                  # keys(): the yoyo key (bit 16), debounced
    a.ldw(0, YO + 6); a.ldm(0x08, 0x09, ireg=0, bank1=False)
    db, st = L("db"), L("st")
    test8(a, 0x08); a.jmp(db, cc="NZ")
    a.ld0(0x09, 0); test8(a, 0x1E, 0x10); a.jmp(st, cc="NZ", neg=True); a.ld0(0x09, 1); a.jmp(st)
    a.label(db); a.ld0(0x09, 0); test8(a, 0x1E, 0x10); a.jmp(st, cc="NZ"); a.ld0(0x08, 0)
    a.label(st)
    a.ldw(2, YO + 5); a.movrr(0x56, 0x08); a.st_inc(0x56, 2); a.movrr(0x56, 0x09); a.st_inc(0x56, 2)
    a.rtn()
    a.label("yo_disp")
    a.movrr(0x57, 0x2F); a.xr(0x57, T.YOYO_OUT); a.jmp("yoyo_out", cc="NZ", neg=True)
    a.movrr(0x57, 0x2F); a.xr(0x57, T.YOYO_BACK); a.jmp("yoyo_back", cc="NZ", neg=True)
    a.jmp(standing)
    a.label("yo_init")
    a.ldw(2, YO - 1); a.ld(0x56, 0); a.ld(0x5E, 9)
    a.label("yi_lp"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("yi_lp", cc="NZ")
    a.rtn()

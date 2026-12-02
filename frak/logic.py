#!/usr/bin/env python3
"""Native port of Trogg's movement (mirrors trogg.py exactly).

Bank 0 (runtime): $00-$0F record buffer; $10 qx; $12 Y1; $16 Y2; $18 RY; $1A rx; $1C found;
$20 best py20; $22 best idx; $23 plat found; $24 const temp; $26 tx; $28 Y; $2A Y0 (= 20*ty);
$2C f; $2D tv; $2E xvel; $2F state; $30 face; $31 dead; $32 ud_db; $33 lr_db; $34 xmove;
$35 ymove; $36 ty. Bank 1: $63 onplat, $64 jump, $65 up, $66 prev state, $67 tv_prev.
Platform records (8 bytes): x, x+w, 20*y.  Ladder records (16): x, 20*top, 20*(top+ext),
20*(top+len), 20*(top+len-1).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, HERE)
from asm import Asm
from mac import *
import trogg as T

STAND, WALK, FALL, CLIMB = T.STAND, T.WALK, T.FALL, T.CLIMB


def tables(Lv):
    pt = bytearray()
    for (x, y, w), b in zip(Lv["plats"], Lv["bouncy"]):
        pt += bytes([x & 0xFF, x >> 8, (x + w) & 0xFF, (x + w) >> 8, (20 * y) & 0xFF, (20 * y) >> 8, b])   # 7 bytes
    lt = bytearray()
    for (lx, top, ln, ext) in Lv["ladders"]:
        v = [lx, 20 * top, 20 * (top + ext), 20 * (top + ln), 20 * (top + ln - 1)]
        for q in v: lt += bytes([q & 0xFF, (q >> 8) & 0xFF])        # 10 bytes
    return bytes(pt), bytes(lt)


ANIM, TCLIMB, KEYS, GEMS, WON, IMGI = 0x70, 0x71, 0x72, 0x73, 0x74, 0x6F     # bank 1
# object table copy (the level's objects, then the 12 movers' entries: 8 bytes each, up to 64),
# per-object save info (4 bytes each), and the save area for their backgrounds
OBJ_RAM, SAVE_TAB, OBJ_SAVE, OBJ_SAVE_END = 0x5400, 0x5700, 0x4000, 0x4600
HDR = 0x5800                        # the current level's header (copied from ROM), see header()


def obj_ptr(a, idx, ireg, pre=False):
    """Index register ireg (0 IX, 1 IY, 2 IZ) = OBJ_RAM + 8 * entry index (bank-0 idx), less 1 if pre
    (IZ pre-increments). Uses $58, $59, $1D."""
    a.movrr(0x58, idx); a.ld(0x59, 0)
    for _ in range(3): a.clc(); a.rou(0x58); a.rou(0x59)
    if pre:
        nb = L("op"); a.sb(0x58, 1); a.jmp(nb, cc="C", neg=True); a.sb(0x59, 1); a.label(nb)
    a.sb(0x59, (256 - (OBJ_RAM >> 8)) & 0xFF)
    a.movrr0(0x38 + ireg, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x78 + ireg, 0x1D)
H_PT, H_LT, H_H20, H_HM1, H_XMAX, H_NOBJ, H_NKEYS, H_START, H_SY, H_CAM, H_LEV, H_OD, H_OT, H_OTLEN, H_H = \
    0, 3, 6, 8, 10, 12, 13, 14, 18, 20, 21, 23, 25, 27, 28


def header(Lv, PT, LT, LEV, OD, OT, otlen, qw):
    """32-byte level header: tables, counts, limits, start, camera range."""
    x, y = Lv["trogg"]; h = bytearray(32)
    def w16(o, v): h[o], h[o + 1] = v & 0xFF, (v >> 8) & 0xFF
    w16(H_PT, PT); h[H_PT + 2] = len(Lv["plats"]); w16(H_LT, LT); h[H_LT + 2] = len(Lv["ladders"])
    w16(H_H20, 20 * Lv["h"]); w16(H_HM1, 20 * (Lv["h"] - 1)); w16(H_XMAX, Lv["w"] - 10)
    h[H_NOBJ] = len(Lv["objs"]); h[H_NKEYS] = sum(1 for o in Lv["objs"] if o["kind"] == T.KEY)
    w16(H_START, x); w16(H_START + 2, 20 * y); w16(H_SY, y); h[H_CAM] = max(0, qw - 96)
    w16(H_LEV, LEV); w16(H_OD, OD); w16(H_OT, OT); h[H_OTLEN] = otlen // 8; w16(H_H, Lv["h"])
    return bytes(h)


def hdr(a, off, first, last=None):  # bank-0 registers first..last <- header bytes (via I0)
    a.ldw(0, HDR + off); a.ldm(first, first if last is None else last, ireg=0, bank1=False)
TROGG_IMGS = ([("sTrogg_sr_Beeb", 0), ("sTrogg_sl_Beeb", 0)] + [("sTrogg_wr_Beeb", f) for f in range(4)]
              + [("sTrogg_wl_Beeb", f) for f in range(4)] + [("sTrogg_cn_Beeb", 0)]
              + [("sTrogg_cu_Beeb", f) for f in range(2)] + [("sTrogg_cd_Beeb", f) for f in range(2)] + [("sTrogg_yr_Beeb", 0), ("sTrogg_yl_Beeb", 0)])


def coll_tables(Lv, IMGC):
    """Collision image records (16 bytes, page IMGC) + spans, and the object table (8 bytes each)."""
    imgs = list(TROGG_IMGS)
    for o in Lv["objs"]:
        k = (o["img"]["name"], o["img"]["frame"])
        if k not in imgs: imgs.append(k)
    assert len(imgs) <= 24
    page = bytearray(256); spans = bytearray(); SP0 = IMGC + 256
    for i, (name, f) in enumerate(imgs):           # 8-byte records; span pointers at +$C0
        im = T.image(name, f); p = SP0 + len(spans)
        bx0, bx1, by0, by1 = im["bbox"]
        page[8 * i: 8 * i + 8] = bytes([im["h"], bx0, bx1, by0, by1, im["xo"], im["yo"], 0])
        page[0xC0 + 2 * i: 0xC2 + 2 * i] = bytes([p & 0xFF, p >> 8])
        for l, r in im["spans"]: spans += bytes([l, r])
    obj = bytearray()
    for o in Lv["objs"]:
        i = imgs.index((o["img"]["name"], o["img"]["frame"]))
        obj += bytes([o["l"] & 0xFF, (o["l"] >> 8) & 0xFF, o["t"] & 0xFF, (o["t"] >> 8) & 0xFF, 8 * i, o["kind"], 1, 0])
    return bytes(page + spans), bytes(obj)


def emit_logic(a, IMGC=None, hazards=None, yo=None):

    # ---------------- platform_find: [Y1, Y2) in twentieths, column qx
    a.label("pfind")
    a.ld0(0x23, 0)
    if True:
        hdr(a, H_PT, 0x00, 0x02)
        test8(a, 0x02); a.jmp("pf_ret", cc="NZ", neg=True)
        a.movrr(0x57, 0x00); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x01); a.movrr(0x5E, 0x02); a.ld0(0x22, 0)
        a.label("pf_lp")
        a.ldm(0x00, 0x06, ireg=1, bank1=False)
        nx = "pf_nx"
        cmp16(a, 0x04, 0x12); a.jmp(nx, cc="C")                       # py20 < Y1
        cmp16(a, 0x04, 0x16); a.jmp(nx, cc="C", neg=True)             # py20 >= Y2
        cmp16(a, 0x10, 0x00); a.jmp(nx, cc="C")                       # qx < px
        cmp16(a, 0x10, 0x02); a.jmp(nx, cc="C", neg=True)             # qx >= px + w
        tk = L("tk")
        test8(a, 0x23); a.jmp(tk, cc="NZ", neg=True)
        cmp16(a, 0x04, 0x20); a.jmp(nx, cc="C", neg=True)             # not higher: keep the first
        a.label(tk)
        a.ld0(0x23, 1); mov16(a, 0x20, 0x04); mov8(a, 0x22, 0x06)     # (and whether it's bouncy)
        a.label(nx)
        a.sb(0x5E, 1); a.jmp("pf_lp", cc="NZ")
        a.label("pf_ret"); a.rtn()

    # ---------------- ladder_find: qx, Y1 -> Y2; onplat $63, jump $64. -> $1C, rx $1A, RY $18
    a.label("lfind")
    a.ld0(0x1C, 0); mov16(a, 0x1A, 0x10); mov16(a, 0x18, 0x12)
    cmp16(a, 0x16, 0x12)                                               # Y2 < Y1 ?
    a.ld(0x65, 0); a.jmp("lf_dn", cc="C", neg=True); a.ld(0x65, 1)
    a.label("lf_dn")
    # equal: nothing
    ne = L("ne")
    cmp16(a, 0x12, 0x16); a.jmp(ne, cc="C")
    cmp16(a, 0x16, 0x12); a.jmp(ne, cc="C")
    a.rtn()
    a.label(ne)
    if True:
        hdr(a, H_LT, 0x00, 0x02)
        test8(a, 0x02); a.jmp("pf_ret", cc="NZ", neg=True)
        a.movrr(0x57, 0x00); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x01); a.movrr(0x5E, 0x02)
        a.label("lf_lp")
        a.ldm(0x00, 0x07, ireg=1, bank1=False); a.ldm(0x08, 0x09, ireg=1, bank1=False)
        nx = "lf_nx"
        # d = qx - lx in [-6, 6]
        mov16(a, 0x24, 0x10); sub16(a, 0x24, 0x00)
        dp, dn = L("dp"), L("dn")
        test8(a, 0x25); a.jmp(dp, cc="NZ", neg=True)
        a.movrr(0x57, 0x25); a.xr(0x57, 0xFF); a.jmp(nx, cc="NZ")       # hi must be $FF
        a.movrr(0x57, 0x24); a.sb(0x57, 0xFA); a.jmp(nx, cc="C"); a.jmp(dn)
        a.label(dp)
        a.movrr(0x57, 0x24); a.sb(0x57, 7); a.jmp(nx, cc="C", neg=True)
        a.label(dn)
        a.movrr0(0x1E, 0x65); a.movrr(0x57, 0x1E); a.an(0x57, 1); a.jmp("lf_down", cc="NZ", neg=True)
        # --- up: t = jump ? TJ20 : T20 (into $06), end = E20 ($08... already at $06? see layout)
        # record: $00 lx, $02 T20, $04 TJ20, $06 E20, $08 B20
        jt = L("jt")
        mov16(a, 0x0A, 0x02)
        a.movrr0(0x1E, 0x64); a.movrr(0x57, 0x1E); a.an(0x57, 1); a.jmp(jt, cc="NZ", neg=True)
        mov16(a, 0x0A, 0x04)
        a.label(jt)                                                    # t in $0A
        op = L("op")
        a.movrr0(0x1E, 0x63); a.movrr(0x57, 0x1E); a.an(0x57, 1); a.jmp(op, cc="NZ", neg=True)
        cmp16(a, 0x12, 0x0A); a.jmp(nx, cc="C")                        # onplat and Y1 < t
        a.label(op)
        cmp16(a, 0x18, 0x0A); a.jmp(nx, cc="C")                        # RY < t
        cmp16(a, 0x16, 0x06); a.jmp(nx, cc="C", neg=True)              # Y2 >= end
        a.cal("lf_found")
        ut = L("ut")
        cmp16(a, 0x16, 0x0A); a.jmp(ut, cc="C")                        # Y2 < t -> RY = t
        mov16(a, 0x18, 0x16); a.rtn()                                  # RY = Y2, done
        a.label(ut); mov16(a, 0x18, 0x0A); a.jmp(nx)
        # --- down
        a.label("lf_down")
        od = L("od")
        a.movrr0(0x1E, 0x63); a.movrr(0x57, 0x1E); a.an(0x57, 1); a.jmp(od, cc="NZ", neg=True)
        cmp16(a, 0x02, 0x12); a.jmp(nx, cc="C")                        # onplat and T20 < Y1
        a.label(od)
        cmp16(a, 0x18, 0x08); a.jmp(nx, cc="C", neg=True)              # RY >= bot
        cmp16(a, 0x16, 0x02); a.jmp(nx, cc="C")                        # Y2 < top
        a.cal("lf_found")
        ub = L("ub")
        cmp16(a, 0x08, 0x16); a.jmp(ub, cc="C")                        # bot < Y2 -> RY = bot
        mov16(a, 0x18, 0x16); a.rtn()
        a.label(ub); mov16(a, 0x18, 0x08)
        a.label(nx)
        a.sb(0x5E, 1); a.jmp("lf_lp", cc="NZ")
        a.rtn()
        # found: rx = qx + sign(lx - qx)
        a.label("lf_found")
        a.ld0(0x1C, 1); mov16(a, 0x1A, 0x10); mov16(a, 0x20, 0x04)     # (that ladder's step-off height)
        lt_, eq = L("lt"), L("eq")
        cmp16(a, 0x00, 0x10); a.jmp(lt_, cc="C")                       # lx < qx
        cmp16(a, 0x10, 0x00); a.jmp(eq, cc="C", neg=True)              # lx == qx
        add16i(a, 0x1A, 1); a.rtn()
        a.label(lt_); add16i(a, 0x1A, 0xFFFF); a.rtn()
        a.label(eq); a.rtn()

    # ---------------- helpers
    def setY_from(src):                     # Y = src pair, then normalise ty
        mov16(a, 0x28, src); a.cal("norm")
    a.label("norm")                         # f = Y - Y0; step Y0 by 20 until 0 <= f < 20
    a.label("nm_lp")
    mov16(a, 0x24, 0x28); sub16(a, 0x24, 0x2A)                         # f (16-bit)
    ng, ge = L("ng"), L("ge")
    test8(a, 0x25, 0x80); a.jmp(ng, cc="NZ")
    a.movrr(0x57, 0x25); a.an(0x57, 0xFF); a.jmp(ge, cc="NZ")
    a.movrr(0x57, 0x24); a.sb(0x57, 20); a.jmp(ge, cc="C", neg=True)
    mov8(a, 0x2C, 0x24); a.rtn()
    a.label(ge); add16i(a, 0x2A, 20); add16i(a, 0x36, 1); a.jmp("nm_lp")
    a.label(ng); add16i(a, 0x2A, 0x10000 - 20); add16i(a, 0x36, 0xFFFF); a.jmp("nm_lp")

    def qx_is_x_plus(src8):                 # qx = tx + signed byte
        sext(a, 0x24, src8); mov16(a, 0x10, 0x26); add16(a, 0x10, 0x24)
    def y_plus(dst, d):                     # dst = Y + d (constant)
        mov16(a, dst, 0x28); add16i(a, dst, d & 0xFFFF)
    def y_minus_tv(dst):                    # dst = Y - tv
        sext(a, 0x24, 0x2D); mov16(a, dst, 0x28); sub16(a, dst, 0x24)
    def setb(reg, v): a.ld(reg, v)          # bank1 flag
    def face_from_xvel():
        fl = L("fl"); a.ld0(0x30, 0); test8(a, 0x2E, 0x80); a.jmp(fl, cc="NZ", neg=True); a.ld0(0x30, 1); a.label(fl)

    # ---------------- start_climbing (state, tclimb from ymove) and the climbing label (+ animate)
    a.label("sclimb")
    a.ld0(0x2F, CLIMB); a.ld(TCLIMB, 0)
    sc1 = L("sc1")
    test8(a, 0x35); a.jmp(sc1, cc="NZ", neg=True)
    a.ld(TCLIMB, 1); test8(a, 0x35, 0x80); a.jmp(sc1, cc="NZ", neg=True); a.ld(TCLIMB, 2)
    a.label(sc1); a.rtn()
    a.label("clab")
    a.cal("sclimb")
    a.movrr0(0x1D, TCLIMB); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp("cl_ret", cc="NZ", neg=True)
    a.sb(ANIM, 0xE2)
    a.label("cl_ret"); a.rtn()

    # ---------------- standing
    a.label("standing")
    qx_is_x_plus(0x34); mov16(a, 0x12, 0x28); y_plus(0x16, 20); a.cal("pfind")
    off, onp = L("off"), L("on")
    test8(a, 0x23); a.jmp(off, cc="NZ", neg=True)
    test8(a, 0x2C); a.jmp(onp, cc="NZ", neg=True)
    a.label(off)
    mov16(a, 0x26, 0x10); mov8(a, 0x2E, 0x34)
    a.ld0(0x2D, 0); jj = L("jj")
    a.movrr(0x57, 0x35); a.an(0x57, 0xFF); a.jmp(jj, cc="NZ", neg=True)
    a.movrr(0x57, 0x35); a.an(0x57, 0x80); a.jmp(jj, cc="NZ"); a.ld0(0x2D, T.JUMP)
    a.label(jj); a.ld0(0x2F, FALL); a.rtn()
    a.label(onp)
    wk = L("wk")
    test8(a, 0x35); a.jmp(wk, cc="NZ", neg=True)
    mov16(a, 0x12, 0x28)
    ud, us = L("ud"), L("us")
    test8(a, 0x35, 0x80); a.jmp(ud, cc="NZ"); y_plus(0x16, -20); a.jmp(us)
    a.label(ud); y_plus(0x16, 20)
    a.label(us)
    setb(0x63, 1); setb(0x64, 1); a.cal("lfind")
    nl_ = L("nl")
    test8(a, 0x1C); a.jmp(nl_, cc="NZ", neg=True)
    mov16(a, 0x26, 0x1A); setY_from(0x18); a.jmp("sclimb")
    a.label(nl_)
    test8(a, 0x35, 0x80); a.jmp(wk, cc="NZ")
    mov16(a, 0x26, 0x10); mov8(a, 0x2E, 0x34); a.ld0(0x2D, T.JUMP); a.ld0(0x2F, FALL); a.rtn()
    a.label(wk)
    mov16(a, 0x26, 0x10)
    if yo:                                                              # doyoyo: start the yoyo
        a.ldw(0, yo["YO"] + 7); a.ldm(0x08, 0x08, ireg=0, bank1=False)
        test8(a, 0x08); a.jmp(yo["start_yoyo"], cc="NZ")
    st_, fr = L("st"), L("fr")
    test8(a, 0x34); a.jmp(st_, cc="NZ", neg=True)
    a.ld0(0x30, 0); test8(a, 0x34, 0x80); a.jmp(fr, cc="NZ", neg=True); a.ld0(0x30, 1)
    a.label(fr); a.ld0(0x2F, WALK); a.sb(ANIM, 0xE2); a.rtn()          # anim += 30
    a.label(st_); a.ld0(0x2F, STAND); a.rtn()

    # ---------------- falling
    a.label("falling")
    qx_is_x_plus(0x2E); mov16(a, 0x26, 0x10)
    c1, c2 = L("c1"), L("c2")
    ld16(a, 0x24, 12); cmp16(a, 0x26, 0x24); a.jmp(c1, cc="C", neg=True); ld16(a, 0x26, 12)
    a.label(c1)
    hdr(a, H_XMAX, 0x24, 0x25); cmp16(a, 0x24, 0x26); a.jmp(c2, cc="C", neg=True); mov16(a, 0x26, 0x24)
    a.label(c2)
    mov16(a, 0x10, 0x26)
    a.movrr(0x67, 0x2D)                                                # tv_prev
    ng_ = L("ng")
    a.movrr(0x57, 0x2D); a.xr(0x57, (256 - T.TERMINAL) & 0xFF); a.jmp(ng_, cc="NZ", neg=True)
    a.movrr(0x57, 0x2D); a.sb(0x57, 1); a.movrr0(0x2D, 0x57)
    a.label(ng_)
    gr = L("gr")
    test8(a, 0x35); a.jmp(gr, cc="NZ", neg=True)
    a.movrr(0x57, 0x2D); a.sb(0x57, 0xE7); a.an(0x57, 0x80); a.jmp(gr, cc="NZ")   # tv + 25 < 0
    mov16(a, 0x12, 0x28); y_minus_tv(0x16); setb(0x63, 0); setb(0x64, 1); a.cal("lfind")
    test8(a, 0x1C); a.jmp(gr, cc="NZ", neg=True)
    mov16(a, 0x26, 0x1A); setY_from(0x18); a.ld0(0x2E, 0); a.ld0(0x2D, 0); a.ld0(0x33, 1)
    a.jmp("sclimb")
    a.label(gr)
    y_minus_tv(0x16)
    to2 = L("to2")
    test8(a, 0x2D, 0x80); a.jmp(to2, cc="NZ", neg=True)
    mov16(a, 0x12, 0x28); a.cal("pfind")
    test8(a, 0x23); a.jmp(to2, cc="NZ", neg=True)
    # a bouncy platform throws him back up from its top: tv = 2 - (tv before gravity)
    nbo = L("nbo"); test8(a, 0x22); a.jmp(nbo, cc="NZ", neg=True)
    setY_from(0x20); a.movrr0(0x1D, 0x67); a.ld(0x57, 2); a.subrr(0x57, 0x1D); a.movrr0(0x2D, 0x57)
    a.jmp("bottom")
    a.label(nbo)
    # land
    a.movrr(0x57, 0x2D); a.sb(0x57, 0xE0); a.movrr0(0x24, 0x57)       # tv + 32
    a.ld0(0x2E, 0); a.ld0(0x2D, 0); a.ld0(0x32, 1); a.ld0(0x2F, STAND)
    lv_ = L("lv")
    a.movrr(0x57, 0x24); a.an(0x57, 0xFF); a.jmp("dies_b", cc="NZ", neg=True)
    a.movrr(0x57, 0x24); a.an(0x57, 0x80); a.jmp("bottom", cc="NZ", neg=True)
    a.label("dies_b"); a.ld0(0x31, 1); a.jmp("bottom")
    a.label(to2)
    setY_from(0x16)
    a.label("bottom")
    hdr(a, H_H20, 0x24, 0x25); cmp16(a, 0x28, 0x24); a.jmp("bt_ok", cc="C")
    hdr(a, H_HM1, 0x24, 0x25); setY_from(0x24); a.ld0(0x2E, 0); a.ld0(0x31, 1)
    a.label("bt_ok"); a.rtn()

    # ---------------- climbing
    a.label("climbing")
    a.ld0(0x2E, 0); a.ld0(0x2D, 0); mov16(a, 0x10, 0x26); setb(0x63, 0); setb(0x64, 0)
    def moved():                            # carry-free: Z set if not moved (found and RY != Y)
        nm = L("nm"); a.ld0(0x1D, 0)
        test8(a, 0x1C); a.jmp(nm, cc="NZ", neg=True)
        cmp16(a, 0x18, 0x28); a.jmp(L("x") if False else nm + "y", cc="C")
        cmp16(a, 0x28, 0x18); a.jmp(nm + "y", cc="C"); a.jmp(nm)
        a.label(nm + "y"); a.ld0(0x1D, 1)
        a.label(nm)
    def step_off(done_label):               # if xmove and Y >= TJ20 of ladder in buffer: fall
        so = L("so")
        test8(a, 0x34); a.jmp(so, cc="NZ", neg=True)
        cmp16(a, 0x28, 0x20); a.jmp(so, cc="C")
        mov8(a, 0x2E, 0x34); a.ld0(0x2D, 0); a.ld0(0x2F, FALL); face_from_xvel(); a.rtn()
        a.label(so)
    up_, dn_ = L("cu"), L("cd")
    test8(a, 0x35); a.jmp("cl_still", cc="NZ", neg=True)
    test8(a, 0x35, 0x80); a.jmp(dn_, cc="NZ")
    # up
    mov16(a, 0x12, 0x28); y_plus(0x16, -20); a.cal("lfind"); moved()
    un = L("un")
    test8(a, 0x1D); a.jmp(un, cc="NZ", neg=True)
    mov16(a, 0x26, 0x1A); setY_from(0x18); step_off(None); a.jmp("clab")
    a.label(un)
    y_plus(0x12, -20); y_plus(0x16, 40); a.cal("pfind"); a.ld0(0x32, 1)
    test8(a, 0x23); a.jmp("clab", cc="NZ", neg=True)
    ld16(a, 0x24, 0x10000 - 20); mov16(a, 0x16, 0x28); add16(a, 0x16, 0x24); setY_from(0x16)
    a.ld0(0x2D, 0); a.ld0(0x2F, FALL); face_from_xvel(); a.rtn()
    # still
    a.label("cl_still")
    mov16(a, 0x12, 0x28); y_plus(0x16, 40); a.cal("lfind"); moved()
    sn = L("sn")
    test8(a, 0x1D); a.jmp(sn, cc="NZ", neg=True)
    mov16(a, 0x26, 0x1A); step_off(None); a.jmp("clab")
    a.label(sn)
    test8(a, 0x34); a.jmp("clab", cc="NZ", neg=True)
    mov8(a, 0x2E, 0x34); a.ld0(0x2D, 0); a.ld0(0x2F, FALL); face_from_xvel(); a.rtn()
    # down
    a.label(dn_)
    mov16(a, 0x12, 0x28); y_plus(0x16, 20); a.cal("pfind")
    dl = L("dl")
    test8(a, 0x23); a.jmp(dl, cc="NZ", neg=True)
    a.ld0(0x32, 1); a.ld0(0x2F, STAND); a.ld0(0x30, 0); a.rtn()
    a.label(dl)
    mov16(a, 0x12, 0x28); y_plus(0x16, 20); a.cal("lfind"); moved()
    dno = L("dno")
    test8(a, 0x1D); a.jmp(dno, cc="NZ", neg=True)
    mov16(a, 0x26, 0x1A); setY_from(0x18); step_off(None); a.jmp("clab")
    a.label(dno)
    a.ld0(0x2E, 0); y_plus(0x16, 20); setY_from(0x16); a.ld0(0x32, 1)
    a.ld0(0x2D, (256 - 20) & 0xFF); a.ld0(0x2F, FALL); a.ld0(0x30, 0); a.rtn()

    # ---------------- tick: keys in bank0 $1E (bit0 left, 1 right, 2 up, 3 down)
    a.label("tick")
    test8(a, 0x31); a.jmp("tk_rt", cc="NZ")
    a.movrr0(0x1D, WON); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp("tk_live", cc="NZ", neg=True)
    a.label("tk_rt"); a.rtn()
    a.label("tk_live")
    def key(bit): a.movrr(0x57, 0x1E); a.an(0x57, bit)
    # ud debounce
    ul, ud2 = L("ul"), L("ud")
    test8(a, 0x32); a.jmp(ul, cc="NZ", neg=True)
    a.ld0(0x35, 0); key(0x0C); a.jmp(ud2, cc="NZ"); a.ld0(0x32, 0); a.jmp(ud2)
    a.label(ul)
    a.ld(0x56, 0); a.ld(0x58, 0)
    nu, nd = L("nu"), L("nd")
    key(0x04); a.jmp(nu, cc="NZ", neg=True); a.ld(0x56, 1)
    a.label(nu)
    key(0x08); a.jmp(nd, cc="NZ", neg=True); a.ld(0x58, 1)
    a.label(nd)
    a.movrr0(0x1D, 0x58); a.subrr(0x56, 0x1D); a.movrr0(0x35, 0x56)
    a.label(ud2)
    ll, lr2 = L("ll"), L("lr")
    test8(a, 0x33); a.jmp(ll, cc="NZ", neg=True)
    a.ld0(0x34, 0); key(0x03); a.jmp(lr2, cc="NZ"); a.ld0(0x33, 0); a.jmp(lr2)
    a.label(ll)
    a.ld(0x56, 0); a.ld(0x58, 0)
    nr_, nl2 = L("nr"), L("nl")
    key(0x02); a.jmp(nr_, cc="NZ", neg=True); a.ld(0x56, 1)
    a.label(nr_)
    key(0x01); a.jmp(nl2, cc="NZ", neg=True); a.ld(0x58, 1)
    a.label(nl2)
    a.movrr0(0x1D, 0x58); a.subrr(0x56, 0x1D); a.movrr0(0x34, 0x56)
    a.label(lr2)
    if yo: a.cal(yo["yo_keys"])
    a.movrr(0x66, 0x2F)
    f_, c_ = L("tf"), L("tc")
    a.movrr(0x57, 0x2F); a.xr(0x57, FALL); a.jmp(f_, cc="NZ"); a.cal("falling"); a.jmp("tk_rd")
    a.label(f_)
    a.movrr(0x57, 0x2F); a.xr(0x57, CLIMB); a.jmp(c_, cc="NZ"); a.cal("climbing"); a.jmp("tk_rd")
    a.label(c_); a.cal(yo["yo_disp"] if yo else "standing")
    a.label("tk_rd")
    # landing rounding: was falling, f != 0
    a.movrr0(0x1D, 0x66); a.movrr(0x57, 0x1D); a.xr(0x57, FALL); a.jmp("tk_ret", cc="NZ")
    test8(a, 0x2C); a.jmp("tk_ret", cc="NZ", neg=True)
    sr = L("sr")
    a.movrr(0x57, 0x2F); a.xr(0x57, STAND); a.jmp(sr, cc="NZ")
    mov16(a, 0x24, 0x2A); add16i(a, 0x24, 20, k=0x0E); setY_from(0x24); a.jmp("tk_ret")
    a.label(sr)
    a.movrr(0x57, 0x2F); a.xr(0x57, CLIMB); a.jmp("tk_ret", cc="NZ")
    rup, rdn = L("ru"), L("rd")
    a.movrr(0x57, 0x2C); a.sb(0x57, 11); a.jmp(rup, cc="C", neg=True)       # f > 10
    a.movrr(0x57, 0x2C); a.xr(0x57, 10); a.jmp(rdn, cc="NZ")
    test8(a, 0x36, 0x01); a.jmp(rdn, cc="NZ", neg=True)                       # f == 10, ty odd
    a.label(rup); mov16(a, 0x24, 0x2A); add16i(a, 0x24, 20, k=0x0E); setY_from(0x24); a.jmp("tk_ret")
    a.label(rdn); setY_from(0x2A)
    a.label("tk_ret")
    if IMGC is None: a.rtn()
    else:                                   # IMGC = the address of collide_all (other code block)
        if hazards is not None: a.cal(hazards)         # balloons and daggers (even if he just died)
        test8(a, 0x31); a.jmp("tk_rt", cc="NZ"); a.jmp(IMGC)


def emit_timg(a):
    """Trogg's image index (TROGG_IMGS order) -> bank 1 IMGI."""
    a.label("timg")
    wk, cl, done = L("ti_w"), L("ti_c"), L("ti_d")
    a.movrr(0x57, 0x2F); a.xr(0x57, WALK); a.jmp(wk, cc="NZ", neg=True)
    a.movrr(0x57, 0x2F); a.xr(0x57, CLIMB); a.jmp(cl, cc="NZ", neg=True)
    yy = L("ti_y"); a.movrr(0x57, 0x2F); a.sb(0x57, T.YOYO_OUT); a.jmp(yy, cc="C", neg=True)
    a.movrr(IMGI, 0x30); a.rtn()                                       # stand: sr / sl
    a.label(yy); a.movrr(IMGI, 0x30); a.sb(IMGI, (256 - 15) & 0xFF); a.rtn()   # yoyo: yr / yl
    a.label(wk)                                                         # 2 + 4*face + anim>>6
    a.movrr0(0x1D, ANIM); a.movrr(0x57, 0x1D)
    for _ in range(6): a.clc(); a.rod(0x57)
    a.sb(0x57, 0xFE); a.movrr0(0x1D, 0x57); a.movrr(IMGI, 0x1D)
    nf = L("nf"); test8(a, 0x30); a.jmp(nf, cc="NZ", neg=True); a.sb(IMGI, 0xFC)
    a.label(nf); a.rtn()
    a.label(cl)
    a.movrr0(0x1D, TCLIMB); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(done, cc="NZ")
    a.ld(IMGI, 10); a.rtn()
    a.label(done)                                                       # 11 + 2*(tclimb-1) + anim>>7
    a.movrr0(0x1D, ANIM); a.movrr(0x57, 0x1D); a.clc(); a.rou(0x57); a.ld(0x57, 0); a.rou(0x57)
    a.movrr0(0x1D, TCLIMB); a.movrr(0x56, 0x1D); a.sb(0x56, 1); a.movrr0(0x1D, 0x56); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)
    a.sb(0x57, (256 - 11) & 0xFF); a.movrr0(0x1D, 0x57); a.movrr(IMGI, 0x1D); a.rtn()


def emit_collide(a, IMGC, restore_one="restore_one"):
    """Port of check_collisions/hit_test/collide for the static objects (gems, keys, bulbs,
    static meanies). Object count and keys from the level header."""
    a.label("collide_all")
    hdr(a, H_NOBJ, 0x1E); a.ad(0x1E, 12)                               # the level's objects + 12 movers
    a.movrr(0x6B, 0x1E)                                                 # n (bank 1)
    a.label("co_start")
    a.cal("timg")
    a.cal("co_trec")
    a.movrr0(0x1E, 0x6B); a.movrr(0x65, 0x1E); a.ld(0x63, OBJ_RAM & 0xFF); a.ld(0x64, OBJ_RAM >> 8)
    a.label("co_lp")
    a.movrr0(0x39, 0x63); a.movrr0(0x1D, 0x64); a.movrr(0x79, 0x1D)
    mov16(a, 0x1A, 0x0C); add16i(a, 0x1A, 0x10000 - 64, k=0x18)         # window start: tl - 64
    # fast scan, IY streaming: skip dead entries and those outside l - tl in [-64, 63]
    sk, cand = L("cs"), L("cc")
    a.label("co_scan")
    a.ldm(0x10, 0x17, ireg=1, bank1=False)                              # l, t, img, kind, alive
    test8(a, 0x16); a.jmp(sk, cc="NZ", neg=True)
    mov16(a, 0x18, 0x10); sub16(a, 0x18, 0x1A)
    test8(a, 0x19); a.jmp(sk, cc="NZ")
    test8(a, 0x18, 0x80); a.jmp(cand, cc="NZ", neg=True)
    a.label(sk); a.sb(0x65, 1); a.jmp("co_scan", cc="NZ"); a.rtn()
    a.label(cand)                                                       # entry pointer = IY - 8
    a.movrr0(0x1D, 0x79); a.movrr(0x64, 0x1D)
    a.movrr(0x57, 0x39); a.sb(0x57, 8); nb = L("cb"); a.jmp(nb, cc="C", neg=True); a.sb(0x64, 1)
    a.label(nb); a.movrr0(0x1D, 0x57); a.movrr(0x63, 0x1D)
    a.movrr(0x67, 0x15)                                                 # kind -> bank1 $67
    nx = "co_nx"
    def rng(dst, src, base):        # dst pair = src - base; carry-free range check [-64, 63] else next
        mov16(a, dst, src); sub16(a, dst, base)
        p, ok = L("rp"), L("rk")
        test8(a, dst + 1); a.jmp(p, cc="NZ", neg=True)
        a.movrr(0x57, dst + 1); a.xr(0x57, 0xFF); a.jmp(nx, cc="NZ")
        a.movrr(0x57, dst); a.sb(0x57, 0xC0); a.jmp(nx, cc="C"); a.jmp(ok)
        a.label(p); a.movrr(0x57, dst); a.sb(0x57, 64); a.jmp(nx, cc="C", neg=True)
        a.label(ok)
    rng(0x18, 0x10, 0x0C)                                               # dx -> $18
    rng(0x1A, 0x12, 0x0E)                                               # dy -> $1A
    # biased dx, dy (bank0 $1C, $1D... use $19, $1B: high bytes no longer needed)
    a.movrr(0x57, 0x18); a.xr(0x57, 0x80); a.movrr0(0x1F, 0x57)         # dxb -> $1F
    a.movrr(0x57, 0x1A); a.xr(0x57, 0x80); a.movrr0(0x17, 0x57)         # dyb -> $17
    # object image record -> $20..$24 (h bx0 bx1 by0 by1), spans -> $0A  ($26.. is Trogg's state)
    a.movrr(0x57, 0x14); a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x20, 0x24, ireg=0, bank1=False)
    a.movrr(0x57, 0x14); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.sb(0x57, 0x40)  # $C0 + img/4
    a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x0A, 0x0B, ireg=0, bank1=False)
    def le_biased(o_reg, t_reg, bias):  # need (o + bias) <= (t | $80), else next
        a.movrr(0x57, o_reg); a.addrr(0x57, bias); a.movrr0(0x1D, 0x57)
        a.movrr(0x56, t_reg); a.xr(0x56, 0x80); a.subrr(0x56, 0x1D); a.jmp(nx, cc="C")
    def ge_biased(o_reg, t_reg, bias):  # need (o + bias) >= (t | $80)
        a.movrr(0x56, t_reg); a.xr(0x56, 0x80); a.movrr0(0x1D, 0x56)
        a.movrr(0x57, o_reg); a.addrr(0x57, bias); a.subrr(0x57, 0x1D); a.jmp(nx, cc="C")
    le_biased(0x21, 0x02, 0x1F); ge_biased(0x22, 0x01, 0x1F)           # x boxes
    le_biased(0x23, 0x04, 0x17); ge_biased(0x24, 0x03, 0x17)           # y boxes
    # rows: rs = max(0, dy); e = dy + oh; re = min(th, e)
    a.ld0(0x1C, 0); rp = L("rp")
    test8(a, 0x1A, 0x80); a.jmp(rp, cc="NZ"); mov8(a, 0x1C, 0x1A)
    a.label(rp)                                                         # rs in $1C
    a.movrr(0x57, 0x1A); a.addrr(0x57, 0x20); a.an(0x57, 0xFF)          # e
    a.movrr0(0x1D, 0x57); test8(a, 0x1D, 0x80); a.jmp(nx, cc="NZ")
    rk = L("rk")
    a.movrr(0x57, 0x1D); a.subrr(0x57, 0x00); a.jmp(rk, cc="C"); mov8(a, 0x1D, 0x00)
    a.label(rk)                                                         # re in $1D
    a.movrr(0x57, 0x1D); a.subrr(0x57, 0x1C); a.jmp(nx, cc="C"); a.jmp(nx, cc="NZ", neg=True)
    a.movrr(0x5E, 0x1D); a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D)      # rows
    # I0 = trogg spans + 2*rs ; IZ = object spans + 2*(rs - dy)
    mov8(a, 0x24, 0x1C); a.ld0(0x25, 0); mov16(a, 0x14, 0x08); add16(a, 0x14, 0x24); add16(a, 0x14, 0x24)
    a.movrr(0x57, 0x14); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x15)
    mov8(a, 0x24, 0x1C); a.ld0(0x25, 0); sub16(a, 0x24, 0x1A)          # rs - dy (16-bit: dy sign-extended in $1A..)
    mov16(a, 0x14, 0x0A); add16(a, 0x14, 0x24); add16(a, 0x14, 0x24)
    a.movrr(0x57, 0x14); a.movrr0(0x3A, 0x57); a.movrr(0x7A, 0x15)     # IZ = object spans (LDM reads at IZ)
    a.label("co_row")
    a.ldm(0x5A, 0x5B, ireg=0, bank1=True)                              # trogg l, r
    # IZ is pre-increment for stores, post-increment for LDM? read 2 bytes at IZ+1..: use IZ via st order
    a.ldm(0x5C, 0x5D, ireg=2, bank1=True)                              # object l, r
    sk = L("sk")
    a.movrr0(0x1D, 0x5A); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x5C); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x5C); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1F); a.movrr0(0x1D, 0x57)   # ol + dxb
    a.movrr0(0x1E, 0x5B); a.movrr(0x56, 0x1E); a.xr(0x56, 0x80); a.subrr(0x56, 0x1D); a.jmp(sk, cc="C")
    a.movrr0(0x1E, 0x5A); a.movrr(0x56, 0x1E); a.xr(0x56, 0x80); a.movrr0(0x1E, 0x56)
    a.movrr0(0x1D, 0x5D); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1F); a.subrr(0x57, 0x1E); a.jmp(sk, cc="C")
    a.jmp("co_hit")
    a.label(sk)
    a.sb(0x5E, 1); a.jmp("co_row", cc="NZ")
    a.label(nx)
    a.movrr0(0x1D, 0x63); a.movrr(0x57, 0x1D); a.sb(0x57, 0xF8); a.movrr0(0x1D, 0x57); a.movrr(0x63, 0x1D)
    nc = L("nc"); a.jmp(nc, cc="C"); a.sb(0x64, 0xFF)                  # (+8: carry -> next page)
    a.label(nc)
    a.sb(0x65, 1); a.jmp("co_lp", cc="NZ")
    a.rtn()
    # ---- a hit
    a.label("co_hit")
    nm = L("nm")
    a.movrr0(0x24, 0x67)                                                # kind
    a.movrr(0x57, 0x24); a.xr(0x57, T.MEANIE); a.jmp(nm, cc="NZ")
    nw = L("nw")
    a.movrr0(0x1D, WON); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(nx, cc="NZ")
    a.ld0(0x31, 1); a.jmp(nx)
    a.label(nm)
    # alive = 0 (record byte 6)
    a.movrr0(0x3A, 0x63); a.movrr0(0x1D, 0x64); a.movrr(0x7A, 0x1D)
    for _ in range(5): a.movrr(0x57, 0x3A); a.sb(0x57, 0xFF); a.movrr0(0x3A, 0x57)
    a.ld(0x56, 0); a.st_inc(0x56, 2)                                    # (IZ was record+5)
    ng, nk = L("ng"), L("nk")
    a.movrr(0x57, 0x24); a.xr(0x57, T.GEM); a.jmp(ng, cc="NZ"); a.sb(GEMS, 0xFF)
    a.label(ng)
    a.movrr(0x57, 0x24); a.xr(0x57, T.KEY); a.jmp(nk, cc="NZ"); a.sb(KEYS, 0xFF)
    hdr(a, H_NKEYS, 0x1E)
    a.movrr0(0x1D, KEYS); a.movrr(0x57, 0x1D); a.subrr(0x57, 0x1E); a.jmp(nk, cc="NZ"); a.ld(WON, 1)
    a.label(nk)
    # restore its background: SP = save info [sp lo, sp hi, pieces] at SAVE_TAB + 4 * index
    a.movrr0(0x1D, 0x65); a.movrr0(0x1E, 0x6B); a.movrr(0x57, 0x1E); a.subrr(0x57, 0x1D)   # index = n - remaining
    for _ in range(2): a.clc(); a.rou(0x57)
    a.movrr0(0x39, 0x57); a.ld(0x79, SAVE_TAB >> 8)
    a.ldm(0x5A, 0x5C, ireg=1, bank1=True)
    a.movrr0(0x1D, 0x5A); a.movrr(0x76, 0x1D); a.movrr0(0x1D, 0x5B); a.movrr(0x77, 0x1D)
    a.movrr0(0x1D, 0x5C); a.movrr(0x66, 0x1D)
    a.label("co_pp"); a.cal(restore_one); a.sb(0x66, 1); a.jmp("co_pp", cc="NZ")
    # restore_one clobbered the Trogg box: recompute it, and go on with the next object
    a.cal("co_box"); a.jmp(nx)
    a.label("co_box")
    a.cal("timg")
    a.label("co_trec")                  # Trogg's record -> $00.. (h bx0 bx1 by0 by1 xo yo), spans $08
    a.movrr0(0x1D, IMGI); a.movrr(0x57, 0x1D)
    for _ in range(3): a.clc(); a.rou(0x57)                             # *8
    a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    a.movrr0(0x1D, IMGI); a.movrr(0x57, 0x1D); a.clc(); a.rou(0x57); a.sb(0x57, 0x40)   # $C0 + 2i
    a.movrr0(0x38, 0x57); a.ld(0x78, IMGC >> 8); a.ldm(0x08, 0x09, ireg=0, bank1=False)
    # tl = tx - xo -> $0C ; tt = ty - yo -> $0E
    mov8(a, 0x24, 0x05); a.ld0(0x25, 0); mov16(a, 0x0C, 0x26); sub16(a, 0x0C, 0x24)
    mov8(a, 0x24, 0x06); a.ld0(0x25, 0); mov16(a, 0x0E, 0x36); sub16(a, 0x0E, 0x24)
    a.rtn()


def init_state(a, Lv=None):
    hdr(a, H_START, 0x26, 0x27); hdr(a, H_START + 2, 0x28, 0x29); mov16(a, 0x2A, 0x28); hdr(a, H_SY, 0x36, 0x37)
    for r in (0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33): a.ld0(r, 0)
    for r in (ANIM, TCLIMB, KEYS, GEMS, WON): a.ld(r, 0)


# ---------------- test harness: scripted keys (one byte a tick, from ROM), then halt
ROOT = os.path.join(HERE, "..")
def build_test(level, script, CODE=0x1800):
    Lv = T.level(level); pt, lt = tables(Lv)
    PT = 0x0100; LT = PT + len(pt); KS = (LT + len(lt) + 0xFF) & ~0xFF
    HD = KS + len(script) + 1
    hd = header(Lv, PT, LT, 0, 0, 0, 0, 96)
    a = Asm(CODE); a.pst("IE", 0)
    a.ldw(1, HD); a.ldw(2, HDR - 1); a.ld(0x5E, 32)
    a.label("hc"); a.ldm(0x56, 0x56, ireg=1, bank1=True); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("hc", cc="NZ")
    init_state(a, Lv)
    a.ldw(1, KS); a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x69, 0x1D)
    a.ld(0x6A, len(script) & 0xFF); a.ld(0x6B, (len(script) >> 8) + 1)
    a.label("loop")
    a.movrr0(0x39, 0x68); a.movrr0(0x1D, 0x69); a.movrr(0x79, 0x1D)          # IY = script
    a.ldm(0x56, 0x56, ireg=1, bank1=True); a.movrr0(0x1E, 0x56)
    a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x69, 0x1D)
    a.cal("tick")
    a.sb(0x6A, 1); a.jmp("loop", cc="NZ"); a.sb(0x6B, 1); a.jmp("loop", cc="NZ")
    a.label("halt"); a.jmp("halt")
    emit_logic(a)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-frak-logic"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for adr, blob in ((CODE, code), (PT, pt), (LT, lt), (KS, bytes(script)), (HD, hd)):
        rom1[adr:adr + len(blob)] = blob
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, len(code)


def run_test(level, script):
    import subprocess
    dst, cs = build_test(level, script)
    env = dict(os.environ, BENCH_A="1800", BENCH_B="1801", BENCH_REGS="26,27,28,29,2D,2F,31,30,36,37")
    open("/tmp/claude-0/frak/lt.txt", "w").write(f"wait 2500\npress AC\nwait {800 + len(script) * 30}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/frak/lt.txt"],
                         capture_output=True, text=True, env=env).stderr
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS"):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    tv = rd[0x2D] - 256 if rd[0x2D] >= 128 else rd[0x2D]
    return dict(x=rd[0x26] | rd[0x27] << 8, Y=rd[0x28] | rd[0x29] << 8, tv=tv, state=rd[0x2F],
                dead=rd[0x31], face=rd[0x30], ty=rd[0x36] | rd[0x37] << 8), cs


def model(level, script):
    t = T.Trogg(dict(T.level(level), objs=[]))      # (movement only: this harness has no collisions)
    for k in script: t.tick(left=k & 1, right=(k >> 1) & 1, up=(k >> 2) & 1, down=(k >> 3) & 1)
    return dict(x=t.x, Y=t.Y, tv=t.tv, state=t.state, dead=int(t.dead), face=t.face, ty=t.Y // 20)


if __name__ == "__main__":
    import random
    random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    cases = [("room_A_1", [4] * 140), ("room_A_1", [1] * 60), ("room_A_1", [2] * 50 + [6] * 3 + [2] * 40)]
    for lvl in ("room_A_1", "room_A_2", "room_B_1", "room_E_2"):
        for _ in range(3):
            sc = []
            while len(sc) < 160: sc += [random.choice([0, 1, 2, 4, 8, 5, 6, 9, 10])] * random.randint(1, 25)
            cases.append((lvl, sc[:160]))
    bad = 0
    for lvl, sc in cases:
        got, cs = run_test(lvl, sc); want = model(lvl, sc)
        ok = got == want; bad += not ok
        print(f"{lvl} {len(sc):3d} ticks: {'OK ' if ok else 'BAD'} native {got}" + ("" if ok else f"\n{'':22s}model  {want}"))
    print(f"code {cs} bytes; mismatches {bad}/{len(cases)}")

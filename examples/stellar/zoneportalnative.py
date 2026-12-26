#!/usr/bin/env python3
"""zoneportalwalk.py natively: the portal walk in place of the sector lists.

Per frame, from the camera's zone (ZOF: per map cell its zone), each zone's sides (ZSL) in order:
  - d = 2 p - 512 pos (p: the camera's x or z across the side's line); facing away (BF): d's sign against the
    side's inward sign (FLG bit 0); near (NR): |d| < NEAR;
  - facing away, not an opening with corner spans (FLG bit 2) and not an opening the camera is near: skipped;
  - the pre-projection test (not for an opening the camera is near): per vertex once a frame its column bounds
    (VCL: A = (X + 40) >> 4, B = (X - 25) >> 4; behind, or outside the 45-degree wedge: fixed values); both
    ends' A < x0 or both B >= x1: skipped;
  - an opening (FLG bit 1) to a zone not on the path (ONP), unless facing away and not near: the camera in it
    (NR, and a0 <= along <= a1): the same window; else its quad cut to the window (zonewalknative.py's OPEN);
    a window: the walk goes into the zone beyond (the frame stack PSTK), and on its return draws the side;
  - the side: zonewalknative.py's SIDE; facing away: its corners only, straight from its clean ends' vertex
    records (no clipping or edge setup); a corner's group (GDN) once a frame, a corner line (column, rows)
    already drawn this frame (LNS) not again.

    RAMPS=1 python3 examples/stellar/zoneportalnative.py          # toggles against zoneportalwalk.py, cycles
    RAMPS=1 python3 examples/stellar/zoneportalnative.py walk     # the looping walk ROM (out/rom-zoneportal)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import zonewalknative as W
import zoneportalwalk as PW
import zonestep as S
import zoneportal as ZP
import zonestepnative as Z
import zonenative as ZN
import zonescreennative as SN
import zonepolynative as B
from zonenative import N, Asm, L, mov16, add16, sub16, test8, M
from zonenative import PX, PZ, EYH
from zonepolynative import b1, set_ireg, ld_ptr, st_ptr, CODE, CODE2, POSE

# RAM
PSTK = 0x5930                                     # frame stack: depth d's entry at PSTK + 8 + 8 d (zone, list pointer,
                                                  # side, facing away, window); ONP at PSTK + $90: per zone on the path
PDP = 0x59D8                                      # depth
PCUR = 0x59E0                                     # zone, list pointer; the side's entry (8 bytes), its code, BF, NR, OPF; the
                                                  # window's x0 + 6, x1 + 9
LNN = 0x59F4                                      # corner lines drawn this frame
GDN = 0x5A8A                                      # per corner group 1 once drawn
CR = 0x5B80                                       # per grid line (pos + 32 ax) the camera's place: 1 d <= 0, 2 d >= 0, 4 near
LNS, NL = 0x5DD0, 16                              # lines drawn (column, top row, bottom row)
# ROM
PTAB = 0x9500                                     # per zone its list's address (lo +0, hi +$20); NOEND (+$40); the lists (+$60):
                                                  # per side 8 bytes, $FF after
NOEND = PTAB + 0x40                               # a record whose t is not 0 (+11)
ZOF = 0xAF00                                      # zone of map cell (i, j) at + 256 (j >> 3) + 32 (j & 7) + i
CODE7 = 0x9860                                    # the walk's code (to the kept firmware at $9FD0)
CODE8 = 0xA000                                    # its small routines (to the kept firmware at $A070)

GIDS = {}
for m_, (k_, sp_) in PW.GRP.items(): GIDS.setdefault(k_, len(GIDS))
W.PORTAL.update(on=True, BFF=PCUR + 12, GDN=GDN, LNS=LNS, LNN=LNN, NL=NL,
                gid={m_: GIDS[k_] for m_, (k_, sp_) in PW.GRP.items()}, grp={m_: sp_ for m_, (k_, sp_) in PW.GRP.items()})
assert len(GIDS) <= 96 and PW.NZ <= 17 and (PSTK & 0xFF) + 0x90 + PW.NZ <= 0x100 and (GDN & 0xFF) + len(GIDS) <= 0x100 and (LNS & 0xFF) + 3 * NL <= 0x100


def portal_tables():
    """A side's entry: the side, its line (pos + 32 ax), FM (1: facing away when d <= 0, 2: when d >= 0; 8: an opening
    with corner spans; 16: an opening), its far zone, its ends' vertex ids, its record's address."""
    (sidt, rec), = W.side_records()
    t = bytearray(0x60); t[NOEND - PTAB + 11] = 1; lists = bytearray()
    for z in range(PW.NZ):
        adr = PTAB + 0x60 + len(lists); t[z], t[0x20 + z] = adr & 0xFF, adr >> 8
        for g in PW.ZS[z]:
            ax, pos = S.SIDEP[g][:2]; assert pos + 1 < 32
            sr = rec[g] | rec[0x80 + g] << 8; o = sr - sidt
            fm = (1 if PW.INW[g] > 0 else 2) | 8 * PW.CK[g] | 16 * (g in PW.FAR)
            lists += bytes([g, pos + 32 * ax, fm, PW.FAR.get(g, 0), rec[o], rec[o + 1], sr & 0xFF, sr >> 8])
        lists.append(0xFF)
    assert len(Z.VERTS) <= 0x40 and M.NEAR == 26 and PTAB + 0x60 + len(lists) <= CODE7
    zof = bytearray(0x1A0)
    for (i, j), z in ZP.ZONE_OF.items():
        assert i < 32 and j < 13; zof[256 * (j >> 3) + 32 * (j & 7) + i] = z
    return [(PTAB, bytes(t) + bytes(lists)), (ZOF, bytes(zof))]


def emit_pwalk(a, q):
    def ld8(r, adr): a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)
    def st8(r, adr): a.ldw(0, adr - 1); a.stm(r, r, ireg=0, bank1=True)
    def onp(z, v=None):                          # bank-1 $57 <- ONP[bank-1 z]; or ONP[z] <- v (immediate)
        a.movrr0(0x38, z); a.ld(0x78, PSTK >> 8)
        if v is None: a.ld_io(0x1C, 0, (PSTK & 0xFF) + 0x90); a.movrr(0x57, 0x1C); a.an(0x57, 0xFF)
        else: a.ld0(0x1C, v); a.st_io(0x1C, 0, (PSTK & 0xFF) + 0x90)
    def side_sr():                               # GSIDE, SR <- side bank-1 $46
        st8(0x46, W.GSIDE)
        b1(a, 0x40, 0x46); a.ld(0x41, W.SIDT >> 8); set_ireg(a, 0, 0x40, 0x41); a.ld_io(0x08, 0, 0); a.ld_io(0x09, 0, 0x80)
        a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); st_ptr(a, 0x40, W.SR)
    def jz(r, lab, mask=0xFF): b1(a, 0x57, r); a.an(0x57, mask); a.jmp(lab, cc="NZ", neg=True)
    def jnz(r, lab, mask=0xFF): b1(a, 0x57, r); a.an(0x57, mask); a.jmp(lab, cc="NZ")
    def vdn(v):                                  # I0 = VDN + bank-1 v
        b1(a, 0x57, v); a.sb(0x57, (-(Z.VDN & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, Z.VDN >> 8)

    # VCL: vertex bank-1 $5F (projected once a frame: VTX1) -> bank-1 $64 = A, $65 = B, its column bounds (zonestepnative.py's
    # VTX: A = B = (X + 136) >> 4 clamped; behind (255, 0); outside the wedge (0, 0) left, (255, 255) right): a side
    # with both ends' A < x0 + 6 is left of the window's columns (X < 16 x0 - 40), both B > x1 + 9 right of them.
    # Keeps $66, $67.
    a.label("VCL")
    b1(a, 0x77, 0x5F); a.cal("VTX1")
    b1(a, 0x58, 0x77); a.shl(0x58, 4); b1(a, 0x59, 0x77); a.shr(0x59, 4); a.sb(0x59, (-(Z.VREC >> 8)) & 0xFF); a.sb(0x58, 0xFF)
    set_ireg(a, 0, 0x58, 0x59); a.ld_io(0x1C, 0, 13); a.ld_io(0x1D, 0, 14); a.movrr(0x64, 0x1C); a.movrr(0x65, 0x1D); a.rtn()

    a_ = a; a = q
    # PENT: zone bank-1 $44 on the path, its list; PBND: the window's x0 + 6, x1 + 9
    a.label("PENT")
    st8(0x44, PCUR); onp(0x44, 1)
    a.movrr0(0x38, 0x44); a.ld(0x78, PTAB >> 8); a.ld_io(0x1C, 0, 0); a.ld_io(0x1D, 0, 0x20)
    a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D); st_ptr(a, 0x40, PCUR + 1)
    a.label("PBND")
    ld_ptr(a, 0x44, W.CW); set_ireg(a, 0, 0x44, 0x45); a.ldm(0x46, 0x47, ireg=0, bank1=True)
    a.sb(0x46, (-6) & 0xFF); a.sb(0x47, (-9) & 0xFF); a.ldw(0, PCUR + 14); a.stm(0x46, 0x47, ireg=0, bank1=True); a.rtn()
    a = a_

    a.label("WALK")
    a.ldm_fill(0x48, 0x4F, 0)
    a.ldw(2, GDN - 1)
    for _ in range((len(GIDS) + 7) // 8): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, PSTK + 0x90 - 1)
    for _ in range(3): a.stm(0x48, 0x4F, ireg=2)                                  # ONP; PDP = 0
    st8(0x48, PDP); st8(0x48, LNN)
    # CR: per grid line the camera's place across it
    k = (M.NEAR - 1) // 2
    for ax, P in ((0, PX), (1, PZ)):
        base = CR + 32 * ax
        a.ldm_fill(0x48, 0x4F, 1); a.ldw(2, base - 1)
        for _ in range(4): a.stm(0x48, 0x4F, ireg=2)
        lp, dn = L("cr"), L("cd")
        a.movrr(0x50, P + 1); a.ldw(2, base - 1)
        a.label(lp); a.an(0x50, 0xFF); a.jmp(dn, cc="NZ", neg=True); a.st_imm(2, 2); a.sb(0x50, 1); a.jmp(lp)
        a.label(dn)
        a.movrr(0x57, P + 1); a.sb(0x57, (-(base & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, base >> 8)
        s1, s2, s3 = L("s1"), L("s2"), L("s3")
        a.ld(0x51, 2); a.movrr(0x57, P); a.sb(0x57, k + 1); a.jmp(s1, cc="C", neg=True); a.ld(0x51, 6)
        a.label(s1); a.movrr(0x57, P); a.an(0x57, 0xFF); a.jmp(s2, cc="NZ"); a.ld(0x51, 7)
        a.label(s2); a.movrr0(0x1C, 0x51); a.st_io(0x1C, 0, 0)
        a.ld(0x51, 1); a.movrr(0x57, P); a.sb(0x57, 256 - k); a.jmp(s3, cc="C"); a.ld(0x51, 5)
        a.label(s3); a.movrr0(0x1C, 0x51); a.st_io(0x1C, 0, 1)
    # the camera's zone
    a.movrr(0x40, PZ + 1); b1(a, 0x41, 0x40); a.shr(0x41, 3); a.sb(0x41, (-(ZOF >> 8)) & 0xFF)
    a.an(0x40, 7); a.shl(0x40, 5); a.orrr(0x40, PX + 1)
    set_ireg(a, 0, 0x40, 0x41); a.ld_io(0x1C, 0, 0); a.movrr(0x44, 0x1C)
    a.ld(0x40, W.ARENA & 0xFF); a.ld(0x41, W.ARENA >> 8); st_ptr(a, 0x40, W.CW)
    a.cal("PENT")

    a.label("PV_g")                                                                 # the zone's next side
    ld_ptr(a, 0x40, PCUR + 1); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x48, 0x48, ireg=1, bank1=True)
    b1(a, 0x57, 0x48); a.xr(0x57, 0xFF); a.jmp("PV_p", cc="NZ", neg=True)
    a.ldm(0x49, 0x4F, ireg=1, bank1=True); a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, PCUR + 1)
    a.label("PH_d")
    a.movrr0(0x38, 0x49); a.ld(0x78, CR >> 8); a.ld_io(0x1C, 0, CR & 0xFF); a.movrr(0x50, 0x1C)    # code
    b1(a, 0x51, 0x50); a.movrr0(0x1C, 0x4A); a.andrr(0x51, 0x1C); a.an(0x51, 3)                    # BF
    b1(a, 0x52, 0x50); a.an(0x52, 4)                                                               # NR
    o0 = L("op"); a.ld(0x53, 0); jz(0x4A, o0, 16); onp(0x4B); a.jmp(o0, cc="NZ"); a.ld(0x53, 1)    # OPF
    a.label(o0)
    # facing away, not an opening with corner spans, not an opening the camera is near: nothing
    kp = L("kp")
    jz(0x51, kp); jnz(0x4A, kp, 8); jz(0x53, "PV_g"); jz(0x52, "PV_g")
    a.label(kp)
    a.ldw(0, PCUR + 2); a.stm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x50, 0x53, ireg=0, bank1=True)
    st8(0x48, W.GSIDE); st_ptr(a, 0x4E, W.SR)
    # the pre-projection test (not for an opening the camera is near)
    a.label("PH_t")
    pk, rt = L("pk"), L("rt")
    b1(a, 0x57, 0x53); a.movrr0(0x1C, 0x52); a.andrr(0x57, 0x1C); a.jmp(pk, cc="NZ")
    b1(a, 0x5F, 0x4C); a.cal("VCL"); b1(a, 0x66, 0x64); b1(a, 0x67, 0x65)
    ld8(0x5F, PCUR + 8); a.cal("VCL")
    a.ldw(0, PCUR + 15); a.ldm(0x5C, 0x5D, ireg=0, bank1=True)                    # x0 + 6, x1 + 9
    for r in (0x66, 0x64): b1(a, 0x57, r); a.movrr0(0x1C, 0x5C); a.subrr(0x57, 0x1C); a.jmp(rt, cc="C", neg=True)
    a.jmp("PV_g")                                                                   # both A < x0 + 6
    a.label(rt)
    for r in (0x67, 0x65): b1(a, 0x57, 0x5D); a.movrr0(0x1C, r); a.subrr(0x57, 0x1C); a.jmp(pk + "r", cc="C", neg=True)
    a.jmp("PV_g")                                                                   # both B > x1 + 9
    a.label(pk + "r")
    a.ldw(1, PCUR + 3); a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.ldm(0x50, 0x53, ireg=1, bank1=True)
    a.label(pk); a.label("PH_o")
    # the opening: not when facing away and not near
    jz(0x53, "PV_s")
    gq = L("gq"); jz(0x51, gq); jz(0x52, "PV_s")
    a.label(gq)
    # the camera in it (near, and a0 <= along <= a1): the same window
    i0 = L("in"); jz(0x52, i0)
    set_ireg(a, 1, 0x4E, 0x4F); a.adw(1, 2); a.ldm(0x10, 0x16, ireg=1, bank1=False)
    cz, cm = L("pz"), L("pm")
    test8(a, 0x10); a.jmp(cz, cc="NZ"); mov16(a, 0x0A, PZ); a.jmp(cm)
    a.label(cz); mov16(a, 0x0A, PX)
    a.label(cm)
    mov16(a, 0x0C, 0x0A); sub16(a, 0x0C, 0x13); test8(a, 0x0D, 0x80); a.jmp(i0, cc="NZ")
    mov16(a, 0x0C, 0x15); sub16(a, 0x0C, 0x0A); test8(a, 0x0D, 0x80); a.jmp(i0, cc="NZ")
    a.jmp("PV_in")
    a.label(i0)
    a.cal("SPROJC"); a.an(0x72, 0xFF); a.jmp("PV_s", cc="NZ", neg=True)
    a.ldw(0, Z.CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.an(0x57, 0xFF); a.jmp("PV_s", cc="NZ", neg=True)
    ld_ptr(a, 0x44, W.CW); set_ireg(a, 0, 0x44, 0x45); a.ldm(0x46, 0x47, ireg=0, bank1=True)       # the window's x0, x1
    a.ldw(0, Z.CAB + 7); a.ldm(0x44, 0x45, ireg=0, bank1=True)                                     # the side's n, start
    a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x45); a.subrr(0x57, 0x1C); a.jmp("PV_s", cc="C", neg=True)  # start >= x1
    b1(a, 0x57, 0x45); a.movrr0(0x1C, 0x44); a.addrr(0x57, 0x1C); a.movrr0(0x1C, 0x57)
    b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp("PV_s", cc="C", neg=True)                        # start + n <= x0
    def rd_sr(r0, off):
        ld_ptr(a, 0x40, W.SR); a.ld0(0x00, off); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); set_ireg(a, 1, 0x40, 0x41)
        a.ldm(r0, r0, ireg=1, bank1=True)
    rd_sr(0x64, 9); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDS0")
    rd_sr(0x64, 10); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDS1")
    a.cal("OPEN"); a.an(0x72, 0xFF); a.jmp("PV_s", cc="NZ", neg=True)
    a.cal("PPUSH"); ld_ptr(a, 0x40, W.NW); st_ptr(a, 0x40, W.CW); a.jmp("PV_z")
    a.label("PV_in"); a.cal("PPUSH")
    a.label("PV_z"); ld8(0x44, PCUR + 6); a.cal("PENT"); a.jmp("PV_g")
    # the zone's sides done: off the path; back to the parent's side
    a.label("PV_p")
    ld8(0x44, PCUR); onp(0x44, 0)
    ld8(0x50, PDP); a.an(0x50, 0xFF); a.jmp("PV_d", cc="NZ", neg=True); a.sb(0x50, 1); st8(0x50, PDP)
    b1(a, 0x57, 0x50); a.shl(0x57, 3); a.sb(0x57, (-8 - (PSTK & 0xFF)) & 0xFF); a.movrr0(0x39, 0x57); a.ld(0x79, PSTK >> 8)
    a.ldm(0x58, 0x5F, ireg=1, bank1=True)
    a.ldw(2, PCUR - 1); a.stm(0x58, 0x5A, ireg=2, bank1=True); st8(0x5B, PCUR + 3); st8(0x5C, PCUR + 12); st_ptr(a, 0x5D, W.CW)
    b1(a, 0x46, 0x5B); side_sr(); a.cal("PBND")
    a.label("PV_s")                                                                 # the side
    sd = L("sd"); ld8(0x57, PCUR + 12); a.an(0x57, 0xFF); a.jmp(sd, cc="NZ", neg=True)
    # facing away: its corners only, at its clean ends (their vertex records; else a record that is no end)
    ld_ptr(a, 0x40, W.SR); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x70, 0x71, ireg=1, bank1=True)
    for v in (0x70, 0x71): b1(a, 0x5F, v); a.cal("VTX1")
    for v, rp in ((0x70, 0x68), (0x71, 0x6A)):
        cn = L("cn")
        b1(a, rp, v); a.shl(rp, 4); b1(a, rp + 1, v); a.shr(rp + 1, 4); a.sb(rp + 1, (-(Z.VREC >> 8)) & 0xFF); a.sb(rp, 0xFF)
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x1C, 0, 4); test8(a, 0x1C); a.jmp(cn, cc="NZ")
        a.ld(rp, NOEND & 0xFF); a.ld(rp + 1, NOEND >> 8)
        a.label(cn)
    a.ld(0x73, 0); a.cal("SD_c"); a.jmp("PV_g")
    a.label(sd); a.cal("SIDE"); a.jmp("PV_g")
    a.label("PV_d"); a.rtn()
    # PPUSH: zone, list pointer, side, BF, window to the stack
    a.label("PPUSH")
    ld8(0x50, PDP); b1(a, 0x57, 0x50); a.shl(0x57, 3); a.sb(0x57, (-7 - (PSTK & 0xFF)) & 0xFF); a.movrr0(0x3A, 0x57); a.ld(0x7A, PSTK >> 8)
    a.sb(0x50, 0xFF); st8(0x50, PDP)
    a.ldw(1, PCUR); a.ldm(0x58, 0x5B, ireg=1, bank1=True); ld8(0x5C, PCUR + 12); ld_ptr(a, 0x5D, W.CW)
    a.stm(0x58, 0x5F, ireg=2, bank1=True); a.rtn()


def assemble(a, extra=()):
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a); Z.emit_clip(a)
    f = Asm(W.CODE6); W.emit_walk(a, o=f)
    p = Asm(CODE7); q = Asm(CODE8); emit_pwalk(p, q)
    b = Asm(CODE2); B.emit_subs(b)
    d = Asm(W.CODE4); Z.emit_edge(d, stream=False); e = Asm(W.CODE5); Z.emit_eside(e); W.emit_sprojc(e)
    c = Asm(W.CODE3); SN.emit_arith(c)
    xs = (b, c, d, e, f, p, q)
    for x in xs: a.labels.update(x.labels)
    for x in xs: x.labels.update(a.labels)
    code, code2, code3, code4, code5, code6, code7, code8 = [x.assemble() for x in (a,) + xs]
    assert CODE8 + len(code8) <= 0xA070, hex(CODE8 + len(code8))
    assert W.CODE6 + len(code6) <= W.TCR, hex(W.CODE6 + len(code6))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE7 + len(code7) <= 0x9FD0, hex(CODE7 + len(code7))
    assert W.CODE4 + len(code4) <= 0xBA00 and W.CODE5 + len(code5) <= W.SIDT, (hex(W.CODE4 + len(code4)), hex(W.CODE5 + len(code5)))
    return ([(CODE, code), (CODE2, code2), (W.CODE3, code3), (W.CODE4, code4), (W.CODE5, code5), (W.CODE6, code6), (CODE7, code7), (CODE8, code8),
             (SN.QSQ, SN.qsq_bytes())] + ZN.rom_tables(a.labels) + Z.vtables() + W.tog_tables() + W.cache_tables()
            + W.side_records() + portal_tables()), len(code7)


def build(pose, name="rom-zoneportalv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    Z.emit_vsetup(a); W.emit_frame_start(a); a.cal("WALK")
    a.label("B"); a.jmp("B")
    blobs, n7 = assemble(a)
    return ZN.make_rom(blobs + [(POSE, ZN.pose_bytes([pose]))], name), a.labels, n7


WDAT, WPP = 0x9200, 0x5A70                        # ROM (the walk ROM): per pose its 8 bytes; RAM: the next pose's entry


def build_walk(n=80, name="rom-zoneportal"):
    """The whole walk, n poses round and round, drawn to the LCD."""
    poses = [M.pose(i / n) for i in range(n)]
    tab = ZN.pose_bytes(poses); end = WDAT + len(tab)
    assert end <= PTAB
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8); st_ptr(a, 0x60, WPP)
    a.label("A")
    ld_ptr(a, 0x60, WPP); set_ireg(a, 1, 0x60, 0x61); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); w = L("ww")
    b1(a, 0x57, 0x60); a.xr(0x57, end & 0xFF); a.jmp(w, cc="NZ"); b1(a, 0x57, 0x61); a.xr(0x57, end >> 8); a.jmp(w, cc="NZ")
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8)
    a.label(w); st_ptr(a, 0x60, WPP)
    Z.emit_vsetup(a); W.emit_frame_start(a); a.cal("WALK"); a.label("FW"); SN.emit_finish(a)
    a.label("FD"); a.jmp("A")
    a.label("B"); a.jmp("B")
    blobs, _ = assemble(a)
    return ZN.make_rom(blobs + [(WDAT, tab)], name), a.labels, poses


def want(pose):
    PW.render_dyn(*pose, S.sectors())
    return PW.render_dyn.__globals__["LAST_TOG"][:64]


def test(ts):
    ok = True; tot = []
    for t in ts:
        pose = M.pose(t)
        dst, lab, n7 = build(pose)
        cyc, d = N.run(dst, lab, ram=(ZN.BM << 8, 0x800))
        got, w = W.bitmap(d), want(pose)
        bad = int((got != w).sum()); ok &= bad == 0; tot.append(cyc)
        print(f"pose {t}: {cyc} cycles, {bad} toggle bits differ" + (f" (first at row, column {tuple(np.argwhere(got != w)[0])})" if bad else ""))
    print(f"toggles exact: {ok}; mean {sum(tot) / len(tot):.0f}, worst {max(tot)} cycles; walk code {n7} bytes")


def test_walk():
    from PIL import Image
    dst, lab, poses = build_walk()
    lab = dict(lab, B=lab["FD"])
    shot = "/tmp/claude-0/zpw.pgm"
    cyc, _ = N.run(dst, lab, shot=shot, script="wait 2500\npress AC\nwait 1200\n")
    img = np.array(Image.open(shot).convert("L"))
    if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
    SEC = S.sectors(); d = [int(((img < 128) != PW.render_dyn(*p, SEC)).sum()) for p in poses]
    print(f"frame 0: {cyc} cycles; the LCD shows pose {int(np.argmin(d))} of the loop, {min(d)} pixels differ")


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk(); sys.exit()
if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])

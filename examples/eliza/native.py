#!/usr/bin/env python3
"""ELIZA on the fx-7000G: Weizenbaum's 1966 DOCTOR, native NM-320 code from external ROM.

The engine is rom.py's byte-level model, routine for routine, on the same tables and RAM arrays:
tokenize (dictionary lookup by an 8-bit hash), the keyword scan and keystack, the '0'-matching
with choice points, reassembly, the MEMORY queue with the SLIP mid-square hash, and the four
no-match messages. The terminal is a 24 x 10 grid of 3 x 5 characters (4 x 6 cells).

    python3 examples/eliza/native.py      tests the engine against the model, builds out/rom-eliza
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import rom as R
from rom import (BUCKLO, BUCKHI, NOMSG, MEMTAB, CONST, GREET, WRD, OUTW, KS, CS, CE, PPI, PST, PK,
                 LINE, RESP, WBUF, CTR, MEMQ, NMEM, FB, GRID, VARS)

CODE = 0x8000
TESTL = 0x3800                      # test lines: n, chars ..., 0
LOG = 0x5500                        # test log of responses: n, chars ...
NLEN, LIMIT, MHEAD, MCOUNT = VARS, VARS + 1, VARS + 2, VARS + 3


def emit_tokenize(a):
    """LINE (NLEN chars) -> WRD[0 .. $13/2). Unknown words get RAM entries in WBUF.
    Out: bank 0 $13 = 2 x word count. Clobbers $10-$1C, $50-$5C, I0, IY, IZ."""
    a.label("tok")
    a.ld0(0x10, 0); a.ld0(0x13, 0)
    a.ld(0x5C, (WBUF - 1) & 0xFF); a.ld0(0x1C, (WBUF - 1) >> 8)       # WB - 1, crossed
    a.ldw(0, NLEN); a.ldm(0x60, 0x60, ireg=0)                          # n (bank 1)
    a.label("tloop")
    a.tsbm0(0x10, 0x60, 1); a.jmp("tdone", cc="C", neg=True)          # i >= n: done
    a.ld(0x78, LINE >> 8); a.movrr(0x52, 0x10); a.movrr0(0x38, 0x52)
    a.ldm(0x50, 0x50, ireg=0)                                          # c
    a.tsbm_i(0x50, 0x50, 32); a.jmp("tsp", cc="NZ")
    a.ad(0x10, 1); a.jmp("tloop")
    a.label("tsp")
    a.movrr0(0x15, 0x50); a.movrr(0x51, 0x15); a.ld(0x53, 1)           # h = c, L = 1
    a.tsbm_i(0x50, 0x50, 44); a.jmp("tword", cc="NZ", neg=True)
    a.tsbm_i(0x50, 0x50, 46); a.jmp("tword", cc="NZ", neg=True)
    a.movrr0(0x18, 0x60); a.movrr(0x54, 0x18); a.subrr(0x54, 0x10); a.sb(0x54, 1)   # chars left
    a.label("tscan")
    a.sb(0x54, 0); a.jmp("tword", cc="NZ", neg=True)
    a.ldm(0x50, 0x50, ireg=0)
    for k in (32, 44, 46): a.tsbm_i(0x50, 0x50, k); a.jmp("tword", cc="NZ", neg=True)
    a.biu(0x51); a.movrr0(0x15, 0x50); a.addrr(0x51, 0x15)            # h = 2h + c
    a.sb(0x53, 0xFF); a.sb(0x54, 1); a.jmp("tscan")
    a.label("tword")                                                   # LINE[i : i + L], hash h
    a.movrr0(0x16, 0x51)
    a.ldw(1, BUCKLO); a.ld_ro(0x52, 0x16, 1)
    a.ld(0x79, BUCKHI >> 8); a.ld_ro(0x79, 0x16, 1); a.movrr0(0x39, 0x52)   # IY = bucket
    a.ldm(0x54, 0x54, ireg=1)                                          # entries
    a.label("tcand")
    a.sb(0x54, 0); a.jmp("tnew", cc="NZ", neg=True)
    a.sb(0x54, 1)
    a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ldm(0x78, 0x78, ireg=1)  # I0 = candidate
    a.movrr(0x5E, 0x38); a.movrr0(0x1E, 0x78)                          # P (crossed)
    a.ld_io(0x1B, 0, 2); a.tsbm(0x53, 0x1B, 1); a.jmp("tcand", cc="NZ")   # length
    a.adw(0, 3)
    a.ld(0x7A, LINE >> 8); a.movrr(0x52, 0x10); a.movrr0(0x3A, 0x52)
    a.movrr(0x57, 0x1B)
    a.label("tcmp")
    a.ldm(0x50, 0x50, ireg=0); a.ldm(0x18, 0x18, ireg=2, bank1=False)
    a.tsbm(0x50, 0x18, 1); a.jmp("tcand", cc="NZ")
    a.sb(0x57, 1); a.jmp("tcmp", cc="NZ")
    a.jmp("tstore")
    a.label("tnew")                                                    # a RAM entry: 0, 0, L, chars
    a.movrr0(0x3A, 0x5C); a.movrr(0x7A, 0x1C)
    a.adw(2, 1); a.movrr(0x5E, 0x3A); a.movrr0(0x1E, 0x7A); a.sbw(2, 1)
    a.ld(0x52, 0); a.st_inc(0x52, 2); a.st_inc(0x52, 2); a.st_inc(0x53, 2)
    a.ld(0x78, LINE >> 8); a.movrr(0x52, 0x10); a.movrr0(0x38, 0x52)
    a.movrr0(0x19, 0x53); a.movrr(0x57, 0x19)
    a.label("tcpy")
    a.ldm(0x50, 0x50, ireg=0); a.st_inc(0x50, 2)
    a.sb(0x57, 1); a.jmp("tcpy", cc="NZ")
    a.movrr(0x5C, 0x3A); a.movrr0(0x1C, 0x7A)
    a.label("tstore")                                                  # WRD[cnt] = P
    a.ld(0x7A, (WRD - 1) >> 8); a.movrr(0x52, 0x13); a.movrr0(0x3A, 0x52)
    a.st_inc(0x5E, 2); a.movrr(0x5D, 0x1E); a.st_inc(0x5D, 2)
    a.ad(0x13, 2)
    a.movrr0(0x14, 0x53); a.movrr(0x52, 0x10); a.addrr(0x52, 0x14); a.movrr0(0x10, 0x52)
    a.jmp("tloop")
    a.label("tdone"); a.rtn()



def st_at(a, base, off0, val1, tmp=0x6F):
    """byte at base + bank-0 off0 = bank-1 val1 (IZ pre-increments: point it one below)."""
    b = base - 1
    a.ld(0x7A, b >> 8); a.movrr(tmp, off0)
    if b & 0xFF: a.sb(tmp, (256 - (b & 0xFF)) & 0xFF)
    a.movrr0(0x3A, tmp); a.st_inc(val1, 2)


def emit_match(a):
    """Match decomposition D (I0 = D; D also in bank 1 $66, bank 0 $26) against WRD[WS .. WE)
    (bank 0 $20, $21; offsets 2i). Out: bank 0 $2F = 1 on a match, components in CS/CE.
    Clobbers $22-$2F, $60-$6F, I0 (restored), IY, IZ."""
    a.label("match")
    a.ld0(0x22, 0); a.movrr(0x6F, 0x20); a.movrr0(0x23, 0x6F); a.ld0(0x24, 0)
    a.movrr(0x63, 0x21)                                                # WE (bank 1)
    a.label("mloop")
    a.ld_ro(0x60, 0x22, 0)                                             # item
    a.sb(0x60, 0xFF); a.jmp("mend", cc="NZ", neg=True)
    a.sb(0x60, 1); a.jmp("mzero", cc="NZ", neg=True)
    a.bit_i(0x60, 0x80); a.jmp("mnum", cc="NZ")
    a.tsbm0(0x23, 0x63, 1); a.jmp("mback", cc="C", neg=True)           # no word left
    a.ldw(1, WRD); a.ldm_ro(0x5B, 0x23, 2, ireg=1)                     # w
    a.movrr(0x6F, 0x22); a.sb(0x6F, 0xFF); a.movrr0(0x25, 0x6F)
    a.ldm_ro(0x6D, 0x25, 2, ireg=0)                                    # q
    a.movrr0(0x2B, 0x6D); a.movrr0(0x2C, 0x6E)
    a.bit_i(0x60, 0x01); a.jmp("mgrp", cc="NZ", neg=True)
    a.tsbm(0x5B, 0x2B, 2); a.jmp("mok", cc="NZ", neg=True); a.jmp("mback")
    a.label("mgrp")
    a.movrr0(0x38, 0x6D); a.movrr(0x78, 0x2C)
    a.ldm(0x61, 0x61, ireg=0)
    a.label("mgl")
    a.sb(0x61, 0); a.jmp("mgno", cc="NZ", neg=True); a.sb(0x61, 1)
    a.ldm(0x2B, 0x2C, ireg=0, bank1=False)
    a.tsbm(0x5B, 0x2B, 2); a.jmp("mgl", cc="NZ")
    a.movrr0(0x38, 0x66); a.movrr(0x78, 0x26); a.jmp("mok")
    a.label("mgno"); a.movrr0(0x38, 0x66); a.movrr(0x78, 0x26); a.jmp("mback")
    a.label("mok")                                                     # one word
    a.movrr(0x6E, 0x23); st_at(a, CS, 0x22, 0x6E)
    a.ad(0x23, 2); a.movrr(0x6E, 0x23); st_at(a, CE, 0x22, 0x6E)
    a.ad(0x22, 3); a.jmp("mloop")
    a.label("mnum")                                                    # exactly n words
    a.movrr0(0x25, 0x60); a.movrr(0x61, 0x25); a.addrr(0x61, 0x25); a.addrr(0x61, 0x23)
    a.tsbm(0x61, 0x21, 1); a.jmp("mnok", cc="C"); a.jmp("mnok", cc="NZ", neg=True); a.jmp("mback")
    a.label("mnok")
    a.movrr(0x6E, 0x23); st_at(a, CS, 0x22, 0x6E)
    a.movrr0(0x23, 0x61); st_at(a, CE, 0x22, 0x61)
    a.ad(0x22, 1); a.jmp("mloop")
    a.label("mzero")                                                   # '0': a choice point
    a.movrr(0x6E, 0x22); st_at(a, PPI, 0x24, 0x6E)
    a.movrr(0x6E, 0x23); st_at(a, PST, 0x24, 0x6E)
    a.ld(0x6E, 0); st_at(a, PK, 0x24, 0x6E)
    a.ad(0x24, 1)
    a.movrr(0x6E, 0x23); st_at(a, CS, 0x22, 0x6E); st_at(a, CE, 0x22, 0x6E)
    a.ad(0x22, 1); a.jmp("mloop")
    a.label("mend")
    a.tsbm0(0x23, 0x63, 1); a.jmp("mback", cc="NZ")
    a.ld0(0x2F, 1); a.rtn()
    a.label("mback")
    a.movrr(0x61, 0x24); a.sb(0x61, 0); a.jmp("mfail", cc="NZ", neg=True)
    a.sb(0x61, 1); a.movrr0(0x25, 0x61)                                # c
    a.ldw(1, PK); a.ld_ro(0x62, 0x25, 1); a.sb(0x62, 0xFE)             # k + 2
    a.ldw(1, PST); a.ld_ro(0x6C, 0x25, 1)                              # start
    a.movrr0(0x2C, 0x6C); a.movrr(0x6D, 0x2C); a.movrr0(0x2D, 0x62); a.addrr(0x6D, 0x2D)   # end
    a.movrr0(0x2B, 0x6D); a.tsbm0(0x2B, 0x63, 1)
    a.jmp("mbok", cc="C"); a.jmp("mbok", cc="NZ", neg=True)
    a.movrr0(0x24, 0x61); a.jmp("mback")                               # past WE: drop it
    a.label("mbok")
    st_at(a, PK, 0x25, 0x62)
    a.ldw(1, PPI); a.ld_ro(0x6E, 0x25, 1); a.movrr0(0x22, 0x6E)
    st_at(a, CS, 0x22, 0x6C); st_at(a, CE, 0x22, 0x6D)
    a.movrr0(0x23, 0x6D); a.ad(0x22, 1); a.jmp("mloop")
    a.label("mfail"); a.ld0(0x2F, 0); a.rtn()


def emit_reassemble(a):
    """Items at I0 -> OUTW; bank 0 $27 = 2 x count. Clobbers $25, $27, $2A, $60-$62, $68, $69, I0, IY, IZ."""
    a.label("reasm")
    a.ld0(0x27, 0); a.ldw(2, OUTW - 1)
    a.label("rl")
    a.ldm(0x60, 0x60, ireg=0)
    a.sb(0x60, 0xFF); a.jmp("rdone", cc="NZ", neg=True); a.sb(0x60, 1)
    a.bit_i(0x60, 0x80); a.jmp("rcomp", cc="NZ")
    a.ldm(0x68, 0x69, ireg=0); a.st_inc(0x68, 2); a.st_inc(0x69, 2); a.ad(0x27, 2); a.jmp("rl")
    a.label("rcomp")
    a.sb(0x60, 1); a.movrr0(0x25, 0x60)
    a.ldw(1, CS); a.ld_ro(0x61, 0x25, 1); a.ldw(1, CE); a.ld_ro(0x62, 0x25, 1)
    a.movrr0(0x2A, 0x61); a.ldw(1, WRD)
    a.label("rcl")
    a.tsbm0(0x2A, 0x62, 1); a.jmp("rl", cc="C", neg=True)
    a.ldm_ro(0x6A, 0x2A, 2, ireg=1); a.st_inc(0x6A, 2); a.st_inc(0x6B, 2)
    a.ad(0x27, 2); a.ad(0x2A, 2); a.jmp("rcl")
    a.label("rdone"); a.rtn()


def emit_outtext(a):
    """OUTW[0 .. $27) -> n, chars at IZ + 1 (IZ = the n byte - 1 on entry), joined by spaces.
    Clobbers $16, $29, $2A, $2B, $56, $60-$65, $68, $69, I0, IY, IZ."""
    a.label("otext")
    a.movrr(0x56, 0x3A); a.movrr0(0x16, 0x7A); a.adw(2, 1)
    a.ld(0x65, 0); a.ld0(0x2A, 0); a.movrr(0x62, 0x27)
    a.label("ol")
    a.tsbm0(0x2A, 0x62, 1); a.jmp("odone", cc="C", neg=True)
    a.ldw(1, OUTW); a.ldm_ro(0x6A, 0x2A, 2, ireg=1)
    a.movrr0(0x38, 0x6A); a.movrr0(0x29, 0x6B); a.movrr(0x78, 0x29)
    a.movrr(0x61, 0x2A); a.sb(0x61, 0); a.jmp("onosp", cc="NZ", neg=True)
    a.ld(0x61, 32); a.st_inc(0x61, 2); a.sb(0x65, 0xFF)
    a.label("onosp")
    a.ld_io(0x2B, 0, 2); a.adw(0, 3); a.movrr(0x64, 0x2B); a.addrr(0x65, 0x2B)
    a.label("oc")
    a.sb(0x64, 0); a.jmp("ocd", cc="NZ", neg=True)
    a.ldm(0x60, 0x60, ireg=0); a.st_inc(0x60, 2); a.sb(0x64, 1); a.jmp("oc")
    a.label("ocd"); a.ad(0x2A, 2); a.jmp("ol")
    a.label("odone")
    a.movrr0(0x3A, 0x56); a.movrr(0x7A, 0x16); a.st_inc(0x65, 2)      # n at the slot
    a.rtn()


BCDT = 0x3700                        # ASCII -> 6-bit BCD (Hollerith), 128 bytes


def bcd_table():
    import eliza as E
    out = bytearray(128)
    for c in range(128):
        k = E.BCD.find(chr(c)) if c else -1
        out[c] = k if k >= 0 else c & 0x3F
    return bytes(out)


def emit_bcdhash(a):
    """The SLIP hash of word I0 (2 bits, of its last 6-character chunk), as 4h in bank 1 $44.
    Clobbers $00-$07, $40-$4F, $28, $29, $60, $61, I0."""
    a.label("bhash")
    a.ld_io(0x28, 0, 2); a.movrr(0x60, 0x28); a.ld(0x61, 0)           # n; s = 6 (n - 1) // 6
    a.sb(0x60, 1)
    a.label("bh6")
    a.sb(0x60, 6); a.jmp("bh6d", cc="C"); a.sb(0x61, 0xFA); a.jmp("bh6")
    a.label("bh6d")
    a.adw(0, 3); a.movrr0(0x29, 0x61)
    a.label("bhs"); a.movrr(0x60, 0x29); a.sb(0x60, 0); a.jmp("bhs0", cc="NZ", neg=True)
    a.adw(0, 1); a.sb(0x60, 1); a.movrr0(0x29, 0x60); a.jmp("bhs")
    a.label("bhs0")                                                    # I0 at the chunk
    a.movrr(0x60, 0x28); a.movrr0(0x28, 0x61); a.subrr(0x60, 0x28)     # chars in the chunk
    for r in range(0x48, 0x4D): a.ld(r, 0)
    for k in range(6):
        for _ in range(6): a.byu(0x47); a.roum(0x48, 0x4C)
        lab = f"bhp{k}"
        a.ld(0x61, 32)
        a.sb(0x60, 0); a.jmp(lab, cc="NZ", neg=True)
        a.ldm(0x61, 0x61, ireg=0); a.sb(0x60, 1)
        a.label(lab)
        a.movrr0(0x28, 0x61); a.ld(0x79, BCDT >> 8); a.ld0(0x39, BCDT & 0xFF); a.ld_ro(0x61, 0x28, 1)
        a.movrr0(0x28, 0x61); a.orrr(0x48, 0x28)
    a.an(0x4C, 0x07)
    for r in range(5): a.movrr0(r, 0x48 + r)
    for r in range(0x40, 0x45): a.ld(r, 0)
    a.ld(0x4F, 40)
    a.label("bhm")
    a.byu(0x47); a.roum(0x40, 0x44)
    a.byu(0x47); a.roum(0x48, 0x4C)
    a.jmp("bhn", cc="C", neg=True); a.addm(0x40, 0x00, 5)
    a.label("bhn"); a.sb(0x4F, 1); a.jmp("bhm", cc="NZ")
    a.an(0x44, 0x0C); a.rtn()


def emit_transform(a):
    """First matching decomposition of the rule at IY. Out: bank 0 $2F = 1 if one matched; then
    D in $66/$26 and the chosen reassembly in bank 1 $6C, $6D (counter advanced).
    Clobbers $17-$1D, $57-$5D, and what match does."""
    a.label("xform")
    a.ld_io(0x19, 1, 6); a.adw(1, 7)
    a.label("xl")
    a.movrr(0x5A, 0x19); a.sb(0x5A, 0); a.jmp("xno", cc="NZ", neg=True)
    a.sb(0x5A, 1); a.movrr0(0x19, 0x5A)
    a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ldm(0x78, 0x78, ireg=1)   # I0 = transform
    a.movrr(0x58, 0x39); a.movrr0(0x18, 0x79)                          # IY saved
    a.movrr(0x57, 0x38); a.movrr0(0x17, 0x78)                          # transform saved
    a.ldm(0x66, 0x66, ireg=0); a.ldm(0x26, 0x26, ireg=0, bank1=False)
    a.movrr0(0x38, 0x66); a.movrr(0x78, 0x26)
    a.cal("match")
    a.movrr0(0x39, 0x58); a.movrr(0x79, 0x18)
    a.movrr(0x5A, 0x2F); a.sb(0x5A, 0); a.jmp("xl", cc="NZ", neg=True)
    a.movrr0(0x38, 0x57); a.movrr(0x78, 0x17)
    a.ld_io(0x1D, 0, 2); a.ld_io(0x1C, 0, 3)                           # count, counter index
    a.ldw(1, CTR); a.ld_ro(0x5D, 0x1C, 1)                              # k
    a.movrr0(0x1B, 0x5D); a.movrr(0x5B, 0x1B); a.addrr(0x5B, 0x1B); a.sb(0x5B, 0xFC)
    a.movrr0(0x14, 0x5B); a.ldm_ro(0x6C, 0x14, 2, ireg=0)              # reassembly pointer
    a.sb(0x5D, 0xFF); a.tsbm(0x5D, 0x1D, 1); a.jmp("xk", cc="NZ"); a.ld(0x5D, 0)
    a.label("xk"); st_at(a, CTR, 0x1C, 0x5D)
    a.ld0(0x2F, 1); a.rtn()
    a.label("xno"); a.ld0(0x2F, 0); a.rtn()


def emit_response(a):
    """LINE, NLEN -> RESP (n, chars). Keystack offsets KH, KT in bank 0 $30, $31; TOP in $32."""
    KH, KT, TOP, I = 0x30, 0x31, 0x32, 0x33

    def kpush_front(src1):                                             # KS[--KH] = (src1, src1 + 1)
        a.movrr(0x70, KH); a.sb(0x70, 2); a.movrr0(KH, 0x70)
        a.movrr0(0x3A, 0x70); a.ld(0x7A, (KS - 1) >> 8); a.st_inc(src1, 2); a.st_inc(src1 + 1, 2)

    def kempty(lab):                                                   # jump to lab if KH == KT
        a.movrr(0x70, KT); a.tsbm0(KH, 0x70, 1); a.jmp(lab, cc="NZ", neg=True)

    a.label("resp")
    a.cal("tok")
    a.ld0(0x20, 0); a.movrr(0x6F, 0x13); a.movrr0(0x21, 0x6F)
    a.ldw(0, LIMIT); a.ldm(0x50, 0x50, ireg=0)                         # LIMIT = LIMIT % 4 + 1
    a.sb(0x50, 0xFF); a.sb(0x50, 5); a.jmp("lim", cc="NZ"); a.ld(0x50, 1); a.jmp("lim2")
    a.label("lim"); a.sb(0x50, 0xFB)
    a.label("lim2"); a.ldw(2, LIMIT - 1); a.st_inc(0x50, 2)
    a.ld0(KH, 128); a.ld0(KT, 128); a.ld0(TOP, 0); a.movrr(0x6F, 0x20); a.movrr0(I, 0x6F)
    a.label("sl")                                                      # the keyword scan
    a.movrr(0x73, 0x21); a.tsbm0(I, 0x73, 1); a.jmp("sdone", cc="C", neg=True)
    a.ldw(1, WRD); a.ldm_ro(0x6B, I, 2, ireg=1)
    for k in (2, 3, 4):
        a.ldw(0, CONST + 2 * k); a.ldm(0x2B, 0x2C, ireg=0, bank1=False)
        a.tsbm(0x6B, 0x2B, 2); a.jmp("sdel", cc="NZ", neg=True)
    a.movrr0(0x38, 0x6B); a.movrr0(0x29, 0x6C); a.movrr(0x78, 0x29)
    a.ldm(0x6D, 0x6E, ireg=0)                                          # rule
    a.tsbm_i(0x6D, 0x6E, 0); a.jmp("snext", cc="NZ", neg=True)
    a.movrr0(0x38, 0x6D); a.movrr0(0x29, 0x6E); a.movrr(0x78, 0x29)
    a.ldm(0x60, 0x63, ireg=0)                                          # subst, precedence, has-transformation
    a.sb(0x63, 0); a.jmp("ssub", cc="NZ", neg=True)
    a.tsbm(0x62, TOP, 1); a.jmp("sback", cc="C"); a.jmp("sback", cc="NZ", neg=True)
    kpush_front(0x6B); a.movrr0(TOP, 0x62); a.jmp("ssub")
    a.label("sback")
    a.movrr(0x70, KT); a.movrr0(0x3A, 0x70); a.ld(0x7A, (KS - 1) >> 8)
    a.st_inc(0x6B, 2); a.st_inc(0x6C, 2); a.ad(KT, 2)
    a.label("ssub")
    a.tsbm_i(0x60, 0x61, 0); a.jmp("snext", cc="NZ", neg=True)
    a.movrr(0x70, I); a.movrr0(0x3A, 0x70); a.ld(0x7A, (WRD - 1) >> 8)
    a.st_inc(0x60, 2); a.st_inc(0x61, 2)
    a.label("snext"); a.ad(I, 2); a.jmp("sl")
    a.label("sdel")                                                    # . , BUT
    a.movrr(0x70, KT); a.tsbm0(KH, 0x70, 1); a.jmp("sdel2", cc="NZ")
    a.ad(I, 2); a.movrr(0x6F, I); a.movrr0(0x20, 0x6F); a.jmp("sl")
    a.label("sdel2"); a.movrr(0x6F, I); a.movrr0(0x21, 0x6F)
    a.label("sdone")
    a.movrr(0x70, KT); a.tsbm0(KH, 0x70, 1); a.jmp("kl", cc="NZ")
    a.ldw(0, LIMIT); a.ldm(0x50, 0x52, ireg=0)                          # LIMIT, MHEAD, MCOUNT
    a.sb(0x50, 4); a.jmp("kl", cc="NZ"); a.sb(0x52, 0); a.jmp("kl", cc="NZ", neg=True)
    a.jmp("recall")
    a.label("kl")                                                      # the keystack loop
    kempty("knone")
    a.movrr(0x70, KH); a.movrr0(0x2C, 0x70)
    a.ldw(1, KS); a.ldm_ro(0x6C, 0x2C, 2, ireg=1); a.ad(KH, 2)        # key
    a.movrr0(0x14, 0x6C); a.movrr0(0x15, 0x6D)                         # key, bank 0
    a.movrr0(0x38, 0x6C); a.movrr0(0x2B, 0x6D); a.movrr(0x78, 0x2B)
    a.ldm(0x52, 0x53, ireg=0)                                          # rule, bank 1 $52, $53
    a.movrr0(0x1E, 0x52); a.movrr0(0x1F, 0x53)                         # rule, bank 0
    a.tsbm_i(0x52, 0x53, 0); a.jmp("nomatch", cc="NZ", neg=True)
    a.ldw(0, CONST); a.ldm(0x54, 0x55, ireg=0)                         # MEMORY's keyword
    a.tsbm(0x54, 0x14, 2); a.jmp("kx", cc="NZ")
    a.movrr(0x70, 0x21); a.tsbm0(0x20, 0x70, 1); a.jmp("kx", cc="C", neg=True)
    a.movrr(0x6F, 0x21); a.sb(0x6F, 2); a.movrr0(0x2C, 0x6F)           # the last word
    a.ldw(1, WRD); a.ldm_ro(0x6C, 0x2C, 2, ireg=1)
    a.movrr0(0x38, 0x6C); a.movrr0(0x29, 0x6D); a.movrr(0x78, 0x29)
    a.cal("bhash")
    a.movrr0(0x2C, 0x44); a.ldw(1, MEMTAB); a.ldm_ro(0x64, 0x2C, 2, ireg=1)   # D lo, hi
    a.movrr0(0x2D, 0x64); a.movrr(0x66, 0x2D); a.movrr0(0x26, 0x65)
    a.movrr(0x6F, 0x2C); a.sb(0x6F, 0xFE); a.movrr0(0x2C, 0x6F)
    a.ldm_ro(0x6C, 0x2C, 2, ireg=1)                                    # reassembly
    a.movrr0(0x1A, 0x6C); a.movrr0(0x1B, 0x6D)
    a.movrr0(0x38, 0x66); a.movrr(0x78, 0x26)
    a.cal("match")
    a.movrr(0x6F, 0x2F); a.sb(0x6F, 0); a.jmp("kx", cc="NZ", neg=True)
    a.movrr(0x6F, 0x1A); a.movrr0(0x38, 0x6F); a.movrr(0x78, 0x1B); a.adw(0, 1)
    a.cal("reasm")
    a.ldw(0, MHEAD); a.ldm(0x51, 0x52, ireg=0)                         # MHEAD, MCOUNT
    a.movrr0(0x2C, 0x52); a.movrr(0x6F, 0x2C); a.sb(0x6F, NMEM); a.jmp("kx", cc="NZ", neg=True)
    a.addrr(0x51, 0x2C); a.an(0x51, 7)                                 # slot
    a.ld(0x6F, (MEMQ - 1) >> 8); a.movrr0(0x2C, 0x51)
    a.label("ksl"); a.movrr(0x6E, 0x2C); a.sb(0x6E, 2); a.jmp("kslx", cc="C")   # 128 per slot
    a.movrr0(0x2C, 0x6E); a.sb(0x6F, 0xFF); a.jmp("ksl")
    a.label("kslx"); a.movrr(0x6E, 0x2C); a.ld(0x6D, 0xFF)
    a.sb(0x6E, 1); a.jmp("ksl0", cc="NZ"); a.ld(0x6D, 0x7F); a.sb(0x6F, 0xFF)
    a.label("ksl0"); a.movrr0(0x3A, 0x6D); a.movrr0(0x2C, 0x6F); a.movrr(0x7A, 0x2C)
    a.cal("otext")
    a.ldw(2, MCOUNT - 1); a.sb(0x52, 0xFF); a.st_inc(0x52, 2)
    a.label("kx")                                                      # transform the key's rule
    a.movrr(0x5E, 0x1E); a.movrr0(0x39, 0x5E); a.movrr(0x79, 0x1F)
    a.cal("xform")
    a.movrr(0x6F, 0x2F); a.sb(0x6F, 0); a.jmp("kfound", cc="NZ")
    a.movrr(0x5E, 0x1E); a.movrr0(0x38, 0x5E); a.movrr(0x78, 0x1F)     # the rule's =KEY link
    a.adw(0, 4); a.ldm(0x6A, 0x6B, ireg=0)
    a.tsbm_i(0x6A, 0x6B, 0); a.jmp("nomatch", cc="NZ", neg=True)
    kpush_front(0x6A); a.jmp("kl")
    a.label("kfound")
    a.movrr0(0x38, 0x6C); a.movrr0(0x2B, 0x6D); a.movrr(0x78, 0x2B)
    a.ldm(0x60, 0x60, ireg=0)                                          # type
    a.sb(0x60, 0); a.jmp("kdo", cc="NZ", neg=True)
    a.sb(0x60, 1); a.jmp("knk", cc="NZ")
    kempty("knone"); a.jmp("kl")                                       # NEWKEY
    a.label("knk")
    a.ldm(0x6A, 0x6B, ireg=0)                                          # =KEY or PRE's key
    a.sb(0x60, 1); a.jmp("kpre", cc="NZ")
    kpush_front(0x6A); a.jmp("kl")
    a.label("kpre")
    a.movrr0(0x10, 0x6A); a.movrr0(0x11, 0x6B)
    a.cal("reasm")
    a.ld0(0x2A, 0); a.ldw(2, WRD - 1); a.ldw(1, OUTW); a.movrr(0x62, 0x27)
    a.label("kpc"); a.tsbm0(0x2A, 0x62, 1); a.jmp("kpcd", cc="C", neg=True)
    a.ldm_ro(0x6A, 0x2A, 2, ireg=1); a.st_inc(0x6A, 2); a.st_inc(0x6B, 2); a.ad(0x2A, 2); a.jmp("kpc")
    a.label("kpcd")
    a.ld0(0x20, 0); a.movrr(0x6F, 0x27); a.movrr0(0x21, 0x6F)
    a.movrr(0x6A, 0x10); a.movrr(0x6B, 0x11); kpush_front(0x6A); a.jmp("kl")
    a.label("kdo")
    a.cal("reasm")
    a.label("ksay"); a.ldw(2, RESP - 1); a.cal("otext"); a.rtn()
    a.label("knone")                                                   # NONE
    a.ldw(0, CONST + 2); a.ldm(0x39, 0x39, ireg=0, bank1=False); a.ldm(0x79, 0x79, ireg=0)
    a.cal("xform")
    a.movrr(0x6F, 0x2F); a.sb(0x6F, 0); a.jmp("nomatch", cc="NZ", neg=True)
    a.movrr0(0x38, 0x6C); a.movrr0(0x2B, 0x6D); a.movrr(0x78, 0x2B); a.adw(0, 1)
    a.jmp("kdo")
    a.label("nomatch")                                                 # NOMSG[LIMIT - 1]
    a.ldw(0, LIMIT); a.ldm(0x50, 0x50, ireg=0); a.sb(0x50, 1)
    a.ld(0x51, (NOMSG >> 8)); a.ld(0x52, NOMSG & 0xFF)
    a.label("nm"); a.sb(0x50, 0); a.jmp("nm0", cc="NZ", neg=True); a.sb(0x52, 0xE0); a.sb(0x50, 1); a.jmp("nm")
    a.label("nm0"); a.movrr0(0x38, 0x52); a.movrr0(0x2B, 0x51); a.movrr(0x78, 0x2B)
    a.jmp("copyr")
    a.label("recall")                                                  # MEMQ[MHEAD] -> RESP
    a.ldw(0, MHEAD); a.ldm(0x51, 0x52, ireg=0)
    a.movrr0(0x2C, 0x51); a.ld(0x6F, MEMQ >> 8); a.ld(0x6E, 0)
    a.movrr(0x6D, 0x2C); a.label("rcs"); a.sb(0x6D, 2); a.jmp("rcs1", cc="C"); a.sb(0x6F, 0xFF); a.jmp("rcs")
    a.label("rcs1"); a.sb(0x6D, 0xFE); a.sb(0x6D, 1); a.jmp("rcs2", cc="NZ"); a.ld(0x6E, 0x80)
    a.label("rcs2"); a.movrr0(0x38, 0x6E); a.movrr0(0x2B, 0x6F); a.movrr(0x78, 0x2B)
    a.sb(0x51, 0xFF); a.an(0x51, 7); a.sb(0x52, 1)
    a.ldw(2, MHEAD - 1); a.st_inc(0x51, 2); a.st_inc(0x52, 2)
    a.label("copyr")                                                   # n + 1 bytes at I0 -> RESP
    a.ldw(2, RESP - 1); a.ldm(0x60, 0x60, ireg=0); a.st_inc(0x60, 2)
    a.label("cpl"); a.sb(0x60, 0); a.jmp("cpd", cc="NZ", neg=True)
    a.ldm(0x61, 0x61, ireg=0); a.st_inc(0x61, 2); a.sb(0x60, 1); a.jmp("cpl")
    a.label("cpd"); a.rtn()


def emit_engine(a):
    for f in (emit_tokenize, emit_match, emit_reassemble, emit_outtext, emit_bcdhash, emit_transform, emit_response): f(a)


def make_rom(name, blobs):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


def run(dst, labels, script, ram=(0x4000, 0x2000)):
    sc = os.path.join(ROOT, "out", "eliza-test.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_RAM=f"{ram[0]:04X},{ram[1]:X}")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    line = next(l for l in err.splitlines() if l.startswith("RAM"))
    return cyc, bytes(int(x, 16) for x in line.split()[1:])


def test_tokenize(rom, lines):
    for q in lines:
        q = R.to_upper_input(q)
        a = Asm(CODE)
        a.pst("IE", 0); a.pst("IF", 0x01)
        a.ldw(2, LINE - 1)
        for c in q.encode(): a.ld(0x50, c); a.st_inc(0x50, 2)
        a.ldw(2, NLEN - 1); a.ld(0x50, len(q)); a.st_inc(0x50, 2)
        a.label("A"); a.cal("tok"); a.label("B")
        a.ldw(2, NLEN); a.movrr(0x50, 0x13); a.st_inc(0x50, 2)
        a.label("halt"); a.jmp("halt")
        emit_tokenize(a)
        code = a.assemble()
        dst = make_rom("rom-eliza-test", [(CODE, code), (0, rom.data)])
        cyc, ram = run(dst, a.labels, "wait 2500\npress AC\nwait 2000\n")
        m = R.Machine(rom); m.m[LINE: LINE + len(q)] = q.encode()
        cnt = m.tokenize(len(q))
        got = [ram[WRD - 0x4000 + 2 * i] | ram[WRD - 0x4000 + 2 * i + 1] << 8 for i in range(ram[NLEN + 1 - 0x4000] // 2)]
        want = [m.wget(WRD, i) for i in range(cnt)]
        nw = sum(3 + m.m[m.wget(WRD, i) + 2] for i in range(cnt) if m.wget(WRD, i) >= WBUF)
        wb = ram[WBUF - 0x4000: WBUF - 0x4000 + nw] == bytes(m.m[WBUF: WBUF + nw])
        print(f"  tok {q[:40]!r}: {cyc} cycles, words {'ok' if got == want else (got, want)}, WBUF {'ok' if wb else 'DIFF'}")


def emit_init(a):
    """Engine state: counters 0, LIMIT 1, no memories."""
    a.label("einit")
    a.ldw(2, CTR - 1); a.ld(0x50, 0); a.ld(0x51, 0)
    a.label("ei"); a.st_inc(0x50, 2); a.sb(0x51, 1); a.jmp("ei", cc="NZ")
    a.ldw(2, LIMIT - 1); a.ld(0x50, 1); a.st_inc(0x50, 2); a.ld(0x50, 0); a.st_inc(0x50, 2); a.st_inc(0x50, 2)
    a.rtn()


def test_responses(rom, lines, name="rom-eliza-test"):
    """Run the lines through the native engine; compare its responses with the model's."""
    lines = [R.to_upper_input(q) for q in lines]
    tl = b"".join(bytes([len(q)]) + q.encode() for q in lines) + b"\0"
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.cal("einit")
    a.ldw(1, TESTL); a.ld(0x4E, (LOG - 1) & 0xFF); a.ld0(0x0E, (LOG - 1) >> 8)
    a.label("A")
    a.label("tl")
    a.ldm(0x40, 0x40, ireg=1); a.sb(0x40, 0); a.jmp("B", cc="NZ", neg=True)
    a.ldw(2, NLEN - 1); a.st_inc(0x40, 2); a.ldw(2, LINE - 1)
    a.label("tc"); a.ldm(0x41, 0x41, ireg=1); a.st_inc(0x41, 2); a.sb(0x40, 1); a.jmp("tc", cc="NZ")
    a.movrr(0x4D, 0x39); a.movrr0(0x0D, 0x79)
    a.cal("resp")
    a.ldw(0, RESP); a.movrr0(0x3A, 0x4E); a.movrr(0x7A, 0x0E)
    a.ldm(0x40, 0x40, ireg=0); a.st_inc(0x40, 2)
    a.label("tr"); a.sb(0x40, 0); a.jmp("trd", cc="NZ", neg=True)
    a.ldm(0x41, 0x41, ireg=0); a.st_inc(0x41, 2); a.sb(0x40, 1); a.jmp("tr")
    a.label("trd"); a.movrr(0x4E, 0x3A); a.movrr0(0x0E, 0x7A)
    a.movrr0(0x39, 0x4D); a.movrr(0x79, 0x0D)
    a.jmp("tl")
    a.label("B"); a.label("halt"); a.jmp("halt")
    emit_engine(a); emit_init(a)
    code = a.assemble()
    dst = make_rom(name, [(CODE, code), (0, rom.data), (TESTL, tl), (BCDT, bcd_table())])
    cyc, ram = run(dst, a.labels, "wait 2500\npress AC\nwait 60000\n")
    m = R.Machine(rom); p = LOG - 0x4000; bad = 0
    for q in lines:
        want = m.response(q)
        n = ram[p]; got = ram[p + 1: p + 1 + n].decode("latin-1"); p += 1 + n
        if got != want: bad += 1; print(f"  {q!r}\n    native {got!r}\n    model  {want!r}")
    print(f"native engine: {len(lines) - bad} of {len(lines)} responses match, {cyc:,} cycles in all")
    return bad, len(code)


if __name__ == "__main__":
    rom = R.Rom()
    import eliza as E
    test_responses(rom, [q for q, _ in E.CACM])

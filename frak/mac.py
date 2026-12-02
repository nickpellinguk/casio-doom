"""16-bit helpers for NM-320 game code. 16-bit values live in bank 0 register pairs
(lo, hi = lo+1); the bank-1 scratch pair $40|(src & 7) satisfies the array ALU's rule
that destination and source share their low 3 bits. Carry after cmp16 = (a < b)."""
_n = [0]
def L(s): _n[0] += 1; return f"{s}_{_n[0]}"


def S(src): return 0x40 | (src & 7)


def ld16(a, dst, v): a.ld0(dst, v & 0xFF); a.ld0(dst + 1, (v >> 8) & 0xFF)


def mov8(a, dst, src): a.movrr(0x57, src); a.movrr0(dst, 0x57)


def mov16(a, dst, src):
    a.movrr(0x40, src); a.movrr(0x41, src + 1); a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)


def _op16(a, op, dst, src):
    s = S(src); a.movrr(s, dst); a.movrr(s + 1, dst + 1); op(s, src, 2)
    a.movrr0(dst, s); a.movrr0(dst + 1, s + 1)


def add16(a, dst, src): _op16(a, a.addm, dst, src)
def sub16(a, dst, src): _op16(a, a.subm, dst, src)


def cmp16(a, x, y):                 # carry = x < y (unsigned)
    s = S(y); a.movrr(s, x); a.movrr(s + 1, x + 1); a.subm(s, y, 2)


def add16i(a, dst, v, k=0x24):      # dst += v (16-bit immediate), via bank0 pair k
    ld16(a, k, v); add16(a, dst, k)


def sext(a, dst, src):              # dst pair = sign-extended bank0 byte src
    m = L("sx"); mov8(a, dst, src); a.ld0(dst + 1, 0)
    a.movrr(0x57, src); a.an(0x57, 0x80); a.jmp(m, cc="NZ", neg=True); a.ld0(dst + 1, 0xFF)
    a.label(m)


def test8(a, src, mask=0xFF):       # Z flag from (bank0 src & mask)
    a.movrr(0x57, src); a.an(0x57, mask)


def neg8(a, dst, src):              # dst = -src (bank0 bytes)
    a.ld(0x57, 0); a.subrr(0x57, src); a.movrr0(dst, 0x57)

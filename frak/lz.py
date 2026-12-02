"""Tiny LZ for the RAM code image. Stream of tokens:
  0nnnnnnn            n+1 literal bytes follow
  1nnnnnnn oo         copy n+3 bytes from (output - oo - 1), oo < 256
  FF                  end (a match never has n = 127)"""


def compress(data):
    out = bytearray(); lit = bytearray(); i = 0
    def flush():
        nonlocal lit
        while lit:
            ch = lit[:128]; out.append(len(ch) - 1); out.extend(ch); lit = lit[128:]
    while i < len(data):
        best, bo = 0, 0
        for o in range(1, min(256, i) + 1):
            l = 0
            while l < 129 and i + l < len(data) and data[i + l - o] == data[i + l]: l += 1
            if l > best: best, bo = l, o
        if best >= 3:
            flush(); out += bytes([0x80 | (best - 3), bo - 1]); i += best
        else:
            lit.append(data[i]); i += 1
    flush()
    return bytes(out) + b"\xff"


def decompress(z, n):
    out = bytearray(); i = 0
    while True:
        t = z[i]; i += 1
        if t == 0xFF: return bytes(out)
        if t & 0x80:
            o = z[i] + 1; i += 1
            for _ in range((t & 0x7F) + 3): out.append(out[-o])
        else:
            out += z[i:i + t + 1]; i += t + 1
    return bytes(out)


def emit_unlz(a):
    """unlz: I0 = compressed source, IZ = destination - 1."""
    a.label("unlz")
    a.label("lz_t")
    a.ldm(0x56, 0x56, ireg=0, bank1=True); a.movrr0(0x1D, 0x56)
    a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp("lz_go", cc="NZ"); a.rtn()
    a.label("lz_go")
    a.movrr(0x57, 0x1D); a.an(0x57, 0x80); a.jmp("lz_m", cc="NZ")
    a.movrr(0x5E, 0x1D); a.sb(0x5E, 0xFF)
    a.label("lz_l"); a.ldm(0x54, 0x54, ireg=0, bank1=True); a.st_inc(0x54, 2)
    a.sb(0x5E, 1); a.jmp("lz_l", cc="NZ"); a.jmp("lz_t")
    a.label("lz_m")
    a.movrr(0x5E, 0x1D); a.an(0x5E, 0x7F); a.sb(0x5E, 0xFD)
    a.ldm(0x55, 0x55, ireg=0, bank1=True); a.movrr0(0x1C, 0x55)
    a.movrr0(0x1D, 0x7A); a.movrr(0x59, 0x1D)
    a.movrr(0x58, 0x3A); a.subrr(0x58, 0x1C); a.jmp("lz_nb", cc="C", neg=True); a.sb(0x59, 1)
    a.label("lz_nb"); a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.label("lz_c"); a.ldm(0x54, 0x54, ireg=1, bank1=True); a.st_inc(0x54, 2)
    a.sb(0x5E, 1); a.jmp("lz_c", cc="NZ"); a.jmp("lz_t")

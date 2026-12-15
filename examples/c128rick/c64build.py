"""Stage 3: the full-fat Rick as a C64 + 1 MB REU program: the REU image and the player (c64play.s).

Per frame the REU holds three op lists (count, then dest/length words, then the bytes they copy, in order):
    S  the cells that changed since the frame before (bitmap and screen RAM), bank-relative
    X  the sprite shapes (64 bytes each, from block 16 of the bank) and the frame's 6502 code (code-buffer relative)
    C  colour RAM changes (multicolour frames), absolute, done as the frame is put on screen
Frames alternate between VIC banks $4000 and $C000 (and code buffers $1000 and $2800). The player prepares frame g
in the hidden bank, which holds g-2: S(g-1), S(g), X(g), in the vertical blanks, a little at a time; then flips.
A frame's code: a setup routine (every sprite's first registers, the mode, the first interrupt), then raster
interrupt chunks of register writes (c64sched.py). Length flags: $8000 bank-relative, $4000 code-buffer relative.

    python3 c64build.py   -> out/c64/rick.reu (1 MB), out/c64/rick64.prg
"""
import os, sys, pickle, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import c64pack as C
import c64sched as S
sys.modules["__main__"].Sprite = C.Sprite

BANKS = (0x4000, 0xC000)
CODEBUF = (0x1000, 0x2800)
CODEMAX = 0x1800
VBL = 0x0810                                                        # the player's vertical-blank entry (jmp vbl)
NEXTIRQ = 0x12                                                      # zero page: the line of the next interrupt
REU_SIZE = 1 << 20
HALF = 1 << 19                                                      # 512 KB
BANKREL, CODEREL = 0x8000, 0x4000
TABLE = 0                                                           # frame table: 16 bytes a frame
NFR_MAX = 160


def runs(mask):
    """Runs of True in each row of a 25x40 mask, merged over gaps of up to two cells -> [(cy, x0, x1)]."""
    out = []
    for cy in range(25):
        cur = None
        for x in np.nonzero(mask[cy])[0]:
            if cur and x - cur[1] <= 2: cur[1] = x + 1
            else:
                if cur: out.append((cy, *cur))
                cur = [x, x + 1]
        if cur: out.append((cy, *cur))
    return out


def oplist(ops):
    """[(dest, flags_len, bytes)] -> the REU record."""
    b = bytearray(len(ops).to_bytes(2, "little"))
    for d, l, _ in ops: b += int(d).to_bytes(2, "little") + int(l).to_bytes(2, "little")
    for _, _, data in ops: b += data
    return bytes(b)


def byte_runs(a, b, gap=12):
    """Byte runs where a differs from b (b None: all), merging gaps shorter than an op's 4-byte header."""
    d = np.flatnonzero(np.ones(len(a), bool) if b is None else a != b)
    out = []
    for i in d:
        if out and i - out[-1][1] <= gap: out[-1][1] = i + 1
        else: out.append([i, i + 1])
    return out


def screen_ops(f, prev):
    """Changed bytes of the bitmap and screen RAM, bank-relative."""
    ops = []
    for base, key in ((0x2000, "bitmap"), (0, "screen")):
        a = f[key].reshape(-1); b = None if prev is None else prev[key].reshape(-1)
        for i0, i1 in byte_runs(a, b):
            ops.append((base + i0, BANKREL | (i1 - i0), a[i0:i1].astype(np.uint8).tobytes()))
    return ops


def colram_ops(f, prev):
    if f["colram"] is None: return []
    cr = f["colram"]
    ch = np.ones((25, 40), bool) if prev is None or prev["colram"] is None else prev["colram"] != cr
    return [(0xD800 + cy * 40 + x0, x1 - x0, cr[cy, x0:x1].tobytes()) for cy, x0, x1 in runs(ch)]


class Asm:
    def __init__(self, org): self.org = org; self.b = bytearray()
    @property
    def pc(self): return self.org + len(self.b)
    def lda(self, v): self.b += bytes([0xA9, v & 255])
    def sta(self, a): self.b += bytes([0x8D, a & 255, a >> 8])
    def wait(self, line): self.b += bytes([0xAD, 0x12, 0xD0, 0xC9, line, 0x90, 0xF9])   # until raster >= line


def code(f, g):
    """The frame's 6502: setup at the buffer start, then the interrupt chunks."""
    bank, base = BANKS[g % 2], CODEBUF[g % 2]
    first, ops, misses = S.schedule(f)
    a = Asm(base); patches = []                                     # (offset of lda #lo, of lda #hi) -> next chunk
    ptr = lambda k: bank + 0x3F8 + k
    sh = {"msb": 0, "mc": 0, "xexp": 0, "yexp": 0, "prio": 0}
    for k, r in first.items():
        for fld in sh: sh[fld] |= r[fld] << k
        a.lda(r["x"]); a.sta(S.REG_X + 2 * k); a.lda(r["y"]); a.sta(S.REG_Y + 2 * k)
        a.lda(r["col"]); a.sta(S.COLOUR + k); a.lda(r["ptr"]); a.sta(ptr(k))
    for fld, reg in (("msb", S.MSB), ("mc", S.MCB), ("xexp", S.XEXP), ("yexp", S.YEXP), ("prio", S.PRIO)):
        a.lda(sh[fld]); a.sta(reg)
    a.lda(sum(1 << k for k in first)); a.sta(S.ENA)
    a.lda(f["mc1"]); a.sta(0xD025); a.lda(f["mc2"]); a.sta(0xD026); a.lda(f["bg"]); a.sta(0xD021)
    a.lda(0x3B); a.sta(0xD011); a.lda(0xD8 if f["mode"] == "multi" else 0xC8); a.sta(0xD016); a.lda(0x08); a.sta(0xD018)

    def link(line):                                                 # point the interrupt at what comes next
        a.lda(0); lo = len(a.b) - 1; a.sta(0xFFFE); a.lda(0); hi = len(a.b) - 1; a.sta(0xFFFF)
        a.lda(line); a.sta(0xD012); a.b += bytes([0x85, NEXTIRQ]); patches.append((lo, hi))   # and in zero page

    in_chunk = False
    for op in ops:
        if op[0] == "irq":
            link(op[1])
            if in_chunk:
                a.lda(1); a.sta(0xD019); a.b += bytes([0x68, 0x40])  # ack, pla, rti
            else: a.b += bytes([0x60])                               # setup: rts
            lo, hi = patches[-1]; a.b[lo] = a.pc & 255; a.b[hi] = a.pc >> 8
            a.b += bytes([0x48]); in_chunk = True                    # pha
        elif op[0] == "wait": a.wait(op[1])
        else:
            reg = ptr(op[1][1]) if isinstance(op[1], tuple) else op[1]
            a.lda(op[2]); a.sta(reg)
    link(S.VBLANK)
    lo, hi = patches[-1]; a.b[lo] = VBL & 255; a.b[hi] = VBL >> 8
    if in_chunk: a.lda(1); a.sta(0xD019); a.b += bytes([0x68, 0x40])
    else: a.b += bytes([0x60])
    assert len(a.b) <= CODEMAX, len(a.b)
    return bytes(a.b), misses


def sprite_ops(f):
    spr = sorted(f["sprites"], key=lambda s: s.block)
    data = b"".join(s.data + b"\0" for s in spr)
    ops = []
    for o in range(0, len(data), 512):                             # pieces, so a vertical blank can stop between
        ops.append((0x0400 + o, BANKREL | len(data[o:o + 512]), data[o:o + 512]))
    return ops


def main():
    frames = []
    for n in C.SHOTS:
        frames += pickle.load(open(os.path.join(C.OUT, f"hw{n}.pkl"), "rb"))
    if len(frames) % 2: frames.append(frames[-1])                    # even: the two banks alternate round the loop
    N = len(frames); assert N <= NFR_MAX
    reu = bytearray(NFR_MAX * 16); late = 0; first_line = []
    for g, f in enumerate(frames):
        prev = frames[g - 1] if g else None
        cb, m = code(f, g); late += len(m)
        xo = sprite_ops(f) + [(o, CODEREL | len(cb[o:o + 512]), cb[o:o + 512]) for o in range(0, len(cb), 512)]
        recs = []
        for ops in (screen_ops(f, prev), xo, colram_ops(f, prev)):
            if not ops: recs.append(0); continue
            rec = oplist(ops)
            if len(reu) // HALF != (len(reu) + len(rec) - 1) // HALF:   # the REU's address counter does not carry
                reu += bytes(HALF - len(reu) % HALF)                     # past 512 KB: no list straddles it
            recs.append(len(reu)); reu += rec
        first = next((o[1] for o in S.schedule(f)[1] if o[0] == "irq"), S.VBLANK)
        first_line.append(first)
        t = bytearray(16)
        for i, r in enumerate(recs): t[i * 3:i * 3 + 3] = r.to_bytes(3, "little")
        t[9] = first
        reu[TABLE + g * 16:TABLE + g * 16 + 16] = t
    assert len(reu) <= REU_SIZE, len(reu)
    os.makedirs(C.OUT, exist_ok=True)
    open(os.path.join(C.OUT, "rick.reu"), "wb").write(bytes(reu) + bytes(REU_SIZE - len(reu)))
    print(f"{N} frames, REU image {len(reu) / 1024:.0f} KB of 1024; late writes {late}; "
          f"first interrupt line {min(first_line)}-{max(first_line)}")
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(C.OUT, "frames.inc"), "w").write(f"NFRAMES = {N}\n")
    subprocess.run(["cl65", "-t", "none", "-C", os.path.join(here, "c64play.cfg"), "--asm-include-dir", C.OUT,
                    "-o", os.path.join(C.OUT, "rick64.prg"), os.path.join(here, "c64play.s")], check=True)
    for fn in os.listdir(here):
        if fn.endswith(".o"): os.remove(os.path.join(here, fn))
    pickle.dump(frames, open(os.path.join(C.OUT, "frames.pkl"), "wb"))
    print("->", os.path.join(C.OUT, "rick64.prg"), "+ rick.reu   run: x64sc -reu -reusize 1024 -reuimage rick.reu rick64.prg")


if __name__ == "__main__":
    main()

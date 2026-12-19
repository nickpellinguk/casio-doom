#!/usr/bin/env python3
"""Gears, natively: 11 views of the three meshing gears, each a 6-frame loop, played from external ROM.

Each frame is 768 LCD bytes (8 bands of 96 columns; a byte is 8 rows of one column). Per view the ROM
holds a keyframe (frame 0) and 6 deltas (frame i to i + 1, the last wrapping 5 to 0), all as one byte
code over the frame buffer in RAM:
  $01-$7F   skip that many bytes (unchanged)
  $80-$FE   copy the next 1-127 bytes from the stream
  $00       end of frame
A keyframe is decoded onto a cleared buffer. Changing view rebuilds the current frame of the new view:
its keyframe, then the deltas up to the current frame (at most 5).

LEFT and RIGHT step the view (once per press). The buffer goes to the LCD every frame.
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
from asm import Asm, CMD, DAT
import extrom as X
import model as M

HOOK = 0x7138
CODE, TAB = 0x1800, 0x1F00                 # the player; the stream pointer table (a page)
FB = 0x4100                                # the frame buffer, band-major: band b, column x at FB + 96b + x
NV, NF = M.NVIEWS, M.NFRAMES
V0 = NV // 2                               # the starting view (the classic angle)
# bank 0 state
VIEW, FRAME, BASE, PREV, I, DELAY = 0x20, 0x21, 0x22, 0x23, 0x24, 0x25
WAIT = int(os.environ.get("GEARS_WAIT", "4"))   # delay loops a frame (about 5150 cycles each): 4 makes 25 fps


def bit(w): return (0x8 >> (w % 4)) << (4 * (w // 4))


def fb_bytes(img):
    """A 64 x 96 image (True = black) as the 768 frame-buffer bytes."""
    img = np.asarray(img, bool)
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            out[96 * b + x] = sum(bit(w) for w in range(8) if img[8 * b + w, x])
    return bytes(out)


def encode(prev, cur):
    """The byte code that turns prev into cur."""
    out, i = bytearray(), 0
    while i < 768:
        if prev[i] == cur[i]:
            j = i
            while j < 768 and prev[j] == cur[j] and j - i < 127: j += 1
            if j < 768: out.append(j - i)                     # a trailing skip is not needed
            i = j
        else:
            j = i                                             # a literal run; absorb short skips inside it
            while j < 768 and j - i < 127:
                if prev[j] != cur[j]: j += 1; continue
                k = j
                while k < 768 and prev[k] == cur[k] and k - j < 3: k += 1
                if k < 768 and k - j < 3 and prev[k] != cur[k] and k - i < 127: j = k
                else: break
            out.append(0x7F + j - i); out += cur[i:j]; i = j
    out.append(0)
    return bytes(out)


def decode(buf, code):
    """The reference decoder (what the native one does)."""
    buf, p, i = bytearray(buf), 0, 0
    while code[i]:
        t = code[i]; i += 1
        if t < 0x80: p += t
        else:
            n = t - 0x7F; buf[p:p + n] = code[i:i + n]; p += n; i += n
    return bytes(buf)


def streams():
    """(keyframes[v], deltas[v][i]) and the frames themselves, checked by the reference decoder."""
    frames = [[fb_bytes(M.frame(v, f)) for f in range(NF)] for v in range(NV)]
    keys = [encode(bytes(768), fr[0]) for fr in frames]
    deltas = [[encode(fr[i], fr[(i + 1) % NF]) for i in range(NF)] for fr in frames]
    for v in range(NV):
        b = decode(bytes(768), keys[v]); assert b == frames[v][0]
        for i in range(NF):
            b = decode(b, deltas[v][i]); assert b == frames[v][(i + 1) % NF], (v, i)
    return keys, deltas, frames


# ---------------------------------------------------------------- native
def emit_decode(a):
    """DEC: decode the stream at I0 onto the buffer (I2 = FB - 1, pre-increment)."""
    a.label("DEC")
    a.ldw(2, FB - 1)
    a.label("d_t"); a.ldm(0x40, 0x40, ireg=0)                    # the next code
    a.sb(0x40, 0); a.jmp("d_end", cc="NZ", neg=True)
    a.movrr0(0x10, 0x40); a.an(0x40, 0x80); a.jmp("d_lit", cc="NZ")
    a.movrr(0x41, 0x3A); a.addrr(0x41, 0x10); a.movrr0(0x3A, 0x41)   # skip: I2 += code
    a.jmp("d_t", cc="C", neg=True); a.sb(0x7A, 0xFF); a.jmp("d_t")
    a.label("d_lit"); a.movrr(0x41, 0x10); a.sb(0x41, 0x7F)
    a.label("d_cp"); a.ldm(0x42, 0x42, ireg=0); a.st_inc(0x42, 2)
    a.sb(0x41, 1); a.jmp("d_cp", cc="NZ"); a.jmp("d_t")
    a.label("d_end"); a.rtn()


def emit_ptr(a, off_reg, base):
    """I0 <- the stream pointer at TAB + base + bank-0 off_reg (lo), + 128 (hi)."""
    a.ldw(1, TAB + base)
    a.ld_ro(0x43, off_reg, 1)
    a.ldw(1, TAB + base + 128)
    a.ld_ro(0x44, off_reg, 1)
    a.movrr0(0x38, 0x43); a.movrr0(0x11, 0x44); a.movrr(0x78, 0x11)


def emit_load(a):
    """LOAD: rebuild frame FRAME of view VIEW: clear, keyframe, then the deltas up to FRAME."""
    a.label("LOAD")
    a.ldw(2, FB - 1)
    for r in range(8): a.ld(0x48 + r, 0)
    a.ld(0x45, 96)
    a.label("l_clr"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x45, 1); a.jmp("l_clr", cc="NZ")
    emit_ptr(a, VIEW, 0); a.cal("DEC")
    a.ld0(I, 0)
    a.label("l_d"); a.movrr(0x45, I); a.movrr0(0x12, 0x45)
    a.ld(0x46, 0); a.movrr0(0x13, 0x46)                           # (compare I with FRAME)
    a.movrr(0x46, FRAME); a.subrr(0x46, I); a.jmp("l_x", cc="NZ", neg=True)
    a.movrr(0x45, BASE); a.addrr(0x45, I); a.movrr0(0x12, 0x45)
    emit_ptr(a, 0x12, 16); a.cal("DEC")
    a.ad(I, 1); a.jmp("l_d")
    a.label("l_x"); a.rtn()


def emit_lcd(a):
    """LCD: the buffer to the screen, 4 bands per half."""
    a.label("LCD")
    a.ldw(0, FB)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x45, 48)
        a.label(f"o{half}"); a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x45, 1); a.jmp(f"o{half}", cc="NZ")
    a.rtn()


def emit_keys(a):
    """New presses of LEFT / RIGHT step the view and rebuild the frame."""
    a.pst("KO", 0x44); a.gst_ki(0x45); a.an(0x45, 0x18)
    a.movrr0(0x14, 0x45)                                          # this frame's keys
    a.movrr(0x46, PREV); a.inv(0x46); a.movrr0(0x15, 0x46)        # not held last frame
    a.movrr(0x46, 0x14); a.movrr0(PREV, 0x46)
    a.movrr(0x46, 0x15); a.movrr0(0x16, 0x46)
    a.movrr(0x45, 0x14); a.movrr0(0x17, 0x45)
    a.movrr(0x45, 0x16); a.an(0x45, 0x08)                         # (new presses = keys & ~prev)
    a.movrr(0x47, 0x17); a.an(0x47, 0x08)
    a.jmp("k_r", cc="NZ", neg=True)                                          # LEFT not down
    a.movrr(0x46, 0x15); a.an(0x46, 0x08); a.jmp("k_r", cc="NZ", neg=True)   # held: not new
    a.movrr(0x46, VIEW); a.sb(0x46, 0); a.jmp("k_r", cc="NZ", neg=True)
    a.sb(0x46, 1); a.movrr0(VIEW, 0x46)
    a.movrr(0x46, BASE); a.sb(0x46, NF); a.movrr0(BASE, 0x46); a.cal("LOAD"); a.jmp("k_x")
    a.label("k_r")
    a.movrr(0x47, 0x17); a.an(0x47, 0x10); a.jmp("k_x", cc="NZ", neg=True)
    a.movrr(0x46, 0x15); a.an(0x46, 0x10); a.jmp("k_x", cc="NZ", neg=True)
    a.movrr(0x46, VIEW); a.sb(0x46, NV - 1); a.jmp("k_x", cc="NZ", neg=True)
    a.ad(VIEW, 1)
    a.ad(BASE, NF); a.cal("LOAD")
    a.label("k_x")


def build(stop_after=None):
    keys, deltas, frames = streams()
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(VIEW, V0); a.ld0(FRAME, 0); a.ld0(BASE, V0 * NF); a.ld0(PREV, 0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.cal("LOAD")
    a.label("loop")
    a.cal("LCD")
    a.label("A")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    emit_keys(a)
    a.movrr(0x45, BASE); a.addrr(0x45, FRAME); a.movrr0(0x12, 0x45)   # the delta to the next frame
    emit_ptr(a, 0x12, 16); a.cal("DEC")
    a.ad(FRAME, 1); a.movrr(0x45, FRAME); a.sb(0x45, NF); a.jmp("w", cc="NZ")
    a.ld0(FRAME, 0)
    a.label("w")
    if WAIT:
        a.ld(0x45, WAIT & 0xFF)
        a.label("w1"); a.ld(0x46, 0)
        a.label("w2"); a.sb(0x46, 1); a.jmp("w2", cc="NZ"); a.sb(0x45, 1); a.jmp("w1", cc="NZ")
    a.label("B")
    a.jmp("loop")
    a.label("halt"); a.jmp("halt")
    emit_decode(a); emit_load(a); emit_lcd(a)
    code = a.assemble()
    assert CODE + len(code) <= TAB, hex(len(code))

    # place the streams: first fit, largest first, into the free ROM
    free = [[0x0000, 0x1800], [TAB + 0x100, 0x4000]] + [list(r) for r in X.high_free()]
    blobs = [("k", v, keys[v]) for v in range(NV)] + [("d", v * NF + i, deltas[v][i]) for v in range(NV) for i in range(NF)]
    addr = {}
    for kind, n, b in sorted(blobs, key=lambda t: -len(t[2])):
        r = next(r for r in free if r[1] - r[0] >= len(b))
        addr[kind, n] = r[0]; r[0] += len(b)
    tab = bytearray(256)
    for v in range(NV): tab[v], tab[128 + v] = addr["k", v] & 0xFF, addr["k", v] >> 8
    for n in range(NV * NF): tab[16 + n], tab[144 + n] = addr["d", n] & 0xFF, addr["d", n] >> 8
    dst = os.path.join(ROOT, "out", "rom-gears"); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in X.KEEP): rom1[o] = 0xFF
    X.place(rom1, [(CODE, code), (TAB, bytes(tab))] + [(addr[k, n], b) for k, n, b in blobs])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    left = sum(r[1] - r[0] for r in free)
    return a.labels, dst, len(code), sum(len(b) for _, _, b in blobs), left, frames


def read_pgm(path):
    d = open(path, "rb").read(); parts = d.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return (np.frombuffer(parts[3], np.uint8)[:w * h].reshape(h, w) < 128)[:64, :96]


def run(nframes, keys=""):
    labels, dst, cs, ss, left, frames = build(stop_after=nframes)
    shot = os.path.join(ROOT, "out", "gears.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS=f"{VIEW:x},{FRAME:x}", BENCH_RAM2K="1")
    sc = os.path.join(ROOT, "out", "gears.txt")
    open(sc, "w").write(f"wait 2500\n{keys}wait {1500 + nframes * 120}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, read_pgm(shot), rd, (cs, ss, left), out


def record_gif(path=os.path.join(HERE, "gears-native.gif"), ms=40):
    """The emulator's screen every ms while LEFT and RIGHT step through the views."""
    from PIL import Image
    labels, dst, *_ = build()
    rec = os.path.join(ROOT, "out", "gears-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    moves = ["LEFT"] * 5 + ["RIGHT"] * 10 + ["LEFT"] * 5
    body = "wait 1500\n" + "".join(f"press {k}\nwait 380\n" for k in moves) + "wait 1500\n"
    sc = os.path.join(ROOT, "out", "gears-rec.txt")
    open(sc, "w").write(f"wait 2500\nscale 1\nrecord {rec} {ms}\n{body}record off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], check=True, capture_output=True,
                   env=dict(os.environ, BENCH_A="0000", BENCH_B="0000", BENCH_RAM2K="1"))
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    frames = [Image.fromarray(np.where(read_pgm(os.path.join(rec, fn)), 35, 215).astype(np.uint8))
              .resize((96 * 4, 64 * 4), Image.NEAREST) for fn in files]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    for fn in files: os.remove(os.path.join(rec, fn))
    print(f"{len(frames)} frames -> {path}")


if __name__ == "__main__":
    if "gif" in sys.argv[1:]: record_gif(); sys.exit()
    ok = True
    for n, keys in ((1, ""), (5, ""), (13, ""), (100, "press LEFT\n"), (100, "press RIGHT\n"),
                    (100, "press LEFT\nwait 300\npress LEFT\nwait 300\npress LEFT\n"),
                    (150, "".join("press RIGHT\nwait 300\n" for _ in range(8))),
                    (150, "".join("press LEFT\nwait 250\n" for _ in range(9)))):
        cyc, got, rd, sizes, err = run(n, keys)
        v, f = rd.get(VIEW), rd.get(FRAME)
        if v is None: print(err[-2000:]); sys.exit(1)
        want = M.frame(v, f)
        diff = int((got != want).sum()); ok &= diff == 0
        print(f"after {n:3d} frames: view {v:2d} frame {f}: pixel diffs {diff}   {cyc} cycles"
              + (f" = {910000 / cyc:.1f} fps" if cyc else ""))
    cs, ss, left = sizes
    print(f"code {cs} bytes, streams {ss} bytes, ROM left {left}; all exact: {ok}")

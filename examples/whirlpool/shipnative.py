"""The pirate ship in the whirlpool, natively: background frames plus a ship overlay per frame.

Data, in external ROM:
- the 16 whirlpool frames, as for the plain player (native.py): LCD bytes in streaming order, 768
  each, from $0000;
- per shown frame (NS = 64), a ship record: runs of [address - 1 lo, hi, n] then n groups of 8 AND
  bytes and 8 OR bytes, ended by a run with n = 0. The AND bytes clear the ship and its halo, the OR
  bytes set its dark pixels;
- a frame table: per shown frame [record lo, record hi, background page, delay].

Per frame the player copies the background frame into a RAM buffer (same layout), applies the ship
record 8 bytes at a time (ldm, andm, orm, stm), streams the buffer to the LCD, and waits the frame's
delay so every frame takes 1/8 s.

    python3 examples/whirlpool/shipnative.py           # build out/rom-whirlpool-ship, check frames
    python3 examples/whirlpool/shipnative.py measure   # pace the frames: writes ship-delays.bin
    python3 examples/whirlpool/shipnative.py gif       # record ship-native.gif from the emulator
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import model as M
import ship as S
import native as N

CODE = 0x8000
CODEMAX = 0x200
BUF = 0x5000                              # 768 bytes (+ slack for padded groups)
TARGET = N.TARGET
DINNER = N.DINNER
DELAYS = os.path.join(HERE, "ship-delays.bin")
BIT = N.BIT


def dark_bytes(img):
    """0/1 per pixel (1 = set) -> 768 bytes in buffer order (band * 96 + x)."""
    return np.array([sum(BIT[r] for r in range(8) if img[8 * b + r, x]) for b in range(8) for x in range(96)], np.uint8)


def record(f):
    L = S.ship_layer(f)
    out = bytearray()
    if L is not None:
        mask, ink = dark_bytes(L > 0), dark_bytes(L == 1)
        for b in range(8):
            row = mask[96 * b:96 * b + 96] != 0
            x = 0
            while x < 96:
                if not row[x]: x += 1; continue
                x1 = x
                while x1 < 96 and row[x1:x1 + 8].any(): x1 += 8                # extend by whole groups
                n = (x1 - x) // 8; i = 96 * b + x
                adr = BUF + i - 1
                out += bytes([adr & 0xFF, adr >> 8, n])
                for g in range(n):
                    m = np.zeros(8, np.uint8); k = np.zeros(8, np.uint8)
                    for j in range(8):
                        if x + 8 * g + j < 96 or True:
                            ii = i + 8 * g + j
                            if ii < 768 and x + 8 * g + j < 96: m[j], k[j] = mask[ii], ink[ii]
                    out += bytes((~m).astype(np.uint8)) + bytes(k)
                x = x1
    return bytes(out + b"\x00\x00\x00")


def model_frame(f):
    return S.frame(f)


def emit(a, TBL, first, stop):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.label("restart")
    p = TBL + 4 * first
    a.ld(0x6C, p & 0xFF); a.ld(0x6D, p >> 8); a.ld(0x6E, S.NS - first)
    a.label("A")
    # ---- the frame table entry
    a.movrr0(0x38, 0x6C); N_mov11(a, 0x78, 0x6D)
    a.ldm(0x60, 0x63, ireg=0)                                        # record lo, hi, background page, delay
    a.movrr(0x6C, 0x38); N_mov11(a, 0x6D, 0x78)
    # ---- background into the buffer
    a.ld0(0x38, 0); N_mov11(a, 0x78, 0x62); a.ldw(2, BUF - 1); a.ld(0x67, 96)
    a.label("cp"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x67, 1); a.jmp("cp", cc="NZ")
    # ---- the ship
    a.movrr0(0x38, 0x60); N_mov11(a, 0x78, 0x61)
    a.label("run")
    a.ldm(0x68, 0x6A, ireg=0)
    a.sb(0x6A, 0); a.jmp("draw", cc="NZ", neg=True)
    a.movrr0(0x3A, 0x68); N_mov11(a, 0x7A, 0x69)
    a.movrr0(0x39, 0x68); N_mov11(a, 0x79, 0x69); a.adw(1, 1)
    a.label("grp")
    a.ldm(0x48, 0x4F, ireg=1)
    a.ldm(0x00, 0x07, ireg=0, bank1=False); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    a.andm(0x48, 0x00, 8); a.orm(0x48, 0x08, 8)
    a.stm(0x48, 0x4F, ireg=2)
    a.sb(0x6A, 1); a.jmp("grp", cc="NZ"); a.jmp("run")
    # ---- the buffer to the LCD
    a.label("draw")
    a.ldw(0, BUF)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x67, 48)
        a.label(f"g{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT); a.sb(0x67, 1); a.jmp(f"g{half}", cc="NZ")
    a.label("B")
    if stop:
        a.label("halt"); a.jmp("halt")
    a.movrr0(0x1D, 0x63); a.movrr(0x66, 0x1D); a.sb(0x66, 0); a.jmp("dl0", cc="NZ", neg=True)
    a.label("dl1"); a.ld(0x67, DINNER)
    a.label("dl2"); a.sb(0x67, 1); a.jmp("dl2", cc="NZ"); a.sb(0x66, 1); a.jmp("dl1", cc="NZ")
    a.label("dl0")
    a.sb(0x6E, 1); a.jmp("A", cc="NZ"); a.jmp("restart")


def N_mov11(a, dst, src, tmp=0x1F):          # bank1 <- bank1
    a.movrr0(tmp, src); a.movrr(dst, tmp)


class Alloc:
    def __init__(self):
        self.free = [(0x3000, 0x4000)] + [(max(s, CODE + CODEMAX), e) for s, e in extrom.high_free() if e > CODE + CODEMAX]
        self.blobs = []

    def put(self, data):
        for i, (s, e) in enumerate(self.free):
            if s + len(data) <= e:
                self.blobs.append((s, data)); self.free[i] = (s + len(data), e); return s
        raise MemoryError(f"no room for {len(data)} bytes (free {self.left()})")

    def left(self):
        return sum(e - s for s, e in self.free)


def build(name="rom-whirlpool-ship", delays=None, first=0, stop=False):
    if delays is None:
        delays = open(DELAYS, "rb").read() if os.path.exists(DELAYS) else bytes(S.NS)
    bg = b"".join(N.lcd_frame(M.frame(t)) for t in range(M.NF))
    al = Alloc()
    recs = [al.put(record(f)) for f in range(S.NS)]
    tbl = b"".join(bytes([r & 0xFF, r >> 8, 3 * (f % M.NF), delays[f]]) for f, r in enumerate(recs))
    TBL = al.put(tbl)
    a = Asm(CODE); emit(a, TBL, first, stop); code = a.assemble()
    assert len(code) <= CODEMAX, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (0x0000, bg)] + al.blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), al.left()


def shoot(n):
    from PIL import Image
    dst, labels, ncode, left = build("rom-whirlpool-ship-test", first=n, stop=True)
    shot = os.path.join(ROOT, "out", "whirlpool-ship.pgm")
    err = N.bench(dst, f"wait 2500\npress AC\nwait 1500\nscale 1\nshot {shot}\n",
                  {"BENCH_A": f"{labels['A']:04X}", "BENCH_B": f"{labels['B']:04X}"})
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    return (np.array(Image.open(shot)) >= 128).astype(np.uint8)[:64, :96], cyc, ncode, left


def periods(delays):
    dst, labels, *_ = build("rom-whirlpool-ship-test", delays=delays)
    err = N.bench(dst, "wait 2500\npress AC\nwait 20000\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    d = [b - a for a, b in zip(m, m[1:])]
    assert len(d) > S.NS, len(d)
    return d[:S.NS]


def measure():
    cost = periods(bytes(S.NS)); unit = (periods(bytes([100] * S.NS))[0] - cost[0]) / 100
    delays = bytes(max(0, min(255, round((TARGET - c) / unit))) for c in cost)
    got = periods(delays)
    open(DELAYS, "wb").write(delays)
    print(f"delay unit {unit:.1f}; work per frame {min(cost)}..{max(cost)}; paced {min(got)}..{max(got)}, "
          f"slowest {910000 / max(got):.2f} fps")


def record_gif(path, ms=125):
    from PIL import Image
    dst, labels, *_ = build()
    rec = os.path.join(ROOT, "out", "whirlpool-ship-rec"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    N.bench(dst, f"wait 2500\npress AC\nscale 3\nwait 300\nhold 20000\nrecord {rec} 10\npress UP\nrecord off\n",
            {"BENCH_A": "8000", "BENCH_B": "8000"})
    want = [model_frame(f).tobytes() for f in range(S.NS)]
    cap = {}
    for fn in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, fn)).convert("L")
        b = (np.array(im)[1::3, 1::3][:64, :96] >= 128).astype(np.uint8).tobytes()
        if b in want: cap.setdefault(b, im)
    fr = [cap[w] for w in want if w in cap]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["measure"]: measure(); sys.exit()
    if sys.argv[1:2] == ["gif"]: print("recorded", record_gif(os.path.join(HERE, "ship-native.gif")), "of", S.NS, "frames"); sys.exit()
    bad, worst = 0, 0
    for n in range(S.NS):
        got, cyc, ncode, left = shoot(n)
        d = int((got != model_frame(n)).sum()); bad += d > 0; worst = max(worst, cyc or 0)
        if d or n % 8 == 0: print(f"frame {n}: {d} pixels unlike the model, {cyc} cycles")
    print(f"{S.NS - bad} of {S.NS} frames match; slowest {worst} cycles; code {ncode} B; ROM left {left} B")

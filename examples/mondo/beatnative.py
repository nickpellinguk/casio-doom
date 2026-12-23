"""Mondo Casio beat, natively: MONDO MONDO CASIO CASIO, a word a beat at 130 bpm, XOR-filled live from edge records (model: beat.py).

Data: for each word and size, the edge records (6 bytes: slope lo/hi, 2 x row, rows, x lo/hi); a row table
([band page, bit in the band] for each row); and the frame table, 8 bytes a frame:
records address lo/hi, record count, delay hi/lo (pads the frame to exactly 1/13 s).

Per frame:
  edges     for each record, each row: I2 = band page : x's high byte (biased by 8 columns + $7F), the row's bit
            flipped there; x += slope
  show      bands 2-5 (all the word can reach): each 8 columns loaded, run through a running XOR (the fill), sent
            to the LCD and the buffer cleared behind; the other bands are sent blank
  delay     the frame's padding, so every frame takes the same time

RAM: Santa's frame buffer layout (band b at $4000 + 256b, columns at +8 .. +103).

    python3 examples/mondo/beatnative.py          # build out/rom-mondo-beat, check frames against the model
    python3 examples/mondo/beatnative.py gif      # also record beat-native.gif from the emulator
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import beat as M

CODE = 0x8000
TAB = 0x8400
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]     # row in band -> LCD bit (dark = 1)
BANDS = range(2, 6)                                                 # bands the word can reach
CYCLES = round(910_000 / M.FPS)
FRAMES = M.BEAT * len(M.BAR)                                        # a bar: MONDO MONDO CASIO CASIO
DUNIT, DBASE = 20, 0                                                # delay loop: cycles per step (measured)


def sizes():
    """The distinct records per frame: (list of record lists, frame -> index)."""
    recs, idx = [], []
    for t in range(FRAMES):
        r = M.records(M.size(t), M.text(t))
        if r not in recs: recs.append(r)
        idx.append(recs.index(r))
    return recs, idx


def tables(delays):
    t = {}
    t["ROW"] = bytes(v for r in range(64) for v in (0x40 + (r >> 3), BIT[r & 7]))   # [band page, bit] at 2r
    recs, idx = sizes()
    for k, rs in enumerate(recs):
        b = bytearray()
        for r, n, x, d in rs:
            assert r >> 3 in BANDS and (r + n - 1) >> 3 in BANDS
            x += 8 << 8; d &= 0xFFFF
            b += bytes([d & 0xFF, d >> 8, 2 * r, n, x & 0xFF, x >> 8])
        t[f"R{k}"] = bytes(b)
    t["FT"] = b""                                                   # filled in by build (needs addresses)
    return t, recs, idx


ADDR = {}


def emit_edges(a):
    """Records at I0, count in bank-1 $5A; row table at I1."""
    a.label("edges")
    a.label("ed_rec")
    a.ldm(0x18, 0x1D, ireg=0, bank1=False)                         # slope, 2 row, rows, x
    a.movrr(0x60, 0x1C); a.movrr(0x61, 0x1D); a.movrr(0x52, 0x1B)
    a.label("ed_row")
    a.ldm_ro(0x7A, 0x1A, 2, ireg=1)                                 # band page -> I2 hi, the row's bit -> $7B
    a.movrr0(0x3A, 0x61)                                            # column -> I2 lo
    a.ld_io(0x13, 2, 0); a.xrm0(0x13, 0x7B, 1); a.st_io(0x13, 2, 0)
    a.addm(0x60, 0x18, 2)                                           # x += slope
    a.ad(0x1A, 2)
    a.sb(0x52, 1); a.jmp("ed_row", cc="NZ")
    a.sb(0x5A, 1); a.jmp("ed_rec", cc="NZ")
    a.rtn()


def emit_show(a):
    """Bands 2-5 filled (running XOR along x), sent and cleared. Each half's command starts at its first band
    (third command register: band within the half); bands 0, 1, 6, 7 stay blank from the start."""
    a.label("show")
    for half, bands in ((0, (2, 3)), (1, (4, 5))):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, bands[0] & 3); a.stlem(0x40, 0x42, CMD)
        for band in bands:
            a.ldw(0, 0x4008 + 256 * band); a.ldw(2, 0x4007 + 256 * band); a.ld(0x48, 0); a.ld(0x47, 12)
            a.label(f"sh{band}")
            a.ldm(0x10, 0x17, ireg=0, bank1=False)
            a.xrm0(0x10, 0x48, 1)
            for k in range(1, 8):                                   # $1k ^= $1(k-1), through bank 1
                a.movrr(0x48 + k, 0x10 + k - 1); a.xrm0(0x10 + k, 0x48 + k, 1)
            a.movrr(0x48, 0x17)                                     # carried into the next 8
            a.stlem(0x49, 0x4F, DAT); a.stlem(0x48, 0x48, DAT)      # columns 0-6 are in $49-$4F, 7 in $48
            a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"sh{band}", cc="NZ")
    a.rtn()


def emit_blank(a):
    """The whole LCD blank, once."""
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x47, 48)
        a.label(f"bl{half}"); a.stlem(0x70, 0x77, DAT); a.sb(0x47, 1); a.jmp(f"bl{half}", cc="NZ")


def emit(a, stop):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(2, 0x4207); a.ld(0x46, 4)                                 # bands 2-5 start clear
    a.label("in_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("in_c"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp("in_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("in_b", cc="NZ")
    emit_blank(a)
    a.ld(0x5F, 0)                                                   # frame * 8
    if stop: a.ld(0x5E, stop)
    a.label("A")
    a.ldw(1, ADDR["FT"]); a.movrr0(0x10, 0x5F); a.ldm_ro(0x58, 0x10, 5, ireg=1)
    a.movrr0(0x38, 0x58); a.movrr0(0x10, 0x59); a.movrr(0x78, 0x10)  # I0 = records
    a.ldw(1, ADDR["ROW"])
    a.cal("edges"); a.cal("show")
    a.sb(0x5F, 0xF8); a.movrr0(0x10, 0x5F); a.movrr(0x5D, 0x10); a.sb(0x5D, 8 * FRAMES)     # next frame
    a.jmp("nw", cc="NZ"); a.ld(0x5F, 0)
    a.label("nw")
    if stop:
        a.sb(0x5E, 1); a.jmp("A", cc="NZ")
        a.label("halt"); a.jmp("halt")
    a.label("dl"); a.sb(0x5C, 1); a.jmp("dl", cc="NZ"); a.sb(0x5B, 1); a.jmp("dl", cc="C", neg=True)
    a.jmp("A")
    emit_edges(a); emit_show(a)


def saved_delays():
    f = os.path.join(HERE, "beat-delays.txt")
    return [int(v) for v in open(f).read().split()] if os.path.exists(f) else None


def build(name="rom-mondo-beat", stop=0, delays=None):
    delays = delays or saved_delays()
    t, recs, idx = tables(delays)
    blob = b""
    for k, v in t.items():
        if k != "FT": ADDR[k] = TAB + len(blob); blob += v
    ADDR["FT"] = TAB + len(blob)
    for f in range(FRAMES):
        ad, n = ADDR[f"R{idx[f]}"], len(recs[idx[f]])
        hi, lo = divmod((delays or [1] * FRAMES)[f] - 1, 256)    # delay steps = lo + 1 + 256 hi
        blob += bytes([ad & 0xFF, ad >> 8, n, hi, (lo + 1) & 0xFF, 0, 0, 0])
    a = Asm(CODE); emit(a, stop); code = a.assemble()
    assert CODE + len(code) <= TAB, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (TAB, blob)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), len(blob)


def bench(dst, script, env):
    sc = os.path.join(ROOT, "out", "mondo-beat.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **env)).stderr


def shoot(n):
    from PIL import Image
    dst, _, _, _ = build("rom-mondo-beat-test", stop=n)
    shot = os.path.join(ROOT, "out", "mondo-beat.pgm")
    bench(dst, f"wait 2500\npress AC\nwait {500 + 100 * n}\nscale 1\nshot {shot}\n", {"BENCH_A": "8000", "BENCH_B": "8000"})
    return (np.array(Image.open(shot)) < 128).astype(np.uint8)[:64, :96]


def periods(delays=None, ms=6000):
    """Cycles between frame starts, as the emulator runs (frames 0, 1, .. in turn)."""
    dst, labels, _, _ = build("rom-mondo-beat-test", delays=delays)
    err = bench(dst, f"wait 2500\npress AC\nwait {ms}\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def pace():
    """Delay steps per frame so each frame takes CYCLES: from two runs with different delays."""
    p1, p2 = periods([1] * FRAMES), periods([101] * FRAMES)
    unit = sum(b - a for a, b in zip(p1[:FRAMES], p2[:FRAMES])) / FRAMES / 100
    work = [p1[i] for i in range(FRAMES)]                        # frame k's period with 1 step (runs start at frame 0)
    return [max(1, round((CYCLES - w) / unit) + 1) for w in work], unit, work


def record_gif(path, bars=2):
    """The emulator's screen sampled every 1/13 s (from a 10 ms recording), at the model GIF's exact timing."""
    from PIL import Image
    dst, _, _, _ = build()
    rec = os.path.join(ROOT, "out", "mondo-beat-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    secs = bars * 4 * M.BEAT / M.FPS
    bench(dst, f"wait 2500\npress AC\nwait 1000\nrecord {rec} 10\nwait {int(secs * 1000) + 200}\nrecord off\n",
          {"BENCH_A": "8000", "BENCH_B": "8000"})
    fs = sorted(os.listdir(rec))
    shots = [np.array(Image.open(os.path.join(rec, fs[round(k * 100 / M.FPS)])).convert("L"))
             for k in range(bars * 4 * M.BEAT)]
    M.gif([(s[2::4, 2::4] < 128).astype(np.uint8) for s in shots], path)
    return len(shots)


if __name__ == "__main__":
    _, _, ncode, ntab = build()
    print(f"code {ncode} bytes, tables {ntab} bytes")
    bad = 0
    for n in range(1, FRAMES + 1):
        got = shoot(n); d = int((got != M.frame(n - 1)).sum()); bad += d > 0
        print(f"frame {n}: {d} pixels unlike the model")
    delays, unit, work = pace()
    print(f"delay step {unit:.1f} cycles; work per frame {work}; delays {delays}")
    open(os.path.join(HERE, "beat-delays.txt"), "w").write(" ".join(map(str, delays)) + "\n")
    p = periods(delays)
    print(f"paced: {p[:12]} (target {CYCLES}); mean {sum(p) / len(p):.0f} -> {60 * 910_000 * len(p) / sum(p) / M.BEAT:.2f} bpm")
    build(delays=delays)
    if sys.argv[1:2] == ["gif"]:
        print("recorded", record_gif(os.path.join(HERE, "beat-native.gif")), "frames")

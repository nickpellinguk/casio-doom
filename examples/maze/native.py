"""Step maze, natively: arrow keys walk the Aztec maze of model.py, each view stacked from pre-rendered pieces.

Up steps forward (frames at 1/3 and 2/3 of the step, then the next cell), left and right turn a quarter, down
turns round. Nothing is computed per pixel: a view is the backdrop for its step copied to the frame buffer, then
every piece whose wall is there, far to near, then the buffer to the LCD.

Data (external ROM)
  BG0-2      the floor-and-ceiling backdrop per step: 8 bands x 96 column bytes (LCD bit order)
  P<n>       a piece: [records] then per band it touches [dest lo, dest hi, n, masked] and n bytes, or n pairs
             (keep, ink) when it only covers part of the band: buffer byte = byte & keep | ink
  L<c><f>    per step c and facing f, the pieces far to near: [count] then [cell offset, wall bit, piece lo, hi]
  LLO/LHI    the 12 list addresses; MAZE the map, 16 x 16 cells (y * 16 + x), a cell's byte its walls N E S W
             as bits 1 2 4 8; the 10 x 10 maze sits at (3, 3) with walled cells all round, so any cell within
             sight (6 across, 5 ahead) is a real one or a walled one even when the index wraps
  STEPT/BITT per facing: the index step forward, and the wall bit ahead

    python3 examples/maze/native.py [check] [gif]
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import model as M

CODE, FB = 0x8000, 0x4000
BIT = [8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10]          # LCD bit order: a band's rows 0-7
OX = OY = 3                                         # the maze's corner on the 16 x 16 map
START, FACE0 = (0, 0), 2
STEP = [0xF0, 0x01, 0x10, 0xFF]                     # N E S W as an index step
ADDR = {}


def pad(img):
    """95 x 63 view to the 96 x 64 screen: the last column and row repeated."""
    out = np.zeros((64, 96), bool); out[:63, :95] = img
    out[63] = out[62]; out[:, 95] = out[:, 94]
    return out


def band_bytes(img, b, x0, x1):
    return [sum(BIT[k] for k in range(8) if img[8 * b + k, x]) for x in range(x0, x1)]


def enc_bg(img):
    p = pad(img)
    return bytes(v for b in range(8) for v in band_bytes(p, b, 0, 96))


def enc_piece(m, ink):
    """Records: per band, runs of columns, each [dest lo, dest hi, masked, n8, r] then its bytes. A full run
    (every column covered top to bottom) is n8 blocks of 8 bytes then r bytes; a masked run is n8 blocks of
    8 keep bytes then 8 ink bytes, then r (keep, ink) pairs: buffer byte = byte & keep | ink."""
    mm, pp = pad(m), pad(ink) & pad(m)
    recs = []
    for b in range(8):
        cov = band_bytes(mm, b, 0, 96); inkcol = band_bytes(pp, b, 0, 96)
        kind = ["" if v == 0 else "f" if v == 255 else "m" for v in cov]
        x = 0
        while x < 96:                                   # short full runs ride along in the masked run
            if kind[x] == "f":
                e = x
                while e < 96 and kind[e] == "f": e += 1
                if e - x < 4 and ((x and kind[x - 1] == "m") or (e < 96 and kind[e] == "m")):
                    kind[x:e] = ["m"] * (e - x)
                x = e
            else: x += 1
        x = 0
        while x < 96:
            if not kind[x]: x += 1; continue
            e = x
            while e < 96 and kind[e] == kind[x]: e += 1
            k_ = kind[x]
            n = e - x
            if k_ == "m":                          # whole blocks: padding columns keep everything
                n = -(-n // 8) * 8
                if x + n > 100: x = e - n              # stay inside the band's page (columns -8..103)
            dest = FB + 256 * b + 8 + x - 1
            head = [dest & 255, dest >> 8, int(k_ == "m"), n // 8, n % 8]
            inb = [c for c in range(x, x + n)]
            ink_b = [inkcol[c] if 0 <= c < 96 else 0 for c in inb]
            if head[2] == 0: body = ink_b
            else:
                keep = [255 ^ cov[c] if 0 <= c < 96 else 255 for c in inb]
                body = []
                for k in range(0, n, 8): body += keep[k:k + 8] + ink_b[k:k + 8]
            recs.append(bytes(head + body))
            x = e
    return bytes([len(recs)]) + b"".join(recs)


def maze_map(mz):
    w, h, _ = mz
    t = bytearray([0x0F] * 256)
    for y in range(h):
        for x in range(w):
            t[(y + OY) * 16 + x + OX] = sum(1 << d for d, (dx, dy) in enumerate(M.DIRS) if M.wall(mz, (x, y), (x + dx, y + dy)))
    return bytes(t)


def slot_ref(s, f):
    """(cell offset, wall bit) of a slot's wall seen facing f."""
    fwd, right = STEP[f], STEP[(f + 1) % 4]
    sgn = lambda v: v - 256 if v > 127 else v
    kind, a, dz = s
    if kind == "f": dx, d = a, f
    elif a >= 0: dx, d = a, (f + 1) % 4
    else: dx, d = a + 1, (f + 3) % 4
    return (sgn(fwd) * dz + sgn(right) * dx) & 255, 1 << d


def entries(c, pieces):
    """The pieces for step c, far to near: (slot number, piece name, occluder slot numbers). An occluder is a
    nearer slot whose piece covers all of this one: if its wall is there, this piece is skipped. Up to OCC of
    them, the farthest first."""
    out = [[SLOTS.index(s), PNAME[(STEPS_I[c], s)], pieces[(STEPS_I[c], s)][0]]
           for s in M.slots() if (STEPS_I[c], s) in pieces]
    return [(n, nm, [o[0] for o in out[i + 1:] if not (m & ~o[2]).any()][:OCC]) for i, (n, nm, m) in enumerate(out)]


OCC = 3
STEPS_I = list(M.STEPS)
PNAME = {}


def data():
    bg, pieces = M.build()
    blobs = {f"BG{i}": enc_bg(bg[c]) for i, c in enumerate(STEPS_I)}
    for k, (key, (m, p)) in enumerate(pieces.items()):
        PNAME[key] = f"P{k}"; blobs[f"P{k}"] = enc_piece(m, p)
    SLOTS[:] = sorted({s for (c, s) in pieces}, key=M.slots().index)
    lists = {c: entries(c, pieces) for c in range(3)}
    for c in range(3):
        blobs[f"L{c}"] = bytes(1 + sum(4 + len(oc) for _, _, oc in lists[c]))       # filled in once placed
    for f in range(4):
        blobs[f"F{f}"] = bytes(v for sl in SLOTS for v in slot_ref(sl, f))
    blobs["FLO"] = blobs["FHI"] = bytes(4)
    blobs["LLO"] = blobs["LHI"] = bytes(3)
    blobs["MAZE"] = maze_map(M.make_maze())
    blobs["STEPT"] = bytes(STEP); blobs["BITT"] = bytes([1, 2, 4, 8])
    return blobs, lists


SLOTS = []


def fill_lists(blobs, lists):
    for c, es in lists.items():
        blobs[f"L{c}"] = bytes([len(es)] + [v for n, nm, oc in es
                                            for v in [2 * n, ADDR[nm] & 255, ADDR[nm] >> 8, len(oc)] + [2 * o for o in oc]])
    blobs["LLO"] = bytes(ADDR[f"L{c}"] & 255 for c in range(3)); blobs["LHI"] = bytes(ADDR[f"L{c}"] >> 8 for c in range(3))
    blobs["FLO"] = bytes(ADDR[f"F{f}"] & 255 for f in range(4)); blobs["FHI"] = bytes(ADDR[f"F{f}"] >> 8 for f in range(4))


# ---------------------------------------------------------------- code
POS, FACE0R = 0x20, 0x21                            # bank 0: cell index, facing


def look(a):
    """NZ if slot $13 / 2 has its wall, facing this way (I0 = the facing's slot table, I2 = the map)."""
    a.ldm_ro(0x53, 0x13, 2, ireg=0)                 # $53 cell offset, $54 wall bit
    a.addrr(0x53, POS); a.movrr0(0x17, 0x53); a.movrr0(0x14, 0x54)
    a.ld_ro(0x4D, 0x17, ireg=2); a.andrr(0x4D, 0x14)


def emit(a, stop):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(POS, (START[1] + OY) * 16 + START[0] + OX); a.ld0(FACE0R, FACE0)
    a.cal("view0")
    if stop:                                        # a test build: one view, then hold
        a.label("halt"); a.jmp("halt")
    a.label("keys")
    a.pst("KO", 0x44); a.gst_ki(0x56); a.an(0x56, 0x78); a.jmp("keys", cc="NZ", neg=True)
    a.movrr0(0x18, 0x56)
    a.movrr(0x57, 0x18); a.an(0x57, 0x20); a.jmp("k_up", cc="NZ")
    a.movrr(0x57, 0x18); a.an(0x57, 0x08); a.jmp("k_left", cc="NZ")
    a.movrr(0x57, 0x18); a.an(0x57, 0x10); a.jmp("k_right", cc="NZ")
    a.ad(FACE0R, 2); a.jmp("turned")                  # down: turn round
    a.label("k_left"); a.ad(FACE0R, 3); a.jmp("turned")
    a.label("k_right"); a.ad(FACE0R, 1)
    a.label("turned")
    a.an0(FACE0R, 3)
    a.cal("view0"); a.ld(0x5C, 12); a.cal("dl0"); a.jmp("keys")
    a.label("k_up")                                 # a wall ahead: stay put
    a.ldw(2, ADDR["MAZE"]); a.ld_ro(0x53, POS, ireg=2)
    a.ldw(2, ADDR["BITT"]); a.ld_ro(0x54, FACE0R, ireg=2); a.movrr0(0x23, 0x54); a.andrr(0x53, 0x23)
    a.jmp("keys", cc="NZ")
    a.cal("view1"); a.cal("pause"); a.cal("view2"); a.cal("pause")
    a.ldw(2, ADDR["STEPT"]); a.ld_ro(0x55, FACE0R, ireg=2); a.addrr(0x55, POS); a.movrr0(POS, 0x55)
    a.cal("view0"); a.cal("pause")
    a.jmp("keys")

    a.label("pause")                                # a short breath between frames (~15k cycles)
    a.ld(0x5B, 0); a.ld(0x5C, 2)
    a.label("dl0"); a.ld(0x5B, 0)
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="NZ"); a.sb(0x5C, 1); a.jmp("dl", cc="C", neg=True)
    a.rtn()

    for c in range(3):
        a.label(f"view{c}")
        a.ldw(0, ADDR[f"BG{c}"]); a.cal("copybg")
        a.ldw(1, ADDR["LLO"] + c); a.ld0(0x18, 0); a.ld_ro(0x50, 0x18, ireg=1)
        a.ldw(1, ADDR["LHI"] + c); a.ld_ro(0x51, 0x18, ireg=1)
        a.movrr0(0x39, 0x50); a.movrr0(0x18, 0x51); a.movrr(0x79, 0x18)
        a.jmp("draw")

    a.label("draw")                                 # I1 = the list; I0 = this facing's slot table, I2 = the map
    a.ldw(2, ADDR["FLO"]); a.ld_ro(0x58, FACE0R, ireg=2)
    a.ldw(2, ADDR["FHI"]); a.ld_ro(0x59, FACE0R, ireg=2); a.movrr0(0x24, 0x59)
    a.label("tabs")
    a.movrr0(0x38, 0x58); a.movrr(0x78, 0x24); a.ldw(2, ADDR["MAZE"])
    a.ldm(0x5E, 0x5E, ireg=1)
    a.label("ent")                                  # [2 slot, piece lo, hi, k, k x 2 slot]
    a.ldm(0x13, 0x13, ireg=1, bank1=False)
    a.ldm(0x5A, 0x5B, ireg=1); a.ldm(0x5D, 0x5D, ireg=1)
    look(a); a.jmp("skip", cc="NZ", neg=True)       # no wall here
    a.label("occ")
    a.an(0x5D, 0xFF); a.jmp("drawit", cc="NZ", neg=True)
    a.ldm(0x13, 0x13, ireg=1, bank1=False); a.sb(0x5D, 1)
    look(a); a.jmp("skip", cc="NZ")                 # a nearer wall hides it all
    a.jmp("occ")
    a.label("drawit")
    a.movrr0(0x38, 0x5A); a.movrr0(0x1B, 0x5B); a.movrr(0x78, 0x1B)
    a.cal("piece")
    a.movrr0(0x38, 0x58); a.movrr(0x78, 0x24); a.ldw(2, ADDR["MAZE"])
    a.jmp("nowall")
    a.label("skip"); a.an(0x5D, 0xFF); a.jmp("nowall", cc="NZ", neg=True)
    a.label("sk"); a.ldm(0x13, 0x13, ireg=1, bank1=False); a.sb(0x5D, 1); a.jmp("sk", cc="NZ")
    a.label("nowall")
    a.sb(0x5E, 1); a.jmp("ent", cc="NZ")
    a.jmp("show")

    a.label("piece")                                # I0 = [records] then the records
    a.ldm(0x4C, 0x4C, ireg=0)
    a.label("rec")
    a.ldm(0x3A, 0x3A, ireg=0, bank1=False); a.ldm(0x7A, 0x7A, ireg=0)    # I2 = dest - 1
    a.ldm(0x49, 0x4B, ireg=0)                       # masked, blocks of 8, the rest
    a.an(0x49, 0xFF); a.jmp("masked", cc="NZ")
    a.an(0x4A, 0xFF); a.jmp("f1", cc="NZ", neg=True)
    a.label("f8"); a.ldm(0x60, 0x67, ireg=0); a.stm(0x60, 0x67, ireg=2); a.sb(0x4A, 1); a.jmp("f8", cc="NZ")
    a.label("f1"); a.an(0x4B, 0xFF); a.jmp("recd", cc="NZ", neg=True)
    a.label("f1l"); a.ldm(0x48, 0x48, ireg=0); a.stm(0x48, 0x48, ireg=2); a.sb(0x4B, 1); a.jmp("f1l", cc="NZ")
    a.jmp("recd")
    a.label("masked")
    a.an(0x4A, 0xFF); a.jmp("m1", cc="NZ", neg=True)
    a.label("m8")
    a.ldm(0x60, 0x67, ireg=0); a.ldm(0x68, 0x6F, ireg=0)                 # keep, ink
    a.ldm_io(0x10, 0x17, 2, 1)                                          # the buffer's 8 bytes
    a.andm0(0x10, 0x60, 8); a.orm0(0x10, 0x68, 8); a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.sb(0x4A, 1); a.jmp("m8", cc="NZ")
    a.label("m1"); a.an(0x4B, 0xFF); a.jmp("recd", cc="NZ", neg=True)
    a.label("m1l")
    a.ldm(0x18, 0x19, ireg=0, bank1=False); a.ld_io(0x1A, 2, 1)
    a.movrr(0x48, 0x1A); a.andrr(0x48, 0x18); a.orrr(0x48, 0x19); a.stm(0x48, 0x48, ireg=2)
    a.sb(0x4B, 1); a.jmp("m1l", cc="NZ")
    a.label("recd")
    a.sb(0x4C, 1); a.jmp("rec", cc="NZ")
    a.rtn()

    a.label("copybg")                               # I0 = 768 bytes, band by band, to the buffer
    a.ldw(2, FB + 7); a.ld(0x46, 8)
    a.label("cb_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("cb_c"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("cb_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("cb_b", cc="NZ")
    a.rtn()

    a.label("show")                                 # the buffer to the LCD
    a.ldw(0, FB + 8)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"sh_b{half}"); a.ld0(0x38, 8); a.ld(0x47, 12)
        a.label(f"sh_c{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(f"sh_c{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x46, 1); a.jmp(f"sh_b{half}", cc="NZ")
    a.rtn()


def free_ranges():
    return [list(r) for r in extrom.high_free()] + [[0x1000, 0x4000]]


def place(sizes, start):
    free = [[max(lo, start) if lo <= start < hi else lo, hi] for lo, hi in free_ranges() if hi > start or lo < 0x8000]
    out = {}
    for k in sorted(sizes, key=lambda k: -sizes[k]):
        r = next((r for r in free if r[1] - r[0] >= sizes[k]), None)
        assert r, f"no room for {k} ({sizes[k]} bytes)"
        out[k] = r[0]; r[0] += sizes[k]
    return out


def build(name="rom-maze", stop=0):
    blobs, lists = data()
    for k in blobs: ADDR.setdefault(k, 0)
    for it in range(2):
        a = Asm(CODE); emit(a, stop); code = a.assemble()
        ADDR.update(place({k: len(v) for k, v in blobs.items()}, CODE + len(code)))
        fill_lists(blobs, lists)
    a = Asm(CODE); emit(a, stop); code = a.assemble()
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code)] + [(ADDR[k], v) for k, v in blobs.items()])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), sum(len(v) for v in blobs.values())


def bench(dst, script, env=None):
    sc = os.path.join(ROOT, "out", "maze.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **(env or {"BENCH_A": "0000", "BENCH_B": "0000"}))).stderr


KEYMS = 500                                          # time a key's moves take, with margin


def shoot(keys):
    """The screen after pressing keys (names) in turn."""
    from PIL import Image
    dst, *_ = build()
    shot = os.path.join(ROOT, "out", "maze.pgm")
    body = "".join(f"hold 120\npress {k}\nwait {KEYMS}\n" for k in keys)
    bench(dst, f"wait 2500\npress AC\nwait 800\n{body}scale 1\nshot {shot}\n")
    return (np.array(Image.open(shot)) < 128)[:64, :96]


def ref(keys):
    """The model's screen after the same keys."""
    mz, pos, f = M.make_maze(), START, FACE0
    for k in keys:
        if k == "UP":
            dx, dy = M.DIRS[f]
            if not M.wall(mz, pos, (pos[0] + dx, pos[1] + dy)): pos = (pos[0] + dx, pos[1] + dy)
        else: f = (f + {"LEFT": 3, "RIGHT": 1, "DOWN": 2}[k]) % 4
    bg, pieces = M.build()
    return pad(M.view(mz, pos, f, 0.0, bg, pieces))


def record_gif(keys, path, ms=50):
    from PIL import Image
    dst, *_ = build()
    rec = os.path.join(ROOT, "out", "maze-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    body = "".join(f"hold 120\npress {k}\nwait {KEYMS}\n" for k in keys)
    bench(dst, f"wait 2500\nscale 1\npress AC\nwait 600\nrecord {rec} {ms}\n{body}record off\n")
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    imgs = [Image.fromarray(np.where(np.array(Image.open(os.path.join(rec, fn)).convert("L"))[:64, :96] < 128, 35, 215)
                            .astype(np.uint8)).resize((384, 256), Image.NEAREST) for fn in files]
    keep = [imgs[0]] + [b for a_, b in zip(imgs, imgs[1:]) if np.any(np.array(a_) != np.array(b))]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    for fn in files: os.remove(os.path.join(rec, fn))
    return len(imgs), len(keep)


def walk_keys(n=30):
    """The model's left-wall walk as key presses."""
    out, prev = [], None
    for pos, f, c in M.walk(M.make_maze(), START, FACE0, steps=60):
        if c: continue
        if prev:
            if pos != prev[0]: out.append("UP")
            elif f != prev[1]: out.append("LEFT" if (f - prev[1]) % 4 == 3 else "RIGHT")
        prev = (pos, f)
    return out[:n]


WALK = ["UP", "UP", "LEFT", "UP", "UP", "RIGHT", "UP", "DOWN", "UP", "UP"]

if __name__ == "__main__":
    dst, labels, ncode, ndata = build()
    print(f"code {ncode} bytes, data {ndata} bytes")
    if "check" in sys.argv[1:]:
        for n in range(len(WALK) + 1):
            k = WALK[:n]
            print(k[-1:] or "start", "pixel diffs", int((shoot(k) != ref(k)).sum()), flush=True)
    if "gif" in sys.argv[1:]:
        print("frames", record_gif(walk_keys(), os.path.join(ROOT, "out", "maze-native.gif")))

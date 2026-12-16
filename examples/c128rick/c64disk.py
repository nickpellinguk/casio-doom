"""The C64 + REU video on disk: what the loader reads to rebuild the REU image (c64build.py) on the machine.

Five streams, each a run of frames (frame g against frame g-1, which the loader keeps):
    T  code tokens: the frame's code script (c64gen.py) less its values: write registers, waits, interrupts
    V  code values: the value of each write, in order
    P  sprite shapes: 63 bytes each, column by column, in the order of the script's pointer writes (each one's
       block is its pointer value); the loader drops them into its copy of the bank's sprite area and makes
       the REU copy list (the changed bytes) itself
    S  screen: mirror axis (0: none) and, if any, a 125-byte mask of cells (40 bits a row) that are their
       partner's mirror image (partner column = axis - 1 - column); then the changed bitmap and screen RAM
       bytes: count, (offset 16-bit, length) per run, then the bytes. Applied in that order: runs, then mirrors.
    C  colour RAM (multicolour frames only): runs as above
Each stream is cut, at frame boundaries, into chunks of at most CHUNK bytes, crunched one by one with exomizer
(raw), so the loader can decrunch a chunk into a buffer and work through it. The REU lists the player uses
(changes against two frames back, the bank's own) are the loader's job: reference() here does what it does.

    python3 examples/c128rick/c64disk.py [chunk ...]  -> out/c64/disk/, and the packed sizes
"""
import os, sys, pickle, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c64build as B, c64gen as G, c64pack as C

OUT = os.path.join(C.OUT, "disk")
EXO = os.environ.get("EXOMIZER", "exomizer")
CHUNK = 8192
REV1 = np.array([int(f"{b:08b}"[::-1], 2) for b in range(256)], np.uint8)                       # hires: bits reversed
REV2 = np.array([int("".join(f"{b:08b}"[i:i + 2] for i in (6, 4, 2, 0)), 2) for b in range(256)], np.uint8)  # pairs
MINMIRROR = 8                                                       # cells: fewer is not worth the mask


def runs_list(a, b, gap=4):
    """Bytes of a that differ from b (None: all): count, (offset 16-bit, length) runs, then the bytes."""
    rr = []
    for i0, i1 in B.byte_runs(a, b, gap):
        for o in range(i0, i1, 255): rr.append((o, min(i1, o + 255)))
    out = bytearray(len(rr).to_bytes(2, "little"))
    for i0, i1 in rr: out += i0.to_bytes(2, "little") + bytes([i1 - i0])
    for i0, i1 in rr: out += a[i0:i1].astype(np.uint8).tobytes()
    return bytes(out)


def split_script(sc):
    t, v, i = bytearray(), bytearray(), 0
    while True:
        x = sc[i]; i += 1; t.append(x)
        if x == G.END: return bytes(t), bytes(v)
        v.append(sc[i]); i += 1


def pointer_order(f, sc):
    """The frame's sprites in the order of the script's pointer writes (value = block)."""
    blocks, i = [], 0
    while sc[i] != G.END:
        if 0x30 <= sc[i] < G.WAIT: blocks.append(sc[i + 1])
        i += 2
    by = {s.block: s for s in f["sprites"]}
    assert len(blocks) == len(f["sprites"]) == len(set(blocks)) and set(blocks) == set(by), "pointer writes vs sprites"
    return [by[b] for b in blocks]


def cells(a):
    """9000 screen bytes -> bitmap (25, 40, 8), screen RAM (25, 40)."""
    return a[:8000].reshape(25, 40, 8), a[8000:].reshape(25, 40)


def mirror(new, old, mc):
    """The best axis for this frame's changed cells -> (axis2, mask (25, 40)) or (0, None)."""
    bm, sc = cells(new); obm, osc = cells(old) if old is not None else (None, None)
    changed = np.ones((25, 40), bool) if old is None else (bm != obm).any(-1) | (sc != osc)
    rev = REV2 if mc else REV1; best = (0, None, 0)
    for ax2 in range(20, 61):
        m = np.zeros((25, 40), bool)
        for cx in range(40):
            px = ax2 - 1 - cx
            if 0 <= px < cx: m[:, cx] = (bm[:, cx] == rev[bm[:, px]]).all(-1) & (sc[:, cx] == sc[:, px])
        m &= changed
        if m.sum() > best[2]: best = (ax2, m, int(m.sum()))
    return (best[0], best[1]) if best[2] >= MINMIRROR else (0, None)


def apply_mirror(a, ax2, m, mc):
    bm, sc = cells(a); rev = REV2 if mc else REV1
    for cy, cx in zip(*np.nonzero(m)):
        px = ax2 - 1 - cx; bm[cy, cx] = rev[bm[cy, px]]; sc[cy, cx] = sc[cy, px]


def full(f): return np.concatenate([f["bitmap"].reshape(-1), f["screen"].reshape(-1)]).astype(np.uint8)


def streams(fr):
    """-> per frame dict(T, V, P, S, C)."""
    held = [None, None]; out = []
    for g, f in enumerate(fr):
        held[g % 2] = B.assign_blocks(f, None if g < 2 else held[g % 2])   # the blocks, as the REU build has them
        sc = G.script(f); t, v = split_script(sc)
        p = b"".join(bytes(np.frombuffer(s.data[:63], np.uint8).reshape(21, 3).T.reshape(-1)) for s in pointer_order(f, sc))
        new = full(f); old = full(fr[g - 1]) if g else None; mc = f["mode"] == "multi"
        ax2, m = mirror(new, old, mc)
        tx = new.copy()
        if ax2:                                                      # mirrored cells: not sent (as if unchanged)
            bm, scr = cells(tx); obm, osc = cells(old) if old is not None else (np.zeros_like(bm), np.zeros_like(scr))
            bm[m] = obm[m]; scr[m] = osc[m]
        s = bytes([ax2]) + (np.packbits(m, axis=1).tobytes() if ax2 else b"") + runs_list(tx, old)
        c = b"" if not mc else runs_list(f["colram"].reshape(-1).astype(np.uint8),
                                          None if g == 0 or fr[g - 1]["colram"] is None else fr[g - 1]["colram"].reshape(-1).astype(np.uint8))
        out.append(dict(T=t, V=v, P=p, S=s, C=c))
    return out


def decode_screen(s, prev, mc):
    """The loader's side of S: frame g from frame g-1 (None: zeros) -> (frame, bytes read)."""
    a = np.zeros(9000, np.uint8) if prev is None else prev.copy()
    ax2 = s[0]; i = 1; m = None
    if ax2: m = np.unpackbits(np.frombuffer(s[1:126], np.uint8).reshape(25, 5), axis=1).astype(bool); i = 126
    n = int.from_bytes(s[i:i + 2], "little"); i += 2; d = i + 3 * n
    for k in range(n):
        o = int.from_bytes(s[i + 3 * k:i + 3 * k + 2], "little"); l = s[i + 3 * k + 2]
        a[o:o + l] = np.frombuffer(s[d:d + l], np.uint8); d += l
    if ax2: apply_mirror(a, ax2, m, mc)
    return a, d


def chunks(units, size):
    out, cur = [], b""
    for u in units:
        if cur and len(cur) + len(u) > size: out.append(cur); cur = b""
        cur += u
    return out + [cur] if cur else out


def exo(data, path):
    open(path + ".bin", "wb").write(data)
    subprocess.run([EXO, "raw", "-q", "-o", path + ".exo", path + ".bin"], check=True)
    return os.path.getsize(path + ".exo")


def main():
    os.makedirs(OUT, exist_ok=True)
    fr = pickle.load(open(os.path.join(C.OUT, "frames.pkl"), "rb"))
    P = streams(fr)
    prev = None                                                      # the screens decode back to the frames
    for g, (f, p) in enumerate(zip(fr, P)):
        a, n = decode_screen(p["S"], prev, f["mode"] == "multi")
        assert n == len(p["S"]) and (a == full(f)).all(), f"screen {g}"
        prev = a
    raw = {k: sum(len(p[k]) for p in P) for k in "TVPSC"}
    print("raw KB:", {k: v // 1024 for k, v in raw.items()}, "; mirrored frames", sum(p["S"][0] > 0 for p in P), flush=True)
    for ch in [int(a) for a in sys.argv[1:]] or [CHUNK]:
        tot = {}
        for k in "TVPSC":
            cs = chunks([p[k] for p in P], ch)
            tot[k] = sum(exo(c, os.path.join(OUT, f"{k}{i:03d}")) for i, c in enumerate(cs))
        print(f"chunks of {ch}: {sum(tot.values()) // 1024} KB packed", {k: v // 1024 for k, v in tot.items()}, flush=True)


if __name__ == "__main__":
    main()


# ---- the loader, in Python: what c64load.s does, from the streams to the REU image ----
SPR0 = 0x0400                                                       # sprite area in the bank (blocks 16-127)
SPRLEN = 0x1C00


def op_runs(a, b, gap=4):
    """Runs of bytes where a differs from b (None: all), gaps of up to `gap` bridged -> [(start, end)]."""
    return [tuple(r) for r in B.byte_runs(a, b, gap)]


def pieces(runs, cut=()):
    """Runs cut into ops of at most 127 bytes, and at the offsets in cut."""
    out = []
    for i0, i1 in runs:
        edges = sorted({i0, i1} | {c for c in cut if i0 < c < i1})
        for a, z in zip(edges, edges[1:]):
            for o in range(a, z, 127): out.append((o, min(z, o + 127)))
    return out


def oplist(items):
    """[(dest, io, bytes)] -> the REU list: count, (dest, length | io << 7) each, then the bytes."""
    b = bytearray(len(items).to_bytes(2, "little"))
    for d, io, data in items: b += d.to_bytes(2, "little") + bytes([len(data) | (0x80 if io else 0)])
    for _, _, data in items: b += data
    return bytes(b)


def frame_lists(P):
    """The REU lists of every frame from the streams -> per frame dict(S, X, C, F, K, first), as the loader makes them."""
    N = len(P); out = [dict() for _ in range(N)]
    # code pass: T, V -> K, first line, mode, sprite blocks
    mode, blocks = [], []
    for g, p in enumerate(P):
        sc = bytearray(); vi = 0
        for t in p["T"]:
            sc.append(t)
            if t < G.WAIT or t in (G.WAIT, G.IRQ): sc.append(p["V"][vi]); vi += 1
        sc = bytes(sc)
        bank = (0x4000, 0xC000)[g % 2]; code = G.gen(sc, B.CODEBUF[g % 4], bank)
        out[g]["K"] = oplist([(B.CODEBUF[g % 4] + a, False, code[a:z]) for a, z in pieces([(0, len(code))])])
        i, first, bl, multi = 0, None, [], False
        while sc[i] != G.END:
            if sc[i] == G.IRQ and first is None: first = sc[i + 1]
            if 0x30 <= sc[i] < G.WAIT: bl.append(sc[i + 1])
            if sc[i] == 0x16 and sc[i + 1] == 0xD8: multi = True
            i += 2
        out[g]["first"] = first if first is not None else 251; mode.append(multi); blocks.append(bl)
    # sprite pass: P -> X (against the bank's sprite area two frames back)
    area = [np.zeros(SPRLEN, np.uint8), np.zeros(SPRLEN, np.uint8)]
    for g, p in enumerate(P):
        old = area[g % 2]; new = old.copy(); bank = (0x4000, 0xC000)[g % 2]
        for k, blk in enumerate(blocks[g]):
            shape = np.frombuffer(p["P"][63 * k:63 * k + 63], np.uint8).reshape(3, 21).T.reshape(-1)
            new[(blk - 16) * 64:(blk - 16) * 64 + 63] = shape; new[(blk - 16) * 64 + 63] = 0
        if g < 2: rr = pieces([(0, SPRLEN)], cut=(0x1000 - SPR0,))        # first time round: the whole area
        else:                                                        # then each block written, on its own
            rr = []
            for blk in blocks[g]:
                o = (blk - 16) * 64
                rr += [(o + a, o + z) for a, z in pieces(op_runs(new[o:o + 64], old[o:o + 64]))]
        out[g]["X"] = oplist([(bank + SPR0 + a, bank == 0xC000 and bank + SPR0 + a >= 0xD000, new[a:z].tobytes()) for a, z in rr])
        area[g % 2] = new
    # screen pass: S -> S (against two frames back, round the loop), F for frames 0 and 1
    frames = []; prev = None
    for g, p in enumerate(P):
        prev, _ = decode_screen(p["S"], prev, mode[g]); frames.append(prev)
    for g in range(N):
        bank = (0x4000, 0xC000)[g % 2]; new = frames[g]; old = frames[g - 2]
        items = []
        for base, lo, hi in ((0x2000, 0, 8000), (0, 8000, 9000)):
            for a, z in pieces(op_runs(new[lo:hi], old[lo:hi])): items.append((bank + base + a, False, new[lo + a:lo + z].tobytes()))
        out[g]["S"] = oplist(items)
        if g < 2:
            out[g]["F"] = oplist([(bank + base + a, False, new[lo + a:lo + z].tobytes())
                                  for base, lo, hi in ((0x2000, 0, 8000), (0, 8000, 9000)) for a, z in pieces([(0, hi - lo)])])
    # colour pass: C -> C (against the frame before, as the flip writes it)
    cr = None
    for g, p in enumerate(P):
        if not mode[g]: cr = None; continue
        n = len(p["C"]); a = np.zeros(1000, np.uint8) if cr is None else cr.copy()
        cnt = int.from_bytes(p["C"][:2], "little"); d = 2 + 3 * cnt
        for k in range(cnt):
            o = int.from_bytes(p["C"][2 + 3 * k:4 + 3 * k], "little"); l = p["C"][4 + 3 * k]
            a[o:o + l] = np.frombuffer(p["C"][d:d + l], np.uint8); d += l
        out[g]["C"] = oplist([(0xD800 + x, False, a[x:z].tobytes()) for x, z in pieces(op_runs(a, cr))])
        cr = a
    return out


TABLE16 = 160 * 16                                                  # the player's table: 16 bytes a frame (room for 160)
FIELDS = (("S", 0), ("X", 3), ("C", 6), ("F", 10), ("K", 13))
FIELDS_OFF = dict(FIELDS)
ORDER = "KXCFS"                                                     # the REU grouped by kind: S last, its room the loader's scratch


def layout(L):
    """Addresses in the REU for every list (none straddling 512 KB: the REU's counter does not carry) -> table, size,
    and where the screen lists start (F then S: the loader's scratch until its screen pass). The first half is filled
    from the code, sprite and colour lists in order, each that fits; the rest follow in the second half."""
    table = bytearray(TABLE16)
    items = [(g, name) for name in "KXC" for g, l in enumerate(L) if name in l and l[name] and l[name][:2] != b"\0\0"]
    late = [(g, name) for name in "FS" for g, l in enumerate(L) if name in l and l[name] and l[name][:2] != b"\0\0"]
    at = TABLE16; rest = []

    def put(g, name):
        nonlocal at
        table[g * 16 + FIELDS_OFF[name]:g * 16 + FIELDS_OFF[name] + 3] = at.to_bytes(3, "little")
        L[g][name + "@"] = at; at += len(L[g][name])

    for g, name in items:
        if at + len(L[g][name]) <= B.HALF: put(g, name)
        else: rest.append((g, name))
    at = B.HALF
    for g, name in rest: put(g, name)
    start = {"S": at}
    for g, name in late: put(g, name)
    for g, l in enumerate(L): table[g * 16 + 9] = l["first"]
    return bytes(table), at, start


def reference(P):
    """The REU image the loader makes."""
    L = frame_lists(P); table, size, _ = layout(L)
    assert size <= 1 << 20, size
    reu = bytearray(1 << 20); reu[:len(table)] = table
    for l in L:
        for name, _ in FIELDS:
            if name + "@" in l: reu[l[name + "@"]:l[name + "@"] + len(l[name])] = l[name]
    return bytes(reu), size


# ---- the disk: streams crunched for the loader's 16 KB window, the loader, the player, a 1571 image ----
WINDOW = 16384
DISK = os.path.join(C.OUT, "rick.d71")


DIRTRACK = ("TAB", "C")                                            # files put in track 18's spare sectors


def dirtrack(path, files):
    """Files into the directory track's unused sectors (2-18: a one-sector directory leaves them free), as SEQ
    files in the directory and used in the BAM. The fast loader follows any sector chain."""
    d = bytearray(open(path, "rb").read()); T18 = 357 * 256
    sec = lambda s: T18 + s * 256
    order = [2 + (3 * i) % 17 for i in range(17)]                   # interleave 3
    free = list(order); bam = sec(0) + 4 + 4 * 17
    dirs = sec(1)
    for name, data in files:
        chunks = [data[i:i + 254] for i in range(0, len(data), 254)]
        assert len(chunks) <= len(free), "track 18 full"
        mine = [free.pop(0) for _ in chunks]
        for i, (s, c) in enumerate(zip(mine, chunks)):
            nxt = (18, mine[i + 1]) if i + 1 < len(mine) else (0, len(c) + 1)
            d[sec(s):sec(s) + 256] = bytes(nxt) + c + bytes(254 - len(c))
            d[bam + 1 + s // 8] &= ~(1 << (s % 8)) & 255; d[bam] -= 1
        e = next(dirs + 32 * k for k in range(8) if d[dirs + 32 * k + 2] == 0)
        assert d[sec(1)] == 0, "one directory sector"
        d[e + 2:e + 5] = bytes((0x81, 18, mine[0]))
        d[e + 5:e + 21] = name.encode() + b"\xa0" * (16 - len(name))
        d[e + 30:e + 32] = len(chunks).to_bytes(2, "little")
    open(path, "wb").write(bytes(d))


def crunch(data, path):
    open(path + ".bin", "wb").write(data)
    subprocess.run([EXO, "raw", "-q", "-P0", "-c", "-m", str(WINDOW), "-o", path, path + ".bin"], check=True)
    return os.path.getsize(path)


def disk():
    os.makedirs(OUT, exist_ok=True)
    fr = pickle.load(open(os.path.join(C.OUT, "frames.pkl"), "rb"))
    P = streams(fr); L = frame_lists(P); table, size, start = layout(L)
    reu, _ = reference(P)
    open(os.path.join(OUT, "ref.reu"), "wb").write(reu)
    for l in L:                                                      # the loader's buffers
        for name, _ in FIELDS:
            if name in l and l[name]: assert int.from_bytes(l[name][:2], "little") <= 255, (name, "ops")
    for p in P:
        assert int.from_bytes(p["S"][1 + 125 * (p["S"][0] > 0):][:2], "little") <= 1365
        assert not p["C"] or int.from_bytes(p["C"][:2], "little") <= 340
        assert len(p["T"]) <= 512
    T = b"".join(p["T"] for p in P)
    tscr = start["S"]
    assert tscr // B.HALF == (tscr + len(T) + 512) // B.HALF and tscr + len(T) + 512 <= size
    files = dict(TAB=table, T=T, V=b"".join(p["V"] for p in P), P=b"".join(p["P"] for p in P),
                 S=b"".join(p["S"] for p in P), C=b"".join(p["C"] for p in P))
    sizes = {k: crunch(v, os.path.join(OUT, k)) for k, v in files.items()}
    pstart = 2061                                                    # the player's SYS, crunched or not
    subprocess.run([EXO, "sfx", "2061", "-q", "-o", os.path.join(OUT, "play.prg"), os.path.join(C.OUT, "rick64.prg")], check=True)
    subprocess.run(["cl65", "-t", "none", "-C", os.path.join(HERE, "c64drive.cfg"), "-o", os.path.join(OUT, "drive.bin"),
                    os.path.join(HERE, "c64drive.s")], check=True)
    with open(os.path.join(OUT, "loader.inc"), "w") as f:
        f.write(f"NFRAMES = {len(P)}\nTABLEN = {len(table)}\nTLEN = {len(T)}\nTSCR = ${tscr:06X}\nPSTART = {pstart}\n")
        f.write("WINHI = $80\nWINLEN = ${:02X}\n".format(WINDOW >> 8))
        for k, v in sizes.items(): f.write(f"SZ{k} = {v}\n")
        f.write(f"SZPLAY = {os.path.getsize(os.path.join(OUT, 'play.prg'))}\n")
    subprocess.run(["cl65", "-t", "none", "-C", os.path.join(HERE, "c64load.cfg"), "--asm-include-dir", OUT, "--bin-include-dir", OUT,
                    "-o", os.path.join(OUT, "rick"), "-g", "-Ln", os.path.join(OUT, "load.lbl"),
                    os.path.join(HERE, "c64load.s"), os.path.join(HERE, "c64gen.s"), os.path.join(HERE, "exostreamdecr1.s")], check=True)
    subprocess.run([EXO, "sfx", "2061", "-q", "-o", os.path.join(OUT, "rick.prg"), os.path.join(OUT, "rick")], check=True)
    if os.path.exists(DISK): os.remove(DISK)
    cmd = ["c1541", "-format", "rick,64", "d71", DISK, "-write", os.path.join(OUT, "rick.prg"), "rick"]
    for k in files:
        if k not in DIRTRACK: cmd += ["-write", os.path.join(OUT, k), k.lower() + ",s"]
    cmd += ["-write", os.path.join(OUT, "play.prg"), "play"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    dirtrack(DISK, [(k, open(os.path.join(OUT, k), "rb").read()) for k in DIRTRACK])
    print("packed:", {k: v for k, v in sizes.items()}, "total", sum(sizes.values()), "bytes")
    print(subprocess.run(["c1541", DISK, "-dir"], capture_output=True, text=True).stdout)

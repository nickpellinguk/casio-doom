"""Build the 128K Spectrum player: VQ-encode out/zx/rick.scrs (zxvq), pack it (lzpack), lay it out over the
banks, assemble zxplayer.asm (pasmo) and write a 128K .z80. Then run the player in a Z80 emulator (the `z80`
module, with 128K paging) and check every frame it draws against the encoder's own decode.

    python3 examples/zxrick/zxz80.py            -> out/zx/rick128.z80
"""
import os, sys, subprocess, struct
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import zxvq, lzpack

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "out", "zx")
K = 2048                                  # 16 KB of codebook: exactly bank 0
BUFLEN = 0x1400                           # unpacked stream chunk buffer at $8400; packed data from $9800 to $BFFF
DATA_BANKS = [1, 3, 4, 6, 7]


def words(st):
    """zxvq's (skip byte, 2-byte code) stream -> the player's 16-bit words (see zxplayer.asm)."""
    o = bytearray(); i = 0; pend = 0
    w = lambda v: o.extend((v & 255, v >> 8))
    while True:
        s = st[i]; i += 1
        if s == 254: break
        if s == 255: pend += 255; continue
        s += pend; pend = 0
        code = st[i] | st[i + 1] << 8; i += 2
        if code == 0x4000: w(0x4000 | s); continue
        while s > 7:
            k = min(s, 255); w(0xC000 | k); s -= k
        w((code & 0x8000) | s << 11 | (code & 0x7FF))
    w(0xFFFF)
    return bytes(o)


def build():
    r = zxvq.encode(K)
    book, base, shot, frames = r["book"], r["base"], r["shot"], r["frames"]
    W = [words(f) for f in frames]
    assert max(map(len, W)) <= BUFLEN
    blocks = []                                                       # (kind, packed, nframes)
    for n in sorted(base):
        bb, ba = base[n]; blocks.append((1, lzpack.pack(bb.tobytes() + ba.tobytes()), 0))
        fr = list(np.flatnonzero(shot == n)); cur = []
        for k in fr + [None]:
            if k is None or sum(map(len, (W[j] for j in cur))) + len(W[k]) > BUFLEN:
                blocks.append((2, lzpack.pack(b"".join(W[j] for j in cur)), len(cur))); cur = []
            if k is not None: cur.append(k)
    # first fit, in order, into bank 2's spare top and the data banks
    regions = [[0, 0x8400 + BUFLEN, 0xC000]] + [[b, 0xC000, 0x10000] for b in DATA_BANKS]
    mem = {b: bytearray(16384) for b in range(8)}
    place = {}
    for j in sorted(range(len(blocks)), key=lambda j: -len(blocks[j][1])):   # best fit, largest first
        data = blocks[j][1]
        fit = [reg for reg in regions if reg[2] - reg[1] >= len(data)]
        if not fit:
            raise SystemExit(f"out of memory: {sum(len(d) for _, d, _ in blocks)} B of packed data, a {len(data)} B block left over")
        reg = min(fit, key=lambda r_: r_[2] - r_[1])
        bank, addr = reg[0], reg[1]
        tgt = 2 if bank == 0 else bank; off = addr - (0x8000 if bank == 0 else 0xC000)
        mem[tgt][off:off + len(data)] = data; reg[1] += len(data); place[j] = (bank, addr)
    script = [(kind, *place[j], nf) for j, (kind, _, nf) in enumerate(blocks)]
    mem[0][:K * 8] = book.tobytes()
    assert all(len(b) == 16384 for b in mem.values())
    used = sum(len(d) for _, d, _ in blocks)
    free = sum(r_[2] - r_[1] for r_ in regions)
    print(f"packed data {used} B in {len(blocks)} blocks; {free} B free; codebook {K * 8} B")

    inc = []
    for kind, bank, addr, nf in script:
        inc.append(f"        defb {kind}, {bank}\n        defw ${addr:04X}" + (f"\n        defb {nf}" if kind == 2 else ""))
    inc.append("        defb 0")
    open(os.path.join(HERE, "zxplayer_script.inc"), "w").write("\n".join(inc) + "\n")
    binp = os.path.join(OUT, "zxplayer.bin"); sym = os.path.join(OUT, "zxplayer.sym")
    subprocess.run(["pasmo", "--bin", "--alocal", os.path.join(HERE, "zxplayer.asm"), binp, sym], check=True, cwd=HERE)
    code = open(binp, "rb").read()                                   # $8000 .. code_end, then the irq at $7D7D
    S = {}
    for line in open(sym):
        p = line.split()
        if len(p) >= 3 and p[1] == "EQU": S[p[0]] = int(p[2].rstrip("H"), 16)
    assert S["code_end"] <= 0x8400, hex(S["code_end"])
    mem[2][:S["code_end"] - 0x8000] = code[:S["code_end"] - 0x8000]
    mem[5][0x7D7D - 0x4000:0x7D7D - 0x4000 + 12] = bytes.fromhex("F53A" + f"{S['tick'] & 255:02X}{S['tick'] >> 8:02X}" + "3C32" + f"{S['tick'] & 255:02X}{S['tick'] >> 8:02X}" + "F1FBED4D")
    assert all(len(b) == 16384 for b in mem.values())
    return mem, S, r["out"]


def z80snap(mem, S, path):
    """128K .z80 (version 3, uncompressed pages): Spectrum 128, bank 0 paged, PC = start, interrupts off."""
    h = bytearray(30)
    h[8:10] = struct.pack("<H", 0x7D70)                 # SP
    h[12] = 0x00                                        # border 0, uncompressed (v1 flag ignored in v3)
    h[29] = 1                                           # IM 1 until the player sets IM 2
    x = bytearray(54)
    x[0:2] = struct.pack("<H", S["start"])              # PC
    x[2] = 4                                            # hardware: 128K
    x[3] = 0x10                                         # last OUT to $7FFD
    x[20] = 0xFF                                        # (sound chip registers etc. left zero)
    pages = b"".join(struct.pack("<HB", 0xFFFF, b + 3) + bytes(mem[b]) for b in range(8))
    open(path, "wb").write(bytes(h) + struct.pack("<H", 54) + bytes(x) + pages)


def emulate(mem, S, want):
    """Run the player with 128K paging; at each frame's end compare the screen with the encoder's decode."""
    import z80
    m = z80.Z80Machine()
    banks = {b: bytearray(mem[b]) for b in range(8)}
    m.set_memory_block(0x4000, bytes(banks[5])); m.set_memory_block(0x8000, bytes(banks[2]))
    m.set_memory_block(0xC000, bytes(banks[0])); cur = [0]

    def out(port, value):
        if port & 0x8002 == 0:
            banks[cur[0]][:] = m.memory[0xC000:0x10000]
            cur[0] = value & 7; m.set_memory_block(0xC000, bytes(banks[cur[0]]))
    m.set_output_callback(out)
    m.pc = S["start"]
    m.set_breakpoint(S["framedone"]); m.set_breakpoint(S["wait"])
    k = 0; bad = 0
    while k < len(want):
        m.ticks_to_stop = 10 ** 8
        m.run()
        if m.pc == S["wait"]:
            m.memory[S["tick"]] = 4
            m.step_over_breakpoint()
            continue
        if m.pc == S["framedone"]:
            scr = bytes(m.memory[0x4000:0x5B00])
            if scr != want[k]:
                bad += 1
                if bad < 4: print("frame", k + 1, "differs in", sum(a != b for a, b in zip(scr, want[k])), "bytes")
            k += 1
            m.step_over_breakpoint()
            continue
        spins = locals().get("spins", 0) + 1                      # a frame-tick or tick-limit stop: carry on
        if spins > 10 ** 6: raise SystemExit(f"stuck at {m.pc:04X}")
    print(f"emulated {k} frames, {bad} differ from the encoder's decode")
    return bad


if __name__ == "__main__":
    mem, S, want = build()
    path = os.path.join(OUT, "rick128.z80"); z80snap(mem, S, path); print("->", path)
    emulate(mem, S, want)

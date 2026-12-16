"""The C64 + REU video on disk: what the loader reads to rebuild the REU image (c64build.py) on the machine.

Per frame, four parts (frame g against frame g-1, which the loader has in RAM):
    code     the frame's code script (c64gen.py); the loader assembles it (c64gen.s)
    sprites  every sprite's shape, 63 bytes stored column by column, in the order of the script's pointer
             writes (so each one's block is its pointer value): the loader drops them into its copy of the
             bank's sprite area and works out the REU copy list (the changed bytes) itself
    screen   the bitmap and screen RAM bytes that changed: count, then (offset 16-bit, length) and the bytes
    colour   the same for colour RAM (multicolour frames), if any
The REU lists the player uses (changes against two frames back, the bank's own) are made by the loader.

    python3 examples/c128rick/c64disk.py   -> out/c64/disk/*.bin, and their sizes packed with exomizer
"""
import os, sys, pickle, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c64build as B, c64gen as G, c64pack as C

OUT = os.path.join(C.OUT, "disk")
EXO = os.environ.get("EXOMIZER", "exomizer")


def runs_list(a, b, base=0, gap=4):
    """Changed bytes of a against b (None: all): count, (offset, length) pairs, then the bytes."""
    rr = []
    for i0, i1 in B.byte_runs(a, b, gap):
        for o in range(i0, i1, 255): rr.append((o, min(i1, o + 255)))
    out = bytearray(len(rr).to_bytes(2, "little"))
    for i0, i1 in rr: out += (base + i0).to_bytes(2, "little") + bytes([i1 - i0])
    for i0, i1 in rr: out += a[i0:i1].astype(np.uint8).tobytes()
    return bytes(out)


def pointer_order(f, sc):
    """The frame's sprites in the order of the script's pointer writes (value = block)."""
    blocks, i = [], 0
    while sc[i] != G.END:
        t = sc[i]
        if t < G.WAIT and t >= 0x30: blocks.append(sc[i + 1])
        i += 2
    by = {s.block: s for s in f["sprites"]}
    assert len(blocks) == len(f["sprites"]) == len(set(blocks)) and set(blocks) == set(by), "pointer writes vs sprites"
    return [by[b] for b in blocks]


def parts(fr):
    """-> per frame dict(code, sprites, screen, colour)."""
    held = [None, None]; out = []
    for g, f in enumerate(fr):
        held[g % 2] = B.assign_blocks(f, None if g < 2 else held[g % 2])   # the blocks, as the REU build has them
        sc = G.script(f)
        spr = b"".join(bytes(np.frombuffer(s.data[:63], np.uint8).reshape(21, 3).T.reshape(-1)) for s in pointer_order(f, sc))
        full = lambda h: np.concatenate([h["bitmap"].reshape(-1), h["screen"].reshape(-1)]).astype(np.uint8)
        screen = runs_list(full(f), full(fr[g - 1]) if g else None)
        colour = b"" if f["colram"] is None else runs_list(
            f["colram"].reshape(-1).astype(np.uint8),
            None if g == 0 or fr[g - 1]["colram"] is None else fr[g - 1]["colram"].reshape(-1).astype(np.uint8))
        out.append(dict(code=sc, sprites=spr, screen=screen, colour=colour))
    return out


def exo(data, name, window=None):
    """exomizer raw size (the stream decruncher keeps the last `window` bytes)."""
    src = os.path.join(OUT, name + ".bin"); open(src, "wb").write(data)
    cmd = [EXO, "raw", "-q", "-o", os.path.join(OUT, name + ".exo")]
    if window: cmd += ["-m", str(window)]
    subprocess.run(cmd + [src], check=True)
    return os.path.getsize(os.path.join(OUT, name + ".exo"))


def main():
    os.makedirs(OUT, exist_ok=True)
    fr = pickle.load(open(os.path.join(C.OUT, "frames.pkl"), "rb"))
    P = parts(fr)
    streams = {k: b"".join(p[k] for p in P) for k in ("code", "sprites", "screen", "colour")}
    inter = b"".join(p["code"] + p["sprites"] + p["screen"] + p["colour"] for p in P)
    print("raw:", {k: len(v) // 1024 for k, v in streams.items()}, "KB; all", len(inter) // 1024, "KB")
    for w in [int(a) for a in sys.argv[1:]] or [None, 32768, 16384]:
        sep = {k: exo(v, f"{k}-{w}", w) for k, v in streams.items()}
        one = exo(inter, f"all-{w}", w)
        print(f"window {w or 'unlimited'}: separate {sum(sep.values()) // 1024} KB {({k: v // 1024 for k, v in sep.items()})}; "
              f"interleaved by frame {one // 1024} KB", flush=True)


if __name__ == "__main__":
    main()

"""Shots 1-10 of the sprite puppet as real VIC-II screens, packed for a C128 player.

Step 1 (this file): every frame of out/c128/seq{shot}{tag}.npy (as c128seq.py joins them) becomes a legal screen:
    shots 1-7  hires bitmap: per 8x8 cell two colours (screen RAM: ink << 4 | paper)
    shots 8-10 multicolour bitmap: per 4x8 cell black + three colours (screen RAM two, colour RAM one)
Each shot opens on a key screen and then changes only the cells that differ from the screen before.
Key screens are stored by halves where the picture is left-right symmetric: a cell that is the mirror image of its
partner across the shot's axis is not stored, the player draws it by flipping its partner (bytes bit-reversed
through a 256-byte table; for multicolour, pixel pairs reversed).

    python3 c128build.py      -> out/c128/c128/rick.reu (1750 REU image, 512 KB) and rick128.prg (c128play.s)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128seq as SQ

OUT = os.path.join(M.OUT, "c128")
LAB = None


def lab():
    global LAB
    if LAB is None:
        import cv2
        LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return LAB


def indices(rgb):
    d = ((rgb[:, :, None, :].astype(int) - M.PAL[None, None].astype(int)) ** 2).sum(-1)
    return d.argmin(-1)


def hires(img):
    """200x320 palette indices -> (bitmap 8000 bytes, screen 1000 bytes, shown 200x320)."""
    L = lab(); D = ((L[:, None] - L[None]) ** 2).sum(-1) ** 0.5
    bm = np.zeros((25, 40, 8), np.uint8); sc = np.zeros((25, 40), np.uint8); shown = np.zeros_like(img)
    for cy in range(25):
        for cx in range(40):
            c = img[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]
            cols = np.unique(c)
            if len(cols) == 1: ink = paper = int(cols[0])
            else:
                best = None
                for i, a in enumerate(cols):
                    for b in cols[i + 1:]:
                        e = np.minimum(D[c, a], D[c, b]).sum()
                        if best is None or e < best[0]: best = (e, int(a), int(b))
                _, ink, paper = best
            bits = D[c, ink] < D[c, paper]
            bm[cy, cx] = np.packbits(bits, axis=1)[:, 0]
            sc[cy, cx] = ink << 4 | paper
            shown[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = np.where(bits, ink, paper)
    return bm, sc, None, shown


def multi(img, bgc=M.BLACK):
    """Multicolour: fat pixels (left of each pair), per 4x8 cell bg + three -> bitmap, screen, colour RAM, shown."""
    L = lab(); D = ((L[:, None] - L[None]) ** 2).sum(-1) ** 0.5
    f = img[:, 0::2]
    bm = np.zeros((25, 40, 8), np.uint8); sc = np.zeros((25, 40), np.uint8); cr = np.zeros((25, 40), np.uint8)
    shown = np.zeros_like(img)
    for cy in range(25):
        for cx in range(40):
            c = f[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4]
            cnt = np.bincount(c.ravel(), minlength=16); cnt[bgc] = 0
            have = [int(k) for k in np.argsort(-cnt)[:3] if cnt[k]]
            have += [bgc] * (3 - len(have))
            opts = [bgc] + have                                     # bit pairs 00 bg, 01 scr hi, 10 scr lo, 11 colour
            code = np.argmin(np.stack([D[c, o] for o in opts]), 0)
            v = (code[:, 0] << 6 | code[:, 1] << 4 | code[:, 2] << 2 | code[:, 3]).astype(np.uint8)
            bm[cy, cx] = v; sc[cy, cx] = opts[1] << 4 | opts[2]; cr[cy, cx] = opts[3]
            shown[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = np.repeat(np.array(opts)[code], 2, 1)
    return bm, sc, cr, shown


REV1 = np.array([int(f"{b:08b}"[::-1], 2) for b in range(256)], np.uint8)                 # hires: bits reversed
REV2 = np.array([int("".join(f"{b:08b}"[i:i + 2] for i in (6, 4, 2, 0)), 2) for b in range(256)], np.uint8)   # pairs


def mirror_saving(bm, sc, cr, mc):
    """Best axis (in cells, as 2 x axis) for the key screen: cells equal to their partner flipped -> (axis2, saved)."""
    rev = REV2 if mc else REV1
    best = (0, 0, None)
    for ax2 in range(20, 61):                                       # partner of column cx: ax2 - 1 - cx
        same = np.zeros((25, 40), bool)
        for cx in range(40):
            px = ax2 - 1 - cx
            if not 0 <= px < 40 or px >= cx: continue               # each pair counted once, on its right cell
            eq = (bm[:, cx] == rev[bm[:, px]]).all(-1) & (sc[:, cx] == sc[:, px])
            if cr is not None: eq &= cr[:, cx] == cr[:, px]
            same[:, cx] = eq
        if same.sum() > best[1]: best = (ax2, int(same.sum()), same)
    return best


BITMAP, SCREEN, COLOUR = 0xA000, 0x8000, 0xD800                    # VIC bank 2; colour RAM in I/O
MIRROR, MODE = 0x8000, 0x4000                                       # op flags in the length word
REU_SIZE = 512 * 1024


def ops_for(new, old, mc, mirrored=None):
    """One frame -> (ops, data): ops are (dest, length) DMA copies REU -> C128 in data order, merging runs of changed
    cells in a character row across gaps of one cell; mirror ops (cell, partner) are done by the CPU afterwards."""
    bm, sc, cr = new[:3]
    ch = np.ones((25, 40), bool) if old is None else ((old[0] != bm).any(-1) | (old[1] != sc) | (
        (old[2] != cr) if mc else False))
    if mirrored is not None: ch &= ~mirrored[0]
    ops, data = [], bytearray()
    for cy in range(25):
        xs = np.nonzero(ch[cy])[0]
        runs = []
        for x in xs:
            if runs and x - runs[-1][1] <= 2: runs[-1][1] = x + 1
            else: runs.append([x, x + 1])
        for x0, x1 in runs:
            ops.append((BITMAP + cy * 320 + x0 * 8, (x1 - x0) * 8)); data += bm[cy, x0:x1].tobytes()
            ops.append((SCREEN + cy * 40 + x0, x1 - x0)); data += sc[cy, x0:x1].tobytes()
            if mc: ops.append((COLOUR + cy * 40 + x0, x1 - x0)); data += cr[cy, x0:x1].tobytes()
    if mirrored is not None:
        same, ax2 = mirrored
        for cy, cx in zip(*np.nonzero(same)):
            ops.append((cy * 40 + cx, MIRROR | (cy * 40 + ax2 - 1 - cx)))
    return ops, bytes(data)


def main():
    os.makedirs(OUT, exist_ok=True)
    reu = bytearray(); shown = []; stats = []
    for n, tag in SQ.PICK.items():
        rgb = np.load(os.path.join(M.OUT, f"seq{n}{tag}.npy")); mc = n >= 8
        frames = [(multi if mc else hires)(indices(x)) for x in rgb]
        ax2, saved, same = mirror_saving(*frames[0][:3], mc)
        sz0 = len(reu)
        for k, f in enumerate(frames):
            ops, data = ops_for(f, None if k == 0 else frames[k - 1], mc, (same, ax2) if k == 0 else None)
            if k == 0: ops.insert(0, (1 if mc else 0, MODE))         # the shot's screen mode first
            blk = bytearray(len(ops).to_bytes(2, "little"))
            for d, l in ops: blk += int(d).to_bytes(2, "little") + int(l).to_bytes(2, "little")
            reu += blk + data; shown.append(f[3])
        stats.append((n, mc, len(frames), saved, len(reu) - sz0))
        print(f"shot {n:2d} {'multi' if mc else 'hires'}: {len(frames):2d} frames, {saved:3d} key cells mirrored, "
              f"{(len(reu) - sz0) / 1024:6.1f} KB")
    reu += (0xFFFF).to_bytes(2, "little")                           # end: start again
    print(f"REU image: {len(reu) / 1024:.1f} KB of {REU_SIZE // 1024} KB")
    assert len(reu) <= REU_SIZE
    open(os.path.join(OUT, "rick.reu"), "wb").write(bytes(reu) + bytes(REU_SIZE - len(reu)))
    np.save(os.path.join(OUT, "shown.npy"), np.array(shown, np.uint8))
    tabs = "REV1:\n" + "".join(f"        .byte {','.join(str(v) for v in REV1[i:i + 16])}\n" for i in range(0, 256, 16))
    tabs += "REV2:\n" + "".join(f"        .byte {','.join(str(v) for v in REV2[i:i + 16])}\n" for i in range(0, 256, 16))
    open(os.path.join(OUT, "tables.inc"), "w").write(tabs)
    import subprocess                                               # the player, with the tables beside it
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(["cl65", "-t", "none", "-C", os.path.join(here, "c128play.cfg"), "--asm-include-dir", OUT,
                    "-o", os.path.join(OUT, "rick128.prg"), os.path.join(here, "c128play.s")], check=True)
    for f in os.listdir(here):
        if f.endswith(".o"): os.remove(os.path.join(here, f))
    print("->", os.path.join(OUT, "rick128.prg"), "+", os.path.join(OUT, "rick.reu"),
          "  run: x128 -reu -reusize 512 -reuimage rick.reu rick128.prg")


if __name__ == "__main__":
    main()

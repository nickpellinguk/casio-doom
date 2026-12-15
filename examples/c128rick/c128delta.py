"""How big one shot is on a C128 if each frame is stored as a delta from the one before, and how much keeping the
sprite layout steady helps.  Usage: python3 c128delta.py 7 [fixed]   ("fixed": colour sprites' grid offset held)

Per frame it rebuilds the bytes the machine would hold: the bitmap (8000), screen RAM (1000: ink/paper per
cell) and each sprite's 63 bytes (hires: 1 bit a pixel; multicolour: 2 bits a fat pixel, 01 light red, 10 its
own colour, 11 the shared second colour), plus 4 bytes a sprite for position, pointer and colour. A delta costs
each changed byte plus 2 bytes per run of changed bytes (skip, length)."""
import os, sys
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

HDR = 4


def runs_cost(a, b):
    d = a != b
    if not d.any(): return 0
    starts = d & ~np.r_[False, d[:-1]]
    return int(d.sum() + 2 * starts.sum())


def screen_bytes(r):
    bits = r["bits"].reshape(25, 8, 40, 8).transpose(0, 2, 1, 3)               # cell, row, 8 px
    bm = (bits * (1 << np.arange(7, -1, -1))).sum(-1).astype(np.uint8).ravel()   # 8000
    ink = r["ink"][::8, ::8]; pap = r["paper"][::8, ::8]
    return bm, ((ink << 4) | pap).astype(np.uint8).ravel()


def sprite_bytes(r):
    out = []; taken = np.zeros((200, 320), bool)
    for x, y in r["hpicks"]:                                                   # hires: in front, 1 bit a pixel
        m = np.zeros((21, 24), bool); sub = r["hs"][y:y + 21, x:x + 24] & ~taken[y:y + 21, x:x + 24]
        m[:sub.shape[0], :sub.shape[1]] = sub; taken[y:y + 21, x:x + 24] |= sub
        out.append((("h", x, y, 0, 0), np.packbits(m, axis=1).ravel()))
    taken = np.zeros((200, 320), bool); mc = r["mc"]; s2 = r["s2"]
    for p in r["picks"]:                                                       # multicolour: 12 fat px x 21
        x, y, k = p[:3]; w, h, pw, ph = P.SIZES[k]
        reg = mc[y:y + h, x:x + w]; tk = taken[y:y + h, x:x + w]
        cols = reg[(reg >= 0) & ~tk]; cols = cols[(cols != M.LRED) & (cols != s2)]
        own = Counter(cols.tolist()).most_common(1)[0][0] if len(cols) else 0
        code = np.zeros((21, 12), np.uint8)
        for yy in range(0, min(h, 200 - y), ph):
            for xx in range(0, min(w, 320 - x), pw):
                v = reg[yy, xx]
                if v < 0 or tk[yy, xx]: continue
                code[yy // ph, xx // pw] = 1 if v == M.LRED else (3 if v == s2 else 2)
        taken[y:y + h, x:x + w] |= reg >= 0
        b = (code[:, 0::4] << 6) | (code[:, 1::4] << 4) | (code[:, 2::4] << 2) | code[:, 3::4]
        out.append((("m", x, y, k, own), b.astype(np.uint8).ravel()))
    return out


def main():
    n = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ""; fixed = mode == "fixed"
    if mode == "anchored":                                                     # grid fixed to the screen: try each
        P.ANCHORED = True                                                      # offset on the middle frame
        frames, cls, bg, hb = P.prepare(n); j = len(frames) // 2; best = None
        w = P.target(frames[j], cls[j], hb)
        for dx in range(0, 24, 4):
            for dy in range(0, 21, 3):
                Ly.FIXED_OFFSET = (dx, dy)
                Ly.frame(bg, w, pole=Ly.POLE.get(n), grey_paper=n in Ly.GREY_PAPER)
                st = Ly.frame.st if hasattr(Ly.frame, "st") else None
                r = Ly.frame.raw; miss = int(((r["mc"] < 0) & (w >= 0) & ~r["bits"]).sum())
                if best is None or miss < best[0]: best = (miss, dx, dy)
        Ly.FIXED_OFFSET = best[1:]; print("screen grid at", Ly.FIXED_OFFSET)
    frames, cls, bg, hb = P.prepare(n)
    Ly.YDOUBLE_DE = Ly.YDOUBLE.get(n, 0)
    if fixed:                                                                  # the commonest per-frame offset
        offs = []
        for i, c in zip(frames, cls):
            Ly.frame(bg, P.target(i, c, hb), pole=Ly.POLE.get(n), grey_paper=n in Ly.GREY_PAPER)
            pk = Ly.frame.raw["picks"]
            if pk: offs.append((min(p[0] for p in pk) % 24, min(p[1] for p in pk) % 21))
        Ly.FIXED_OFFSET = Counter(offs).most_common(1)[0][0]
        print("grid offset held at", Ly.FIXED_OFFSET)
    prev = None; tot = Counter()
    for i, c in zip(frames, cls):
        Ly.frame(bg, P.target(i, c, hb), pole=Ly.POLE.get(n), grey_paper=n in Ly.GREY_PAPER)
        r = Ly.frame.raw; bm, sc = screen_bytes(r); sp = sprite_bytes(r)
        full_sp = len(sp) * (63 + HDR)
        if prev is None:
            d_bm, d_sc, d_slot, d_any, same = 8000, 1000, full_sp, full_sp, 0
        else:
            pbm, psc, psp = prev
            d_bm, d_sc = runs_cost(pbm, bm), runs_cost(psc, sc)
            slots = {k: v for k, v in psp}
            d_slot = d_any = 0; same = 0
            for key, b in sp:
                if key[:4] in {k[:4] for k in slots}:
                    pk = next(k for k in slots if k[:4] == key[:4]); same += 1
                    d_slot += runs_cost(slots[pk], b) + (HDR if pk != key else 0)
                else: d_slot += 63 + HDR
                kind = [v for k, v in psp if k[0] == key[0]]                    # any earlier sprite of its kind
                d_any += min([runs_cost(v, b) for v in kind] + [63]) + HDR
        print(f"frame {i}: sprites {len(sp)} ({same} in the same slot) | whole {8000 + 1000 + full_sp} | delta: "
              f"bitmap {d_bm}, screen {d_sc}, sprites by slot {d_slot}, sprites best-match {d_any}", flush=True)
        tot.update(whole=8000 + 1000 + full_sp, bm=d_bm, sc=d_sc, slot=d_slot, any=d_any, same=same, spr=len(sp))
        prev = (bm, sc, sp)
    print(f"shot {n}: {len(frames)} frames, {tot['spr']} sprites ({tot['same']} kept their slot) | whole "
          f"{tot['whole'] // 1024} KB | delta bitmap {tot['bm'] // 1024} KB + screen {tot['sc'] // 1024} KB + "
          f"sprites by slot {tot['slot'] // 1024} KB (best-match {tot['any'] // 1024} KB)")


if __name__ == "__main__":
    main()

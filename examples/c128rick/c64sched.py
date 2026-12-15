"""Stage 2: each frame's sprite multiplexing as 6502 code, placed against a model of the VIC-II's raster timing.

A frame's sprites are run by raster interrupts. Each re-use of a hardware slot is a handful of register writes
(lda #v / sta reg, 6 cycles), each with a window it must land in:
    Y                 after the slot's previous sprite has started, before the VIC compares Y (cycle 55 of the
                      line above the new sprite)
    pointer           after the previous sprite's last data fetch, before the new one's first (end of the line above)
    X, colour, bits   after the previous sprite's last pixel, before the new one's first (for a sprite straight on
                      below another at the same x that is the horizontal blank: only colour or expansion changes)
The CPU gets the cycles the VIC leaves it: none in a bad line's cycles 12-54, two per sprite fetched at the end of
a line (their fixed slots, PAL). Writes go earliest deadline first; the code waits on the raster for a write whose
window has not opened, or hands back to the main loop with a raster interrupt when the next window is far off.

    python3 c64sched.py [shot ...]   -> misses per shot (writes past their deadline, by how many lines)
"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import c64pack as C
sys.modules["__main__"].Sprite = C.Sprite

LINE = 63                                                           # PAL cycles per raster line
TOP = 51                                                            # raster line of screen line 0
YSCROLL = 3
VBLANK = 251                                                        # the chain hands back here
FAR = 2                                                             # lines: a longer wait is a new interrupt
SPR_FETCH = {0: 58, 1: 60, 2: 62, 3: 1, 4: 3, 5: 5, 6: 7, 7: 9}       # first fetch cycle of each sprite (3-7: next line)
REG_X, REG_Y = 0xD000, 0xD001
MSB, YEXP, PRIO, MCB, XEXP, ENA = 0xD010, 0xD017, 0xD01B, 0xD01C, 0xD01D, 0xD015
COLOUR = 0xD027


def badline(r):
    return 48 <= r <= 247 and (r & 7) == YSCROLL


def stolen(frame):
    """-> bool array [raster line, cycle] of cycles the CPU does not get."""
    st = np.zeros((312, LINE), bool)
    for r in range(312):
        if badline(r): st[r, 12:55] = True                          # BA from 12, the fetch 15-54
    act = np.zeros((312, 8), bool)                                  # sprite k shows on raster line r
    for s in frame["sprites"]:
        a = TOP + s.y; b = TOP + s.end
        act[a:b, s.slot] = True
    for r in range(312):
        for k in range(8):
            if act[(r + 1) % 312, k]:                               # data for the next line, fetched at this line's end
                c = SPR_FETCH[k]; rr = r if k < 3 else r + 1
                if rr < 312:
                    st[rr, max(0, c - 3):c + 2] = True
    return st


class Clock:
    """CPU time in raster cycles, advanced over stolen cycles."""
    def __init__(self, st):
        self.st = st.ravel(); self.t = 0

    def run(self, n):                                               # n CPU cycles from now -> the last one's time
        t = self.t; left = n
        while left:
            if t >= len(self.st): t += left; break
            if not self.st[t]: left -= 1
            t += 1
        self.t = t; return t - 1


def regs_of(s, base_ptr, k):
    """The register values one sprite needs in its slot (the shared bit registers as bit values)."""
    x = s.x + 24
    return {"x": x & 255, "msb": x >> 8, "y": (TOP + s.y - 1) & 255, "col": s.colour, "mc": int(s.mc),
            "xexp": int(s.xexp), "yexp": int(s.yexp), "prio": int(s.behind), "ptr": base_ptr + k}


def plan(frame, ptr0=16):
    """-> (setup writes [(reg, value)], events [(earliest, deadline, slot, field, value, sprite)])."""
    spr = sorted(frame["sprites"], key=lambda s: (s.y, s.slot))
    if not frame.get("blocks"):
        for i, s in enumerate(spr): s.block = ptr0 + i                  # its 64-byte block in the VIC bank
    first, events = {}, []
    last = {}
    for s in spr:
        r = regs_of(s, s.block, 0)
        p = last.get(s.slot)
        if p is None: first[s.slot] = r
        else:
            pr = regs_of(p, p.block, 0)
            R0, pend, pst = TOP + s.y, TOP + p.end, TOP + p.y
            for f in r:
                if r[f] == pr[f]: continue
                if f == "y": e, d = (pst + 1) * LINE, (R0 - 1) * LINE + 54
                elif f == "ptr": e, d = (pend - 1) * LINE, (R0 - 1) * LINE + 54
                else: e, d = pend * LINE - 2, R0 * LINE + 12
                events.append((e, d, s.slot, f, r[f], s))
        last[s.slot] = s
    return first, events


def schedule(frame):
    """Earliest deadline first against the clock -> (code ops, misses). Ops: ('irq', line) a new interrupt,
    ('wait', line) poll the raster, ('w', reg, value) a write."""
    first, events = plan(frame)
    clk = Clock(stolen(frame))
    shadow = {"msb": 0, "mc": 0, "xexp": 0, "yexp": 0, "prio": 0}
    for k, r in first.items():
        for f in shadow: shadow[f] |= r[f] << k
    pend = sorted(events, key=lambda e: e[0]); ops = []; misses = []
    clk.t = 0
    started = False
    while pend:
        ready = [e for e in pend if e[0] <= clk.t]
        if not ready:
            e0 = min(e[0] for e in pend); line = e0 // LINE + (1 if e0 % LINE > 50 else 0)
            if not started or line - clk.t // LINE > FAR:
                ops.append(("irq", line)); clk.t = line * LINE; clk.run(7 + 6 + 3)   # latency, entry, pha
            else:
                ops.append(("wait", line)); clk.t = max(clk.t, line * LINE); clk.run(7)
            started = True
            continue
        e = min(ready, key=lambda e: e[1]); pend.remove(e)
        _, d, k, f, v, s = e
        if f in shadow:
            shadow[f] = shadow[f] & ~(1 << k) | (v << k)
            reg = {"msb": MSB, "mc": MCB, "xexp": XEXP, "yexp": YEXP, "prio": PRIO}[f]; val = shadow[f]
        else:
            reg = {"x": REG_X + 2 * k, "y": REG_Y + 2 * k, "col": COLOUR + k, "ptr": None}[f]; val = v
        ops.append(("w", reg if reg is not None else ("ptr", k), val))
        t = clk.run(6)
        if t > d: misses.append(((t - d) / LINE, f, s.y, k))
    return first, ops, misses


def main():
    for n in [int(a) for a in sys.argv[1:]] or C.SHOTS:
        fr = pickle.load(open(os.path.join(C.OUT, f"hw{n}.pkl"), "rb"))
        allm = []; nw = 0; ni = 0
        for f in fr:
            first, ops, m = schedule(f); allm += m
            nw += sum(o[0] == "w" for o in ops); ni += sum(o[0] == "irq" for o in ops)
        by = {}
        for late, fld, y, k in allm: by[fld] = by.get(fld, 0) + 1
        print(f"shot {n:2d}: {nw / len(fr):.0f} writes and {ni / len(fr):.0f} interrupts a frame; late writes "
              f"{len(allm)} ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))}), "
              f"more than 1 line late {sum(m[0] > 1 for m in allm)}", flush=True)


if __name__ == "__main__":
    main()

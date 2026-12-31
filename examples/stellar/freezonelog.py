#!/usr/bin/env python3
"""What line arithmetic the native renderer would need if a line's value were held as a sign and a log.

A level line of a side is, on screen, the horizon +- K w(c): K its height factor (E - 16 h, times the focal
length), w = 1/z, linear across the screen in each side (its depth profile). Held as a sign and log2 K + log2 w(c),
every level line of a side is evaluated at a column with one log w for the side and an add per line, and two
values compare by sign and then log: no EXP. Today (freezonenative.py) every line evaluated away from the columns
where it is anchored is one EXP (EVALX).

For each stretch (freezoneedge.py's trace), at each column where the native code evaluates its lines (the stretch's
ends, and both sides of each cut), this counts:
  now     the evaluations: a line away from its anchors (a window line: its span's ends; the side's own: its
          on-screen columns' ends), one EXP each;
  logs    sign and log: one log w per side whose level lines are evaluated there; sloped lines one EXP each;
and what still needs a value in fixed point: each cut (a crossing or a near-tie: the two lines at both ends), each
face's rows (top and bottom at both ends: in sign and log, a table could give the row).

    python3 examples/stellar/freezonelog.py [pose ...]       # (default: the 14 slowest poses profiled)
    python3 examples/stellar/freezonelog.py pixels           # the arithmetic itself: pixels against freezoneedge
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freezonenative as F, freezoneedge as G

SLOW = [238, 234, 230, 243, 272, 276, 274, 35, 36, 74, 57, 296, 44, 24]


def count(fmt, zb, offs, pose):
    px, py, a, z, E = pose
    fr = G.Frame(); fr.trace = []
    G.render(fmt, zb, offs, z, px, py, a, E, fr)
    st = dict(stretches=0, columns=0, now=0, logs=0, sloped=0, cuts=0, faces=fr.st.get("faces", 0))
    for lo, hi, slo, shi, kl, kh, win_lines, own, ps in fr.trace:
        st["stretches"] += 1
        cols = sorted({c for a_, b_ in ps for c in (a_, b_)})            # where the lines are evaluated
        st["cuts"] += len(ps) - 1
        lines = [(L, (slo, shi)) for L in win_lines] + [(L, (kl, kh)) for L in own]
        # an opening's far lines only when they are lines of their own (a lintel or step: native's 6 lines)
        lines = [(L, anc) for i, (L, anc) in enumerate(lines)
                 if not (i >= 4 and (L.Y0, L.Y1) in {(own[0].Y0, own[0].Y1), (own[1].Y0, own[1].Y1)})]
        for c in cols:
            st["columns"] += 1
            sides = set()
            for L, anc in lines:
                if L.side is None or c in anc: continue                 # a constant, or anchored here: no work
                st["now"] += 1
                if L.level: sides.add(L.side)
                else: st["sloped"] += 1
            st["logs"] += len(sides)
    return st


# ---- the arithmetic: level lines as a sign and a log (integer tables, 8.8 logs as the native LOG / EXP)
def gauss_table(shift):
    """G(n) = log2(1 + 2^(-n / 256)) in 8.8, n >= 0, by n >> shift (n >= 16 octaves: 0)."""
    import math
    return [round(256 * math.log2(1 + 2 ** (-(((k << shift) + (1 << shift) / 2) / 256)))) for k in range((16 * 256) >> shift)]


class LNSLine(G.Line):
    """A level line: the horizon +- EXP(LH + LFOC + log w(c) - 16): its sign and LH (log2 |E - 16 h|, as LH's
    table), and its side's depth profile: log w at the far end's column (w = 2^16 / z), log of w's change per column.
    log w(c) = the larger of (log w there, LD + log2 t) plus G(their difference): t columns from there."""
    __slots__ = ("sgn", "lh", "prof", "cache")

    def y(self, c):
        if c != int(c): return (self.y(int(c)) + self.y(int(c) + 1)) / 2        # (between columns: their mean)
        c = int(c)
        if c not in self.cache:
            cref, lwref, ld, gt, sh = self.prof
            t = abs(c - cref)
            if t == 0 or ld is None: lw = lwref
            else:
                la, lb = lwref, ld + F.log88(t)
                n = abs(lb - la); lw = max(la, lb) + (gt[n >> sh] if n >> sh < len(gt) else 0)
            mag = F.exp88(self.lh + F.LFOC + lw - 16 * 256)
            self.cache[c] = 512 + (mag if self.sgn > 0 else -mag)
        return self.cache[c]


def lns_hook(gt, sh, stats):
    import math
    def hook(ls, g, X0, X1, zl, zr, hl, hr, E, k_lo, k_hi):
        wl, wr = (1 << 16) / zl, (1 << 16) / zr                     # w = 2^16 / z at the two ends
        far_left = wl < wr
        cref = k_lo if far_left else k_hi
        wref = wl + (wr - wl) * (16 * cref + 8 - X0) / (X1 - X0)
        dw = abs(wr - wl) * 16 / (X1 - X0)                            # per column
        prof = (cref, round(256 * math.log2(max(wref, 1e-9))), round(256 * math.log2(dw)) if dw > 0 else None, gt, sh)
        out = []
        for i, L in enumerate(ls):
            if not L.level or hl[i] == E: out.append(L); stats["sloped/flat"] = stats.get("sloped/flat", 0) + 1; continue
            n = LNSLine(L.X0, L.X1, L.Y0, L.Y1); n.side, n.level = L.side, L.level
            n.sgn = 1 if E - hl[i] > 0 else -1; n.lh = F.log88(abs(E - hl[i])); n.prof = prof; n.cache = {}
            out.append(n); stats["lns"] = stats.get("lns", 0) + 1
        return out
    return hook


def render_lns(fmt, zb, offs, pose, shift, stats=None):
    px, py, a, z, E = pose
    G.LINE_HOOK = lns_hook(gauss_table(shift), shift, stats if stats is not None else {})
    try: return G.render(fmt, zb, offs, z, px, py, a, E)
    finally: G.LINE_HOOK = None


if __name__ == "__main__":
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    if sys.argv[1:2] == ["pixels"]:
        import freezoneint as FI
        idxs = list(range(len(poses)))
        ref = {i: G.render(fmt, zb, offs, poses[i][3], *poses[i][:3], poses[i][4]) for i in idxs}
        byte = {i: F.byte_render(fmt, zb, offs, poses[i][3], *poses[i][:3], poses[i][4], outside=outside) for i in idxs}
        ex = {i: FI.render(fmt, zb, offs, poses[i][3], *poses[i][:3], poses[i][4]) for i in idxs}
        n = len(idxs)
        print(f"freezoneedge (float lines): {sum(int((ref[i] != byte[i]).sum()) for i in idxs) / n:.1f} px a frame off the byte model,"
              f" {sum(int((ref[i] != ex[i]).sum()) for i in idxs) / n:.1f} off the exact one")
        for sh in (0, 2, 3, 4, 5):
            st = {}; d = db = dx = 0; worst = (0, 0)
            for i in idxs:
                img = render_lns(fmt, zb, offs, poses[i], sh, st)
                k = int((img != ref[i]).sum()); d += k; worst = max(worst, (k, i))
                db += int((img != byte[i]).sum()); dx += int((img != ex[i]).sum())
            print(f"sign and log, G table {(16 * 256) >> sh} entries: {d / n:.1f} px a frame off freezoneedge (worst {worst}),"
                  f" {db / n:.1f} off byte, {dx / n:.1f} off exact; lines {st}")
        sys.exit()
    idxs = [int(v) for v in sys.argv[1:]] or SLOW
    tot = {}
    for i in idxs:
        st = count(fmt, zb, offs, poses[i])
        for k, v in st.items(): tot[k] = tot.get(k, 0) + v
    n = len(idxs)
    print(f"{n} poses, per frame: {tot['stretches'] / n:.1f} stretches, {tot['columns'] / n:.1f} evaluation columns")
    print(f"  now:            {tot['now'] / n:6.1f} line evaluations (an EXP each)")
    print(f"  sign and log:   {tot['logs'] / n:6.1f} log w (one per side per column) + {tot['sloped'] / n:.1f} sloped lines' EXPs")
    print(f"  still fixed:    {tot['cuts'] / n:6.1f} cuts (2 lines at 2 ends each), {tot['faces'] / n:.1f} faces (4 rows each)")

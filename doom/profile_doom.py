#!/usr/bin/env python3
"""Profile the native Doom renderer (floor build): cycles per routine for one frame at each test view.
Attributes fxbench's per-address cycle counts to the nearest preceding named label in the main
code, the strip routine and the floor block."""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N, nfloor2, zfloor as FZ

VIEWS = [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6)]
_stash = {}
_fb = nfloor2.floor_block


def _floor_block():                                   # the floor block, keeping its labels
    code, blobs = _fb()
    ad, _ = nfloor2.layout(len(code)); b = nfloor2.Asm(N.FLOOR); nfloor2.emit_floor(b, ad); b.assemble()
    _stash["floor"] = dict(b.labels)
    return code, blobs


_es = N.emit_strips


def _emit_strips(labels):                             # the strip routine, keeping its labels
    a = N.Asm(N.STRIPS); code = _es(labels)
    import asm
    _stash["strips"] = {"STRIPS": N.STRIPS}
    return code


nfloor2.floor_block, N.emit_strips = _floor_block, _emit_strips
GROUPS = [                                            # (first label, group)
    ("FRAME", "frame setup: trig, corner tables, zone, cull mask"), ("cv_clr", "coverage clear"),
    ("FL", "face loop"), ("FL_done", "column render (walls -> bitmap)"), ("B", "(idle)"),
    ("LOG", "LOG"), ("EXP", "EXP"), ("CORNER", "CORNER (corner cache)"), ("MUL", "MUL"),
    ("NCLIP0", "near/side clip"), ("SWAP", "SWAP"), ("FILL0", "FILL (column fill)"), ("PROJ", "PROJ"),
    ("FLOOR", "floor"), ("STRIPS", "strip lists"),
]


def profile(view):
    px, py = round(view[0] * 256), round(view[1] * 256); k = view[2]
    dst, labels, *_ = N.build([(px, py, FZ.AK[k], k)], floor=True)
    allabs = dict(labels); allabs.update(_stash["floor"]); allabs["STRIPS"] = N.STRIPS
    named = {n: v for n, v in allabs.items() if not re.match(r"^[a-z_]+\d+(_\d+)?$", n)}
    marks = sorted((v, n) for n, v in named.items())
    gmarks = sorted((allabs[l], g) for l, g in GROUPS)
    prof = "/tmp/claude-0/dprof.out"; sc = "/tmp/claude-0/dprof.txt"
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(N.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof)).stderr
    frame = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    per, fine = {}, {}
    for line in open(prof):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if adr < labels["A"] or adr >= 0x4000: continue
        g = next((g for m, g in reversed(gmarks) if m <= adr), None)
        if g is None or g == "(idle)": continue
        n = next((n for m, n in reversed(marks) if m <= adr), "?")
        per[g] = per.get(g, 0) + c; fine[n] = fine.get(n, 0) + c
    return frame, per, fine


if __name__ == "__main__":
    tot, totf, frames = {}, {}, []
    for v in VIEWS:
        frame, per, fine = profile(v); frames.append(frame)
        print(f"view {v}: {frame:,} cycles  " + "  ".join(f"{g.split(' ')[0]} {c // 1000}k" for g, c in sorted(per.items(), key=lambda kv: -kv[1])))
        for g, c in per.items(): tot[g] = tot.get(g, 0) + c
        for g, c in fine.items(): totf[g] = totf.get(g, 0) + c
    s = sum(tot.values())
    print(f"\n== mean frame {sum(frames) // len(frames):,} cycles; slowest {max(frames):,}")
    for g, c in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  {g:48s} {c // len(VIEWS):>8,} {100 * c / s:5.1f}%")
    print("\n== by label (mean per frame)")
    for g, c in sorted(totf.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {g:20s} {c // len(VIEWS):>8,} {100 * c / s:5.1f}%")

#!/usr/bin/env python3
"""Profile the portal demo's cast in detail: cycles per section (prof() markers in portal.py) for one
frame at each test pose, plus cycles per near column and per far column."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal as P, portalmodel as PM, logkernel as Kn

POSES = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (60, 200, 420), (128, 128, 448), (200, 200, 400),
         (40, 128, 384), (128, 200, 10)]


def profile(pose):
    P.HALT = True                                       # one frame only, then freeze
    labels, dst, *_ = P.build(*pose); sub = P.LAST_SUB
    marks = sorted((adr, k.split("_")[1]) for k, adr in sub.items() if k.startswith("P_"))
    marks += [(sub["comp"], "(after cast)")]; marks.sort()
    sc, prof = "/tmp/claude-0/cprof.txt", "/tmp/claude-0/cprof.out"
    open(sc, "w").write("wait 2500\npress AC\nwait 300\nwait 400\n")
    subprocess.run([os.path.join(Kn.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof))
    per = {}
    for line in open(prof):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if not sub["cast"] <= adr < sub["comp"]: continue
        n = next((n for m, n in reversed(marks) if m <= adr), "setup and segment dispatch")
        per[n] = per.get(n, 0) + c
    return per


if __name__ == "__main__":
    T = PM.tables(); tot = {}; nnear = nfar = 0
    for pose in POSES:
        per = profile(pose)
        nf = sum(1 for c in PM.frame(*pose, T) if c[2]); nnear += P.SW; nfar += nf
        print(f"{pose}: cast {sum(per.values()):,} cycles, {nf} far columns")
        for k, v in per.items(): tot[k] = tot.get(k, 0) + v
    s = sum(tot.values())
    print(f"\n== all {len(POSES)} poses: cast {s:,} cycles ({s // len(POSES):,} per frame)")
    for grp in ("near", "far", "comp", "setup"):
        rows = sorted(((v, k) for k, v in tot.items() if k.startswith(grp)), reverse=True)
        g = sum(v for v, _ in rows)
        per_col = f", {g / (nnear if grp == "near" else nfar):,.0f} per column" if grp != "setup" else ""
        print(f"  {grp}: {g:,} ({100 * g / s:.1f}%{per_col})")
        for v, k in rows:
            print(f"    {k:40s} {v:>10,} {100 * v / s:5.1f}%"
                  + (f"  {v / (nnear if grp == "near" else nfar):6.0f}/col" if grp != "setup" else ""))

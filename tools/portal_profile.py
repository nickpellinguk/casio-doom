#!/usr/bin/env python3
"""Profile the native portal demo: cycles per routine for one frame at each test pose (fxbench PROF)."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal as P, logkernel as Kn

MAIN = [("A", "keys + move"), ("moved", "wall distances (LD)"), ("win", "portal windows"), ("cinit", "cast setup"),
        ("C", "cast loop"), ("castx", "cast: portal column / far wall"), ("cav", "cast end"), ("Dr", "draw columns"),
        ("B", "end of frame")]
SUB = [("portA", "portal A handler"), ("tail", "portal handlers' shared tail"), ("portB", "portal B handler"),
       ("avatar", "avatar"), ("offL", "panel offset"), ("farpar", "far-wall parity"),
       ("end", "?"), ("pd", "draw portal columns"), ("avcols", "avatar columns"), ("hend", "?")]


def profile(pose):
    labels, dst, *_ = P.build(*pose); sub = P.LAST_SUB
    sc, prof = "/tmp/claude-0/pprof.txt", "/tmp/claude-0/pprof.out"
    os.makedirs("/tmp/claude-0", exist_ok=True)
    open(sc, "w").write("wait 2500\npress AC\nwait 300\nwait 400\n")
    out = subprocess.run([os.path.join(Kn.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof)).stderr
    frame = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    marks = sorted([(labels[k], n) for k, n in MAIN] + [(sub[k], n) for k, n in SUB])
    per = {}
    for line in open(prof):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if adr < 0x1800 or 0x4000 <= adr < 0x8000 or adr >= 0xC000 or 0x8800 <= adr < 0xC000: n = "(OS)"
        else: n = next((n for m, n in reversed(marks) if m <= adr), "(startup)")
        per[n] = per.get(n, 0) + c
    return per, frame


if __name__ == "__main__":
    poses = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (60, 200, 420), (128, 128, 448), (200, 200, 400),
             (40, 128, 384), (128, 200, 10)]
    tot = {}
    for pose in poses:
        per, frame = profile(pose)
        play = {k: v for k, v in per.items() if k not in ("(OS)", "(startup)")}
        s = sum(play.values())
        print(f"\n== pose {pose}: frame {frame:,} cycles ({910000 / frame:.1f} fps); profiled run total {s:,}")
        for k, v in sorted(play.items(), key=lambda t: -t[1]):
            print(f"  {k:32s} {v:11,d} {100 * v / s:5.1f}%"); tot[k] = tot.get(k, 0) + v
    s = sum(tot.values()); print("\n== all poses")
    for k, v in sorted(tot.items(), key=lambda t: -t[1]): print(f"  {k:32s} {v:11,d} {100 * v / s:5.1f}%")

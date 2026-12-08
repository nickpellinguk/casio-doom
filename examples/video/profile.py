"""Cycle profile of the player over a range of frames, by code label (emulator PROF counts)."""
import os, re, subprocess, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, badapple as BA, codec as C, player as P

def prof(fr, enc, n):
    labels, dst, *_ = P.build(fr, stop_after=n, enc=enc)
    pf = os.path.join(P.ROOT, "out", "video-prof.txt")
    env = dict(os.environ, BENCH_A="0", BENCH_B="0", PROF=pf)
    sc = os.path.join(P.ROOT, "out", "video.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + n * 250}\n")
    subprocess.run([os.path.join(P.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, env=env)
    labs = sorted((v, re.sub(r"\d+$", "#", k)) for k, v in labels.items())
    tot = {}
    for l in open(pf):
        a, c = l.split(); a = int(a, 16)
        if not (P.CODE <= a < 0xC000) or a < labs[0][0]: continue
        name = max((v, k) for v, k in labs if v <= a)[1]
        tot[name] = tot.get(name, 0) + int(c)
    tot.pop("halt", None)
    return tot

if __name__ == "__main__":
    src, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    fps, secs, tol = 7.5, 52.5, 0
    fr = BA.frames(src, fps, 0, secs)[:, :C.H, :C.W]; enc = C.encode(fr, tol)
    p0, p1 = prof(fr, enc, a - 1), prof(fr, enc, b)
    d = {k: v - p0.get(k, 0) for k, v in p1.items()}
    T = sum(d.values()); n = b - a + 1
    print(f"frames {a}..{b}: {T / n:.0f} cycles/frame")
    for k, v in sorted(d.items(), key=lambda q: -q[1])[:25]: print(f"  {k:8s} {v / n:8.0f} {100 * v / T:5.1f}%")

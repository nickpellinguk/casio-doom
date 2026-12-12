"""Cycle profile of vqplay.py's player by code label, over all frames (emulator PROF counts)."""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib; P = importlib.import_module(os.environ.get("PLAYER", "vqplay"))
pkl = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 116
labels, dst, info, want, _ = P.build(pkl, stop_after=n)
pf = os.path.join(P.ROOT, "out", "vq-prof.txt")
env = dict(os.environ, BENCH_A="0", BENCH_B="0", PROF=pf)
sc = os.path.join(P.ROOT, "out", "vq.txt"); open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + n * 450}\n")
subprocess.run([os.path.join(P.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, env=env)
labs = sorted((v, re.sub(r"\d+$", "#", k)) for k, v in labels.items())
tot = {}
for l in open(pf):
    a, c = l.split(); a = int(a, 16)
    if not (0x1800 <= a < 0x3900) or a < labs[0][0]: continue
    name = max((v, k) for v, k in labs if v <= a)[1]; tot[name] = tot.get(name, 0) + int(c)
tot.pop("halt", None); T = sum(tot.values())
print(f"{n + 1} frames: {T / (n + 1):.0f} cycles/frame")
for k, v in sorted(tot.items(), key=lambda q: -q[1])[:25]: print(f"  {k:10s} {v / (n + 1):8.0f} {100 * v / T:5.1f}%")

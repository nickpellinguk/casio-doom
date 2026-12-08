#!/usr/bin/env python3
"""Build the player for the opening of a video and check frames against the decoder model."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import badapple as BA, codec as C, player as P
import drawkernel as D
BUDGET = int(os.environ.get("BUDGET", "86000"))

def run(frames, n, enc):
    labels, dst, cs, ss, free, dec = P.build(frames, stop_after=n, enc=enc)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_M=f"{labels['A']:04X}")
    shot = os.path.join(P.ROOT, "out", f"video{n}.pgm")
    sc = os.path.join(P.ROOT, "out", "video.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {800 + n*150}\nscale 1\nshot {shot}\n")
    err = subprocess.run([os.path.join(P.ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    marks = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")]
    got = np.array(D.read_pgm(shot), np.uint8)
    want = P.model_screen(dec[n])
    return (got != want).sum(), np.diff(marks), cs, ss, free, got, want

if __name__ == "__main__":
    src = sys.argv[1]
    frames = BA.frames(src, 10, 0, 30)[:, :C.H, :C.W]
    enc = C.encode(frames, 2, budget=BUDGET)
    for n in map(int, sys.argv[2:] or ["0", "1", "5", "40", "150", "299"]):
        diff, cyc, cs, ss, free, got, want = run(frames, n, enc)
        s = f"frame {n:3d}: pixel diffs {diff}"
        if len(cyc): s += f"   cycles/frame mean {cyc.mean():.0f} max {cyc.max()} ({910000/cyc.mean():.1f} fps)"
        print(s, flush=True)
    print(f"code {cs} bytes, stream {ss} bytes, ROM left {free}")

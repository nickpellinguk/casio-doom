"""The lossless build: checks frames against the source and reports pacing."""
import os, subprocess, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, badapple as BA, codec as C, player as P, lag as LG, drawkernel as D
FPS, SECS = 7.5, 52.5
if __name__ == "__main__":
    fr = BA.frames(sys.argv[1], FPS, 0, SECS)[:, :C.H, :C.W]; enc = C.encode(fr, 0)
    m = P.marks(fr, enc, len(fr) + 1, [(0, 0)] * len(fr)); dur = np.diff(m)[:len(fr)]
    B = 910000 / FPS; L = LG.lag(dur, B)
    print(f"mean {dur.mean():.0f} max {dur.max()} over {B:.0f}: {(dur > B).sum()} frames, max lag {L.max():.1f} frames")
    for n in (0, 150, 300, len(fr) - 1):
        labels, dst, cs, ss, free, dec = P.build(fr, stop_after=n, enc=enc)
        shot = os.path.join(P.ROOT, "out", f"v{n}.pgm"); sc = os.path.join(P.ROOT, "out", "video.txt")
        open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + n * 250}\nscale 1\nshot {shot}\n")
        subprocess.run([os.path.join(P.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True,
                       env=dict(os.environ, BENCH_A="0", BENCH_B="0"))
        print(f"frame {n}: screen vs source diffs {(np.array(D.read_pgm(shot))[:C.H, :C.W] != fr[n]).sum()}")
    print(f"code {cs}, stream {ss}, ROM left {free}")

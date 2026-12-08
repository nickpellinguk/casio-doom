"""Per-frame cycles from the emulator, and how far playback falls behind a fixed frame rate."""
import sys, glob
sys.path.insert(0, '.')
import numpy as np, badapple as BA, codec as C, check as K
def lag(cyc, B):
    t = 0; L = []
    for k, c in enumerate(cyc):
        t += c; due = B * (k + 1)
        if t < due: t = due
        L.append((t - due) / B)
    return np.array(L)
if __name__ == "__main__":
    src = sys.argv[1]; fps = float(sys.argv[2]) if len(sys.argv) > 2 else 10
    fr = BA.frames(src, 10, 0, 30)[:, :C.H, :C.W]; enc = C.encode(fr, 2, budget=K.BUDGET)
    d, cyc, *_ = K.run(fr, 299, enc)
    np.save('cyc.npy', cyc)
    L = lag(cyc, 910000 / fps)
    print(f"mean {cyc.mean():.0f}, max {cyc.max()}, frames over budget {(cyc > 910000/fps).sum()}, max lag {L.max():.1f} frames")

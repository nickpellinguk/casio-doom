"""The teaser GIF: fly past the station's face, turn back and line up... then stop.

Frames come from the flight model (pixel-exact with the native ROM), played back
at a steady 100 ms a frame, about 3x faster than the calculator runs in both mode.
    python3 demo_gif.py     -> flight-demo.gif
"""
import sys, math; sys.argv = [sys.argv[0], "both"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flight as FL, numpy as np
from PIL import Image
K = FL.KEYS

def world():
    w = FL.World(); st = FL.MAIN; sh = 1 - st
    w.bodies[st][0] = FL.axes(math.radians(120), 0, 0.0); w.bodies[st][1] = [-6000, 0, 9000]
    w.bodies[sh][0] = FL.axes(math.radians(200), 0, 0.0); w.bodies[sh][1] = [1500, -300, 2500]
    w.speed = 40
    return w

def play(T=90, n=420):
    """Full throttle; at frame T roll the station overhead, then pitch up to face it and ease off."""
    w = world(); fr = [w.draw().copy()]; ph = 0
    for k in range(n):
        X, Y, Z = w.P; st = FL.dock_state(w.cols, w.P, w.speed)
        keys = K["fast"] if k < T else 0
        if k >= T:
            if ph == 0:
                if k == T: rd = K["left"] if X < 0 else K["right"]
                if Y > 0 and abs(X) < Y // 8: ph = 1
                else: keys |= rd
            if ph == 1:
                if w.speed > 20: keys |= K["slow"]
                if st == 2 and Z > 0 and abs(Y) < Z // 6 and abs(X) < Z // 6: return fr     # LINED UP: stop
                if Z <= 0 or abs(Y) > Z // 10: keys |= K["up"]
        w.step(keys); fr.append(w.draw().copy())
    raise RuntimeError("never lined up")

if __name__ == "__main__":
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in play()]
    d = [100] * len(ims); d[0] = 1200; d[-1] = 3000
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight-demo.gif")
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=d, loop=0)
    print(out, len(ims), "frames")

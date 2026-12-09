"""The teaser GIF: fly past the station's face, turn back and line up... then stop.

Recorded for real: the ROM runs on the fxbench emulator with a timed key script, sampled
every 100 ms like the other GIFs. One key at a time: cruise, roll left 25 frames, pitch up
19 frames, and the recording stops on the frame where LINED UP comes up with the station
centred (game frame 133, ~42.3 s in). The hold times were tuned until the ROM saw exactly
those frame counts; play() is the model's closed-loop version of the same manoeuvre.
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

# tuned on the emulator: cruise, then LEFT 25 frames, UP 19 frames (ms after "record" starts)
CRUISE_MS, LEFT_MS, UP_MS, CUT_MS = 28750, 8510, 5550, 42300

def record(path, ms=100):
    import subprocess
    w = world(); w.speed = 48
    dst, labels, _, _ = FL.build(w, name="rom-flight-demo")
    rec = os.path.join(FL.ROOT, "out", "flight-demo-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(FL.ROOT, "out", "flight-demo-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} {ms}\n"
                        f"wait {CRUISE_MS}\nhold {LEFT_MS}\npress LEFT\nhold {UP_MS}\npress UP\nrecord off\n")
    subprocess.run([os.path.join(FL.ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))][:CUT_MS // ms + 1]
    d = [ms] * len(fr); d[-1] = 3000
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=d, loop=0)
    return len(fr)

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight-demo.gif")
    print(out, record(out), "frames")

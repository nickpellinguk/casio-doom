#!/usr/bin/env python3
"""Walk through the map on the emulated fx-7000G, recorded at the calculator's real speed: one GIF
frame per game frame, captured as each frame starts (so never half drawn), shown for as long as
that frame took on the calculator. The route is tour.py's: the game's own key handling and
collision, fed one key byte a frame (the forward + turn keys 7 and 9 round the corners).

Keys: LEFT/RIGHT turn 22.5 degrees a frame while held, UP/DOWN walk forward/back while held, 7/9 walk forward
turning left/right while held."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N, ngame as G, tour as T
from PIL import Image

RECORD_S = 75                                      # long enough for the route; the still end is trimmed


def script(rec_dir):
    return f"wait 2500\npress AC\nwait 300\nrecord {rec_dir} 100\nwait {RECORD_S * 1000}\nrecord off\n"


MHZ_K = 910                                        # the emulated clock, kHz: cycles / MHZ_K = ms


def main(out=os.path.join(HERE, "..", "media", "doom-walk.gif")):
    keys, _ = T.plan()
    dst, labels, n, *_ = G.build("rom-game", game=T.START, demo=[0] * 3 + keys)
    rec = os.path.join(N.ROOT, "out", "walk-frames")
    os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(N.ROOT, "out", "walk.txt"); open(sc, "w").write(script(rec))
    err = subprocess.run([os.path.join(N.ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A="0000", BENCH_B="0000", BENCH_SHOT=f"{labels['FRAME']:04X}")).stderr
    t = [int(l.split()[2]) for l in err.splitlines() if l.startswith("SHOT ")]
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))[:len(t)]
    ms = [round((b - a) / MHZ_K / 10) * 10 for a, b in zip(t, t[1:])] + [0]
    frames, durs = [], []
    for f, d in zip(files, ms):                    # identical frames (standing still) merge into one
        im = Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
        if frames and im.tobytes() == frames[-1].tobytes(): durs[-1] += d
        else: frames.append(im); durs.append(d)
    durs[-1] = 2000                                # the still end: 2 s
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print(f"{len(frames)} frames ({sum(durs) / 1000:.0f} s real time) -> {out}; code {n} bytes")


if __name__ == "__main__":
    main()

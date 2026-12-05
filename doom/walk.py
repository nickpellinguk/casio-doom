#!/usr/bin/env python3
"""Walk through the map on the emulated fx-7000G, recorded at the calculator's real speed (one
GIF frame per 100 ms of emulated time). The route is tour.py's: the game's own key handling and
collision, fed one key byte a frame (the forward + turn keys 7 and 9 round the corners).

Keys: LEFT/RIGHT turn 22.5 degrees a tap, UP/DOWN walk forward/back while held, 7/9 walk forward
turning left/right while held."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N, tour as T
from PIL import Image

RECORD_S = 75                                      # long enough for the route; the still end is trimmed


def script(rec_dir):
    return f"wait 2500\npress AC\nwait 300\nrecord {rec_dir} 100\nwait {RECORD_S * 1000}\nrecord off\n"


def main(out=os.path.join(HERE, "..", "media", "doom-walk.gif")):
    keys, _ = T.plan()
    dst, labels, _, n = N.build([], name="rom-game", floor=True, game=T.START, demo=[0] * 3 + keys)
    rec = os.path.join(N.ROOT, "out", "walk-frames")
    os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(N.ROOT, "out", "walk.txt"); open(sc, "w").write(script(rec))
    subprocess.run([os.path.join(N.ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    files = [f for i, f in enumerate(files) if i < 20 or open(os.path.join(rec, f), "rb").read() != open(os.path.join(rec, files[-1]), "rb").read()] + files[-20:]   # (2 s of the end)
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames ({len(frames) / 10:.0f} s real time) -> {out}; code {n} bytes")


if __name__ == "__main__":
    main()

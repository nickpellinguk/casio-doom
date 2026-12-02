#!/usr/bin/env python3
"""Walk through the map with the arrow keys on the emulated fx-7000G, recorded at the
calculator's real speed (one GIF frame per 100 ms of emulated time).

Keys: LEFT/RIGHT turn 30 degrees a tap, UP/DOWN walk forward/back while held. Each straight
leg of the route ends against a wall, so collision fixes where it stops."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N
from PIL import Image

START = (4 * 256 + 128, 1 * 256 + 128, 3)          # (4.5, 1.5), facing south
STEP_S = 0.62                                      # a frame, with margin (s)
TAP_HOLD, TAP_EVERY = 400, 1400                    # a turn: one tap (longer than any gap between key polls), two frames apart

ROUTE = [  # (key, count): taps for LEFT/RIGHT, steps of 3/8 cell for UP/DOWN
    ("UP", 16),                  # down the west corridor to row 7 (the 17th step would hit the wall)
    ("LEFT", 3),                 # face east
    ("UP", 16),                  # along row 7 to its east end
    ("LEFT", 3),                 # look up the east dead end
    ("LEFT", 3),                 # face west
    ("UP", 16),                  # back along row 7
    ("RIGHT", 3),                # face north
    ("UP", 14),                  # up the corridor into the room
    ("RIGHT", 12),               # look all the way round
]


def script(rec_dir):
    s = ["wait 2500", "press AC", "wait 1500", f"record {rec_dir} 100", "wait 1000"]
    for key, n in ROUTE:
        if key in ("UP", "DOWN"):
            s += [f"hold {int((n + 0.7) * STEP_S * 1000)}", "gap 60", f"press {key}"]
        else:
            s += [f"hold {TAP_HOLD}", f"gap {TAP_EVERY - TAP_HOLD}"] + [f"press {key}"] * n
        s.append("wait 800")
    s += ["wait 1500", "record off"]
    return "\n".join(s) + "\n"


def main(out=os.path.join(HERE, "..", "media", "doom-walk.gif")):
    dst, labels, _, n = N.build([], name="rom-game", floor=True, game=START)
    rec = os.path.join(N.ROOT, "out", "walk-frames")
    os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(N.ROOT, "out", "walk.txt"); open(sc, "w").write(script(rec))
    subprocess.run([os.path.join(N.ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames ({len(frames) / 10:.0f} s real time) -> {out}; code {n} bytes")


if __name__ == "__main__":
    main()

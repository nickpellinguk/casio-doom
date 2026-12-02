#!/usr/bin/env python3
"""Record the native portal demo on the emulated fx-7000G at the calculator's real speed (one GIF
frame per 100 ms of emulated time). The key script is planned in closed loop: each step holds a key
in 200 ms taps until fxrun's `regs` reports the pose (cx $14, cz $15, yaw from bank-1 $64/$65) meets
its goal. Route: look left at both portals, walk through A (out of B), walk on, turn round, walk
back through B (out of A), then turn round to look at A."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal as P, logkernel as Kn
from PIL import Image

START = (144, 140, 0)
HDR = "wait 2500\npress AC\nwait 300\n"
ROUTE = [                                   # (key, goal on (cx, cz, yaw 0..511), pause ms after)
    ("LEFT",  lambda x, z, y: 400 < y <= 448, 500),        # look left: B and A in view
    ("RIGHT", lambda x, z, y: y < 6 or y > 506, 0),
    ("UP",    lambda x, z, y: x < 40, 0),                  # through A, out of B
    ("UP",    lambda x, z, y: x >= 80, 400),
    ("LEFT",  lambda x, z, y: 378 < y < 390, 400),         # turn round to face B
    ("UP",    lambda x, z, y: z > 200, 0),                 # through B, out of A
    ("UP",    lambda x, z, y: z <= 170, 300),
    ("RIGHT", lambda x, z, y: y < 6 or y > 506, 1000),     # turn round, look back at A
]
FXRUN = os.path.join(Kn.ROOT, "build", "fxrun")


def pose(dst, body):
    path = os.path.join(Kn.ROOT, "out", "portal-plan.txt")
    open(path, "w").write(HDR + body + "regs 14 15 64 65\n")
    o = subprocess.run([FXRUN, "-d", dst, path], capture_output=True, text=True, check=True).stdout.split()
    cx, cz, lo, hi = (int(v, 16) for v in o[o.index("REGS") + 1:][:4])
    return cx, cz, ((lo | hi << 8)//4 + P.MID) % P.NA


def plan(dst, route=ROUTE):
    body = "wait 600\n"
    for key, goal, pause in route:
        while not goal(*pose(dst, body)):
            body += f"hold 200\ngap 0\npress {key}\n"
        body += f"wait {pause}\n" if pause else ""
    return body


def main(out=os.path.join(Kn.ROOT, "media", "portal-walk.gif")):
    P.HALT = False
    labels, dst, *_ = P.build(*START)
    body = plan(dst)
    rec = os.path.join(Kn.ROOT, "out", "portal-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    path = os.path.join(Kn.ROOT, "out", "portal-walk.txt")
    open(path, "w").write(HDR + f"record {rec} 100\n" + body + "record off\n")
    subprocess.run([FXRUN, "-d", dst, path], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames ({len(frames) / 10:.1f} s real time) -> {out}")


if __name__ == "__main__":
    main()

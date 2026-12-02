#!/usr/bin/env python3
"""Record the native portal demo on the emulated fx-7000G at the calculator's real speed (one GIF
frame per 100 ms of emulated time), driven by a key script: walk through portal A, look back,
walk through portal B, and turn round to watch yourself through the portals."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal as P, logkernel as Kn
from PIL import Image

ROUTE = [                                   # (key, hold ms, gap ms)
    ("UP", 2600, 300), ("LEFT", 900, 300), ("RIGHT", 1800, 300), ("UP", 1600, 300),
    ("LEFT", 2400, 300), ("UP", 2200, 300), ("RIGHT", 1200, 600),
]


def main(out=os.path.join(Kn.ROOT, "media", "portal-walk.gif"), route=ROUTE):
    P.HALT = False
    labels, dst, *_ = P.build()
    rec = os.path.join(Kn.ROOT, "out", "portal-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = "wait 2500\npress AC\nwait 300\n" + f"record {rec} 100\nwait 600\n"
    for key, hold, gap in route: sc += f"hold {hold}\ngap {gap}\npress {key}\n"
    sc += "wait 800\nrecord off\n"
    path = os.path.join(Kn.ROOT, "out", "portal-walk.txt"); open(path, "w").write(sc)
    subprocess.run([os.path.join(Kn.ROOT, "build", "fxrun"), "-d", dst, path], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames ({len(frames) / 10:.1f} s real time) -> {out}")
    return rec, files


if __name__ == "__main__":
    main()

"""Shots 1-10 as sprite puppets, joined into one animated GIF (each shot's frames as its comparison sheet shows them).
Run the puppet scripts first: they write out/c128/seq{shot}{tag}.npy.  Usage: python3 c128seq.py"""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M

PICK = {1: "-cell", 2: "-mic", 3: "-cell", 4: "-cell", 5: "-mic", 6: "-cell", 7: "-mic", 8: "-slide", 9: "-K3", 10: "-K3"}
MS = 80                                                             # 12.5 fps, as the 4K frames were taken


def main():
    frames = []
    for n, tag in PICK.items():
        a = np.load(os.path.join(M.OUT, f"seq{n}{tag}.npy"))
        print(f"shot {n}: {len(a)} frames ({tag[1:]})")
        frames += [Image.fromarray(x).resize((640, 400), Image.NEAREST) for x in a]
    out = os.path.join(M.OUT, "puppet1-10.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=MS, loop=0)
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    main()

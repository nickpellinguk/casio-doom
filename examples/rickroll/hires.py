#!/usr/bin/env python3
"""The first 31 s of the 4K source at 12.5 fps, cropped like layers.load (4:3 picture inside the pillarbox,
then 3:2) and scaled to 2x the working size (768 x 512). Cached in out/src/hi2.npy."""
import os, subprocess
import numpy as np

SRC, CACHE, HW, HH = "out/src/rick4k.webm", "out/src/hi2.npy", 768, 512


def load(n=388, offset=0):
    if os.path.exists(CACHE): return np.load(CACHE, mmap_mode="r")
    vf = f"fps=12.5,crop=ih*4/3:ih:(iw-ih*4/3)/2:0,crop=iw:iw*2/3:0:(ih-iw*2/3)/2,scale={HW}:{HH}:flags=area"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", "31.2", "-i", SRC, "-vf", vf, "-frames:v", str(n + offset),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, HH, HW, 3)[offset:]
    np.save(CACHE, a); return np.load(CACHE, mmap_mode="r")

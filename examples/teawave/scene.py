"""Waves (waves.py: symmetric, half stored) with the checkerboard teapot (model.py) over them:
it rises out of the water, spins once and sinks, cut by the wave surface wherever it is under."""
import os
import numpy as np
from PIL import Image
import waves as Wv                 # sets the camera on the ring centre and the taller waves
import model as M
from model import W, H, NF
M.TEASCALE = 1.5
M.BASEY = -1.5
M.TURNS = 2
M.TURNF = Wv.NF                    # one turn per wave loop
HALO = 2                           # light pixels round the teapot's dark outline


def frame(f):
    t = f % Wv.NF
    img = Wv.frame_sym(t)
    _, _, ws = Wv.hit(t)
    tz, col, pid = M.teapot(f, t)
    show = tz < ws
    pid = np.where(show, pid, -1)
    img[show] = col[show]
    edge = np.zeros_like(show); ring = np.zeros_like(show)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(pid, dy, 0), dx, 1)
        edge |= (pid >= 0) & (nb != pid) & ((nb < 0) | (nb > pid))
        ring |= (pid < 0) & (nb >= 0)
    img[edge] = 0                                # outline the teapot
    near = pid >= 0
    for _ in range(HALO):                        # then a light halo in the water round it
        g = near.copy()
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)): g |= np.roll(np.roll(near, dy, 0), dx, 1)
        near = g
    img[near & (pid < 0)] = 1
    return img


if __name__ == "__main__":
    n = M.loop_frames()
    assert M.TURNF == Wv.NF, "one turn must last exactly one wave loop"
    fs = [frame(f) for f in range(n)]
    same = all((fs[M.RISE + k] == fs[M.RISE + M.TURNF + k]).all() for k in range(M.TURNF))
    print(f"{n} frames shown; second turn identical to the first: {same}; frames to store: {n - (M.TURNS - 1) * M.TURNF}")
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(M.HERE, "scene.gif"), save_all=True, append_images=big[1:], duration=80, loop=0)
    sheet = Image.new("L", (W * 4 * 2 + 4, H * 4 * 2 + 4), 128)
    for k, f in enumerate((12, 30, 45, 84)): sheet.paste(big[f], ((k % 2) * (W * 4 + 4), (k // 2) * (H * 4 + 4)))
    sheet.save(os.path.join(M.HERE, "scene-sheet.png"))

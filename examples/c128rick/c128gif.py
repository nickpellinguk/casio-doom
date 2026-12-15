"""All shots' rendered frames (out/c128/frames{n}.npy) -> out/c128/rick-c128.gif at 12.5 fps, 2x. One global
palette (the 16 VIC-II colours) and every frame stored whole (no delta frames, no transparency), so no viewer can
leave remnants of earlier frames."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M

D = os.path.join(M.OUT, sys.argv[1]) if len(sys.argv) > 1 else M.OUT      # e.g. "L" for the layered version
fr = np.concatenate([np.load(os.path.join(D, f"frames{n}.npy")) for n in sorted(M.SHOTS)])
pal = Image.new("P", (1, 1)); pal.putpalette(M.PAL.ravel().tolist() + [0] * (768 - 48))
lut = {tuple(c): k for k, c in enumerate(M.PAL.tolist())}
ims = []
for f in fr:
    idx = np.zeros(f.shape[:2], np.uint8)
    for c, k in lut.items(): idx[(f == c).all(-1)] = k
    im = Image.fromarray(np.repeat(np.repeat(idx, 2, 0), 2, 1), "P"); im.putpalette(pal.getpalette()); ims.append(im)
out = os.path.join(D, "rick-c128.gif")
ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0, optimize=False, disposal=1)
print(len(ims), "frames ->", out)

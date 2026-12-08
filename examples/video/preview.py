import sys, numpy as np
from PIL import Image
import edges as E
src, out, start, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
fr = E.clip(src, start, dur)
ims = [Image.fromarray(np.where(np.pad(f, 2), 40, 200).astype(np.uint8)).resize((3*(E.W+4), 3*(E.H+4)), Image.NEAREST) for f in fr]
ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
print(len(ims), "frames, mean ink", np.mean([f.mean() for f in fr]))

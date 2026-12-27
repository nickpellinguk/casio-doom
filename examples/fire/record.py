"""Play the procedural flame loop (flame.py) natively with the 1-bit video player (examples/video),
check frames against the model, and record the emulator's screen to fire.gif.

    python3 examples/fire/record.py [LOOPS] [TOL]
"""
import os, sys, glob, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "video"))
import numpy as np
from PIL import Image
import player as P, codec as C

FPS = float(os.environ.get('FPS', 11))   # decoding averages ~82k cycles a frame: 11 fps fits
loops = int(sys.argv[1]) if len(sys.argv) > 1 else 1
tol = int(sys.argv[2]) if len(sys.argv) > 2 else 0
light = np.load(os.path.join(HERE, "flame.npy"))
frames = np.concatenate([~light] * loops)[:, :C.H, :C.W]          # player: True = black, 95x63
period = 910000 / FPS
enc = C.encode(frames, tol, budget=int(os.environ.get("BUDGET", 86000)))
delays, dur = P.pace(frames, enc, period)
labels, dst, cs, ss, free, dec = P.build(frames, enc=enc, delays=delays)
print(f"{len(frames)} frames at {FPS} fps: code {cs} bytes, stream {ss} bytes ({ss / len(frames):.0f}/frame), "
      f"{free} bytes of ROM left; unpadded frames {dur.mean():.0f} cycles mean, {dur.max()} max (period {period:.0f})")
rec = os.path.join(P.ROOT, "out", "fire-rec"); os.makedirs(rec, exist_ok=True)
for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
sc = os.path.join(P.ROOT, "out", "fire-rec.txt")
open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {int(1000 / FPS)} {labels['B']:04X}\n"
                    f"wait {int(3 * len(frames) * 1000 / FPS + 300)}\nrecord off\n")
subprocess.run([os.path.join(P.ROOT, "build/fxrun"), "-d", dst, sc], check=True)
got = [np.array(Image.open(f).convert("L")) < 128 for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
print(len(got), "frames recorded")
model = np.array([P.model_screen(d) for d in dec], bool)[:, :C.H, :C.W]
srcerr = [int((model[k] != frames[k]).sum()) for k in range(len(frames))]
print(f'encoder loss against the flame: mean {np.mean(srcerr):.0f} px, max {max(srcerr)}')
def diffs_at(o): return [int((g[:C.H, :C.W] != model[(k + o) % len(model)]).sum()) for k, g in enumerate(got)]
off = min(range(len(model)), key=lambda o: sum(diffs_at(o)))      # recording starts mid-loop
diffs = diffs_at(off)
print(f"pixel diffs against the model: max {max(diffs)}, frames off {sum(d > 0 for d in diffs)}/{len(diffs)}")
ims = [Image.fromarray(np.where(g, 40, 200).astype(np.uint8)).resize((96 * 4, 64 * 4), Image.NEAREST) for g in got]
real = 910000 / max(period, dur.mean())          # overruns are carried, so this is the true rate
print(f'plays at {real:.1f} fps')
tc = [round(i * 100 / real) for i in range(len(ims) + 1)]
gif = os.path.join(HERE, os.environ.get("GIF", "fire.gif"))
ims[0].save(gif, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
print("->", gif)
np.save(os.path.join(P.ROOT, "out", "fire-rec.npy"), np.array(got))

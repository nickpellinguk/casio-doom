"""Convert the split renders to 1-bit halves: DIR/top_*.png -> rows 0-31, DIR/bot_*.png -> rows 32-63.
python3 -I export_halves.py DIR OUT.npz   (True = black pixel, 32 x 96 per half)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import teeth_maps, alpha, grey, bilateral, gauss, equaliser, convert
d, out = sys.argv[1], sys.argv[2]
g0 = grey(f'{d}/top_neutral.png', 1.0); face = alpha(f'{d}/top_neutral.png') > 0.5
gs0 = bilateral(g0); eq = equaliser(np.clip(gs0 + 1.2 * (gs0 - gauss(gs0, 3.0)), 0, 1), face)
res = {}
for f in sorted(os.listdir(d)):
    if not (f.startswith('top_') or f.startswith('bot_')) or not f.endswith('.png') or f.endswith('_teeth.png'): continue
    n = f[:-4]; bits, _ = convert(grey(f'{d}/{f}', 1.0), eq, 5, bgmask=alpha(f'{d}/{f}') < 0.5, teeth=teeth_maps(f'{d}/{f}'))
    res[n] = bits[:32] if n.startswith('top_') else bits[32:]
np.savez_compressed(out, **res); print(len(res), 'halves ->', out)

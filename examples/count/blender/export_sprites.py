"""Halves with a sprite mouth: top halves as export_halves; bottom halves are the render for that pose
with the mouth zone cleared to smooth skin and a pixel-art mouth drawn on (mouth.py).
python3 -I export_sprites.py DIR OUT.npz [preview.png]"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from convert import teeth_maps, alpha, grey, bilateral, gauss, equaliser, convert
import mouth as M
d, out = sys.argv[1], sys.argv[2]
g0 = grey(f'{d}/top_neutral.png', 1.0); face = alpha(f'{d}/top_neutral.png') > 0.5
gs0 = bilateral(g0); eq = equaliser(np.clip(gs0 + 1.2 * (gs0 - gauss(gs0, 3.0)), 0, 1), face)
gn = grey(f'{d}/bot_neutral.png', 1.0); anchor = M.find_anchor(gn)
w = (~M.zone(anchor)).astype(float)                    # skin tone for the zone, filled in from around it
t = eq(bilateral(gn)); tone = gauss(t * w, 3.0) / np.maximum(gauss(w, 3.0), 1e-3)
res = {}
def conv(f): return convert(grey(f'{d}/{f}', 1.0), eq, 5, bgmask=alpha(f'{d}/{f}') < 0.5, teeth=teeth_maps(f'{d}/{f}'))[0]
for f in sorted(os.listdir(d)):
    if f.startswith('top_') and f.endswith('.png') and not f.endswith('_teeth.png'): res[f[:-4]] = conv(f)[:32]
RENDER = {'sil': 'neutral', 'PP': 'mm', 'FF': 'f', 'TH': 'th', 'DD': 'n', 'kk': 'eh', 'CH': 'sh', 'SS': 'ee',
          'nn': 'n', 'RR': 'r', 'aa': 'ah', 'E': 'eh', 'ih': 'ee', 'ou': 'oo'}   # render under each sprite (jaw, cheeks)
for s in M.SHAPES:
    r = RENDER.get(s, s); src = f'bot_{r}.png' if os.path.exists(f'{d}/bot_{r}.png') else 'bot_neutral.png'
    res['bot_' + s] = M.apply(conv(src), tone, s, anchor)[32:]
np.savez_compressed(out, **res); print(len(res), 'halves, anchor', anchor, '->', out)
if len(sys.argv) > 3:
    S = 4; names = list(M.SHAPES); sheet = Image.new('L', (len(names) * (96 * S + 6), 64 * S), 90)
    for i, s in enumerate(names):
        img = np.vstack([res['top_neutral'], res['bot_' + s]])
        sheet.paste(Image.fromarray(np.where(img, 30, 215).astype(np.uint8)).resize((96 * S, 64 * S), Image.NEAREST), (i * (96 * S + 6), 0))
    sheet.save(sys.argv[3])

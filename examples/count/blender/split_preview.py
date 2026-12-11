"""Preview of a split head: top half (rows 0-31) and bottom half (rows 32-63) animated independently.
python3 -I split_preview.py DIR  ->  DIR/split_sheet.png, DIR/split.gif"""
import os, sys, random, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from convert import teeth_maps, alpha, grey, bilateral, gauss, equaliser, convert

d = sys.argv[1]
TOP = 'neutral blink half raise frown worry squint'.split()
BOT = 'neutral ah oh oo ee mm smile sad sneer'.split()
g0 = grey(f'{d}/top_neutral.png', 1.0); face = alpha(f'{d}/top_neutral.png') > 0.5
gs0 = bilateral(g0); eq = equaliser(np.clip(gs0 + 1.2 * (gs0 - gauss(gs0, 3.0)), 0, 1), face)

def frames(kind, names, rows):
    out = {}
    for n in names:
        g = grey(f'{d}/{kind}_{n}.png', 1.0); bits, edge = convert(g, eq, 5, bgmask=alpha(f'{d}/{kind}_{n}.png') < 0.5, teeth=teeth_maps(f'{d}/{kind}_{n}.png'))
        out[n] = dict(grey=g[rows], bits=bits[rows], edge=edge[rows])
    return out
top, bot = frames('top', TOP, slice(0, 32)), frames('bot', BOT, slice(32, 64))

def img(a, kind):
    if kind == 'grey': return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return Image.fromarray(np.where(a, 30, 215).astype(np.uint8))   # set bit = dark LCD pixel

S = 3
def tile(t, b, kind):
    im = Image.new('L', (96, 64)); im.paste(img(top[t][kind], kind), (0, 0)); im.paste(img(bot[b][kind], kind), (0, 32))
    return im.resize((96 * S, 64 * S), Image.NEAREST)

# sheet: each column is a pairing; rows are grey / edge-aware 3 / edges
pairs = [('neutral', 'neutral'), ('blink', 'mm'), ('raise', 'ah'), ('frown', 'sneer'), ('worry', 'sad'),
         ('squint', 'smile'), ('half', 'oo'), ('neutral', 'ee'), ('raise', 'smile'), ('frown', 'ah')]
W, H = 96 * S + 6, 64 * S + 16
sheet = Image.new('L', (len(pairs) * W, 3 * H), 60); dr = ImageDraw.Draw(sheet)
for i, (t, b) in enumerate(pairs):
    for j, k in enumerate(['grey', 'bits', 'edge']):
        sheet.paste(tile(t, b, k), (i * W, j * H + 14)); dr.text((i * W + 2, j * H + 1), f'{t} / {b} - {k}', fill=255)
sheet.save(f'{d}/split_sheet.png')

# animation: the eyes blink and emote on their own clock, the mouth talks on another
random.seed(3); seq_t, seq_b = [], []
moods = ['neutral', 'raise', 'frown', 'worry', 'squint']
while len(seq_t) < 144:
    m = random.choice(moods); hold = random.randint(10, 24)
    seq_t += [m] * hold
    if random.random() < 0.6: seq_t += ['half', 'blink', 'half']
talk = ['ah', 'oh', 'ee', 'mm', 'oo', 'neutral', 'ah', 'ee']
while len(seq_b) < 144:
    if random.random() < 0.25: seq_b += [random.choice(['smile', 'sad', 'sneer', 'neutral'])] * random.randint(6, 12)
    else: seq_b += [random.choice(talk)] * random.randint(2, 3)
fr = []
for t, b in zip(seq_t[:144], seq_b[:144]):
    f = Image.new('L', (2 * 96 * S + 6, 64 * S), 60); f.paste(tile(t, b, 'grey'), (0, 0)); f.paste(tile(t, b, 'bits'), (96 * S + 6, 0))
    fr.append(f.convert('P'))
fr[0].save(f'{d}/split.gif', save_all=True, append_images=fr[1:], duration=83, loop=0)

"""Render the expression set as full-screen close-ups (4x the LCD) into the directory given."""
import bpy, os, sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render_face.py')).read())
OUT = sys.argv[sys.argv.index('--') + 1]; os.makedirs(OUT, exist_ok=True)
B, LC, UL, LL, EYE = 'MSTR-Eyebrow.L', 'ACT-Lips_Corner.L', 'MSTR-UpperLip', 'MSTR-LowerLip', 'MSTR-Eye.L'
LIDS = 'ACT-Eyelid_Upper.L'
EXPR = {
    'neutral':   {},
    'blink':     dict(l=(LIDS, 'loc', 1, -0.045)),
    'half':      dict(l=(LIDS, 'loc', 1, -0.022)),
    'brows_up':  dict(b=(B, 'loc', 1, 0.012)),
    'frown':     dict(b=(B, 'loc', 1, -0.010)),
    'look_l':    dict(e=(EYE, 'rot', 2, 0.35)),
    'look_r':    dict(e=(EYE, 'rot', 2, -0.35)),
    'smile':     dict(c=(LC, 'loc', 1, 0.018)),
    'smile_w':   dict(c=(LC, 'loc', 1, 0.015), w=(LC, 'loc', 0, 0.010)),
    'sad':       dict(c=(LC, 'loc', 1, -0.015), b=(B, 'loc', 1, 0.006)),
    'ah':        dict(jaw=(None,)),
    'ee':        dict(w=(LC, 'loc', 0, 0.014), u=(UL, 'loc', 1, 0.004)),
    'oo':        dict(w=(LC, 'loc', 0, -0.014)),
    'ah2':       dict(jaw=(None,)),
    'smile2':    dict(c=(LC, 'loc', 1, 0.009)),
    'frown2':    dict(b=(B, 'loc', 1, -0.005)),
}
for name, ctl in EXPR.items():
    jaw = 0
    if 'jaw' in ctl: ctl = dict(u=(UL, 'loc', 1, 0.004)); jaw = 22
    if name == 'ah2': jaw = 11
    if name == 'ee': jaw = 6
    if name == 'oo': jaw = 12
    pose(jaw=jaw, **ctl); shoot(f'{OUT}/{name}.png')

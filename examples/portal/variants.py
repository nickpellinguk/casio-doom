"""Renders a contact sheet of Portal variations at 95x63 (shown x3)."""
from PIL import Image, ImageDraw
import portal as P

def wall(c, n, r, ra=2.0, rb=2.8): return P.portal(c, n, r, ra, rb)
W, H, D = P.W, P.H, P.D
FAR = lambda x, y: wall((x, y, D), (0, 0, -1), (1, 0, 0))
BACK = lambda x, y: wall((x, y, 0.0), (0, 0, 1), (-1, 0, 0))
LEFT = lambda z, y: wall((0.0, y, z), (1, 0, 0), (0, 0, -1))
RIGHT = lambda z, y: wall((W, y, z), (-1, 0, 0), (0, 0, 1))
def FLOOR(x, z, r=2.4, rim=0):
    p = P.portal((x, 0.0, z), (0, 1, 0), (-1, 0, 0), r, r, (0, 0, -1)); p['rim'] = rim; return p
CEIL = lambda x, z, r=2.4: P.portal((x, H, z), (0, -1, 0), (1, 0, 0), r, r, (0, 0, -1))

V0 = {
 '1 wall-floor, pulled back': dict(PA=FAR(7, 4.4), PB=FLOOR(5, 6.5), CUBE=((5, 0, 9.5), (8, 3, 12.5)),
     EYE=(4.5, 7.5, .3), YAW=6, PITCH=-38, FOV=70),
 '2 as 1, plain floor': dict(PA=FAR(7, 4.4), PB=FLOOR(5, 6.5), CUBE=((5, 0, 9.5), (8, 3, 12.5)),
     EYE=(4.5, 7.5, .3), YAW=6, PITCH=-38, FOV=70, FLOOR_SEAMS=False),
 '3 left wall-right wall': dict(PA=LEFT(9, 2.8), PB=RIGHT(9, 2.8), CUBE=((5, 0, 11), (7.5, 2.5, 13.5)),
     EYE=(6, 3, .5), YAW=0, PITCH=-8, FOV=75),
 '4 far wall-left wall': dict(PA=FAR(8.5, 2.8), PB=LEFT(9, 2.8), CUBE=((4, 0, 6), (6.5, 2.5, 8.5)),
     EYE=(7, 3, .5), YAW=-12, PITCH=-6, FOV=75),
 '5 floor-ceiling shaft': dict(PA=FLOOR(6, 7, 2.6), PB=CEIL(6, 7, 2.6), CUBE=((8.5, 0, 9), (11, 2.5, 11.5)),
     EYE=(6, 7, 1), YAW=0, PITCH=-45, FOV=75, MAXB=3),
 '6 far wall-back wall': dict(PA=FAR(5, 2.8), PB=BACK(7, 2.8), CUBE=((7, 0, 8), (9.5, 2.5, 10.5)),
     EYE=(6, 3, 3), YAW=-5, PITCH=-8, FOV=70, MAXB=2),
}
V = {
 '7 plain floor, white rim': dict(PA=FAR(7, 4.4), PB=FLOOR(5, 6.5, 2.4, 1), CUBE=((5, 0, 9.5), (8, 3, 12.5)),
     EYE=(4.5, 7.5, .3), YAW=6, PITCH=-38, FOV=70, FLOOR_SEAMS=False),
 '8 as 7, steeper, bigger hole': dict(PA=FAR(6, 4.6), PB=FLOOR(5, 5.5, 3.0, 1), CUBE=((4.5, 0, 10), (7.5, 3, 13)),
     EYE=(5, 7.6, .3), YAW=0, PITCH=-48, FOV=75, FLOOR_SEAMS=False),
 '9 far-left, cube to the right': dict(PA=FAR(5, 2.8), PB=LEFT(8, 2.8), CUBE=((8, 0, 9), (10.5, 2.5, 11.5)),
     EYE=(8, 3.5, .5), YAW=-15, PITCH=-8, FOV=75),
 '10 far-left, plain floor': dict(PA=FAR(5, 2.8), PB=LEFT(8, 2.8), CUBE=((8, 0, 9), (10.5, 2.5, 11.5)),
     EYE=(8, 3.5, .5), YAW=-15, PITCH=-8, FOV=75, FLOOR_SEAMS=False),
 '11 left-right, cube off centre': dict(PA=LEFT(9, 2.8), PB=RIGHT(6, 2.8), CUBE=((7.5, 0, 9.5), (10, 2.5, 12)),
     EYE=(4, 3.5, .5), YAW=10, PITCH=-8, FOV=75),
 '12 shaft, plain floor, white rim': dict(PA=FLOOR(6, 7, 2.6, 1), PB=CEIL(6, 7, 2.6), CUBE=((8.5, 0, 9), (11, 2.5, 11.5)),
     EYE=(6, 7, 1), YAW=0, PITCH=-45, FOV=75, MAXB=3, FLOOR_SEAMS=False),
}
DEFAULT = dict(FLOOR_SEAMS=True, MAXB=2)

def render_variant(opts, w=95, h=63, ss=1):
    for k, v in {**DEFAULT, **opts}.items(): setattr(P, k, v)
    P.LINK = ((P.PA, P.PB), (P.PB, P.PA))
    return P.render(w, h, ss)

def sheet_of(vs, out):
    sheet = Image.new('L', (2 * 300, 3 * 210), 255); dr = ImageDraw.Draw(sheet)
    for n, (name, o) in enumerate(vs.items()):
        im = render_variant(o).resize((285, 189), Image.NEAREST)
        x, y = (n % 2) * 300 + 7, (n // 2) * 210 + 18
        sheet.paste(im, (x, y)); dr.text((x, y - 14), name, fill=0)
    sheet.save(out)

if __name__ == '__main__':
    sheet_of(V0, 'variants-1.png'); sheet_of(V, 'variants-2.png')
    for key, out in (('8 as 7, steeper, bigger hole', 'portal-floor-hole.png'), ('10 far-left, plain floor', 'portal-two-walls.png')):
        render_variant(V[key], 570, 378, 2).save(out)

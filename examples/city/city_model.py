"""Python model of the fx-7000G city program (city.fx), line for line.

The calculator works in degrees, so the block hash is
Frac(Abs(43758 sin(744C + 4482D))), and building height is 4 + 26 v^2
(or a plaza if v < .15). Each pixel tests the 2 x 2 blocks around its ground
point on the camera's side, since no building is tall enough to lean
further than one block.
"""
import math
from PIL import Image
CX, CY = 120.65, 60.0       # camera above the ground (height 110), over the street found by find()
GX0, GY0 = CX - 60.1, CY - 40.1   # ground point of pixel (I, J); the .1 keeps U, V off zero
fr = lambda v: v - int(v)

def hval(C, D):
    return fr(abs(43758 * math.sin(math.radians(744 * C + 4482 * D))))

def block(C, D, P, Q, U, V, st):
    E = (24 * C + 12 - P) / U; F = 8 / abs(U); G = (24 * D + 12 - Q) / V; H = 8 / abs(V)
    R = hval(C, D)
    if R < .15: return
    R = 110 * (.04 + .24 * R * R)
    S = max(E - F, G - H); T = min(E + F, G + H)
    T = min(T, R)
    if S > T or T <= st['Z']: return
    st.update(Z=T)

def pixel(I, J):
    if abs(I - 48) <= 1 and abs(J - 32) <= 3: return 1      # the car
    P, Q = 1.25 * I + GX0, 1.25 * J + GY0
    st = dict(Z=0, N=0, K=0, W=0)
    A, B = int(P / 24), int(Q / 24)
    U, V = (CX - P) / 110, (CY - Q) / 110
    L, M = (1 if U > 0 else -1), (1 if V > 0 else -1)
    for C, D in ((A, B), (A + L, B), (A, B + M)):
        block(C, D, P, Q, U, V, st)
    Z = st['Z']
    cd = lambda d: math.cos(math.radians(d)); sd = lambda d: math.sin(math.radians(d))
    if Z > 0:                                   # roof rim, or a wall (which is on the rim)
        return 1 if cd(15 * (P + U * Z)) > .26 or cd(15 * (Q + V * Z)) > .26 else 0
    E, F = cd(15 * P), cd(15 * Q)
    if E <= .5 and F <= .5: return 1            # plaza
    if E <= .5 and F > .99: return 1
    if F <= .5 and E > .99: return 1
    return 0

def render():
    img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            if pixel(I, J): px[I - 1, 63 - J] = 0
    return img

def find():
    """Streets (vertical, at x = 24k) with low buildings on both sides, and
    buildings above and below."""
    for k in range(2, 8):
        for j in range(2, 6):
            hs = [hval(k - 1, j), hval(k, j), hval(k - 1, j - 1), hval(k, j - 1), hval(k - 1, j + 1), hval(k, j + 1)]
            if min(hs) >= .15 and max(hs[:2]) < .55: print(k, j, [round(4 + 26 * v * v, 1) for v in hs])

if __name__ == '__main__':
    find()
    render().resize((380, 252), Image.NEAREST).save('city-model.png')

"""Python model of the fx-7000G valley program (valley.fx), line for line."""
import math
from PIL import Image
sd = lambda d: math.sin(math.radians(d))
frac = lambda v: v - int(v)          # the calculator's Frac (towards zero)

def pixel(I, J):
    U, V, W = I - 47.9, .9945 * J - 25.91, 59.64 - .1045 * J
    L, M, G, H, K = U / abs(U), V / abs(V), 1 / abs(U), 1 / abs(V), 1 / W
    D, E, F = .1 / U + .5 * G, .5 * H - .1 / V, .5 * K
    A, B, C = 0, 1, -4
    while True:
        if D < E and D < F: A += L; T = D; D += G; N = 0
        elif E < F: B += M; T = E; E += H; N = 1
        else: C += 1; T = F; F += K; N = 2
        if B > 10: return 0
        if (B < 0 or (C > 9 and B < 9) or (4 < B < 7 and 3 < C < 7 and abs(A) < 5)
                or B < int(abs(A) - 2 + .8 * sd(51.57 * C + 57.3 * A))): break
    P, Q, R = .4 + T * U, 1.6 + T * V, T * W - 3.5
    if N != 1:
        if frac(Q) < .76 - .06 * sd(1440 * (P + R)): return 1
        if N == 0: P = Q
        if N == 2: R = Q
    cd = lambda d: math.cos(math.radians(d))
    if cd(360 * P) > .9: return 1
    return 1 if cd(360 * R) > .9 else 0

def render():
    img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            if pixel(I, J): px[I - 1, 63 - J] = 0
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('valley-model.png')

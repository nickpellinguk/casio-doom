"""Python model of the fx-7000G portal program (portal.fx), line for line."""
import math
from PIL import Image
cos = lambda d: math.cos(math.radians(d))

def pixel(I, J):
    Z = .1392 * J + 56.85; U = I - 48 - .364 * Z; V = 1.054 * J - 42.9; W = Z + .364 * I - 17.47
    P, Q, R = 8, 3.5, .5
    for _ in range(50):
        T = (6 - P + 6 * U / abs(U)) / U
        D = (4.5 - Q + 4.5 * V / abs(V)) / V; T = min(T, D)
        D = (7.5 - R + 7.5 * W / abs(W)) / W; T = min(T, D)
        A, B, C = P + T * U, Q + T * V, R + T * W
        D, E, F = P - 8.5, Q - 2.8, R - 11.5                 # sphere, radius 1.2, floating
        H = D * U + E * V + F * W; G = U * U + V * V + W * W
        N = H * H - G * (D * D + E * E + F * F - 1.44)
        if N > 0 and H < 0:
            N = (-H - math.sqrt(N)) / G
            if N > 0 and N < T:                               # black, with a highlight up, left and front
                return 1 if E + N * V - D - N * U - 2 * (F + N * W) < 2.75 else 0
        H = 9
        if C > 14.99: H = A - 5
        if A < .01: H = C - 8
        E = (H / 2) ** 2 + ((B - 2.8) / 2.8) ** 2
        if E < 1:
            if E > .67: return 1
            if A < .01: P, R = 5 + H, 15
            else: P, R = 0, 8 + H
            Q = B; U, W = W, U
            continue
        S = 1 if (1 + cos(120 * A)) * (1 + cos(120 * B)) * (1 + cos(120 * C)) < .1 else 0
        if B < .01: S = 1 - S
        return S
    return 1

def render():
    img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            if pixel(I, J): px[I - 1, 63 - J] = 0
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('portal-model.png')

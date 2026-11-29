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
        D = (9.25 - P) / U; E = 1.25 / abs(U); N, F, S = D - E, D + E, 0
        D = (1.25 - Q) / V; E = 1.25 / abs(V); H = D - E
        if H > N: S, N = 1, H
        F = min(F, D + E)
        D = (9.25 - R) / W; E = 1.25 / abs(W); H = D - E
        if H > N: S, N = 2, H
        F = min(F, D + E)
        if N < F and N > 0 and N < T:                       # cube
            if S < 2: return 1
            k = int(abs(P + N * U - 9.25)) + int(abs(Q + N * V - 1.25)) + int(abs(R + N * W - 9.25))
            return 1 if k >= 2 else 0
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

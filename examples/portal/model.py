"""Python model of the fx-7000G portal program (portal.fx), line for line."""
import math
from PIL import Image
cos = lambda d: math.cos(math.radians(d))

def pixel(I, J):
    Z = .2419 * J + 52.32; U = I - 48 - .364 * Z; V = 1.033 * J - 48.97; W = Z + .364 * I - 17.47
    P, Q, R = 2, 0, -7
    for _ in range(50):
        T = 6 / abs(U) - P / U
        D = 4.5 / abs(V) - Q / V; T = min(T, D)
        D = 7.5 / abs(W) - R / W; T = min(T, D)
        A, B, C = P + T * U, Q + T * V, R + T * W
        H = 9
        if C > 7.4: H = A + 1
        if A < -5.9: H = C - .5
        E = (H / 2) ** 2 + ((B + 1.7) / 2.8) ** 2
        if E < 1:
            if E > .67: return 0 if (A < -5.9 or B < -4.4 or C < -7.4) else 1
            if A < -5.9: P, R = H - 1, 7.5
            else: P, R = -6, .5 + H
            Q = B; U, W = W, U
            continue
        S = 1 if (1 + cos(120 * A)) * (1 - cos(120 * B)) * (1 - cos(120 * C)) < .1 else 0
        if A < -5.9: S = 1 - S
        if B < -4.4: S = 1 - S
        if C < -7.4: S = 1 - S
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

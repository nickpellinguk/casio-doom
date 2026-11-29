"""Python model of the fx-7000G glass program (glass.fx), line for line."""
import math
from PIL import Image

def pixel(I, J):
    U, V, W = I - 48, .9272 * J - 67.83, .3746 * J + 82.45
    L = math.sqrt(U * U + V * V + W * W); U, V, W = U / L, V / L, W / L
    P, Q, R = 0, 1.5, -4.1
    B = Q * V + R * W; D = B * B - 18.06
    if D > 0 and B < 0:
        T = -B - math.sqrt(D); P, Q, R = P + T * U, Q + T * V, R + T * W
        C = -(P * U + Q * V + R * W)
        if C < .243: return 1
        F = C / 1.5 - math.sqrt(1 - (1 - C * C) / 2.25)
        U, V, W = U / 1.5 + F * P, V / 1.5 + F * Q, W / 1.5 + F * R
        T = -2 * (P * U + Q * V + R * W); P, Q, R = P + T * U, Q + T * V, R + T * W
        C = P * U + Q * V + R * W; K = 1 - 2.25 * (1 - C * C)
        if K < 0: return 1
        F = C - math.sqrt(K) / 1.5
        U, V, W = U - F * P, V - F * Q, W - F * R   # 1/1.5 of the true direction
    if V >= 0: return 0
    T = (-1.5 - Q) / V; A, C = P + T * U, R + T * W
    if A * A + C * C > 36: return 1
    cs = lambda d: math.cos(math.radians(d))
    return 0 if cs(300 * A) * cs(300 * C) < 0 else 1

def render():
    img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            if pixel(I, J): px[I - 1, 63 - J] = 0
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('glass-model.png')

"""Python model of the revised FX-8000G teapot (screen.fx, trace.fx,
tube.fx), statement for statement, to compare with the emulator."""
import math
from PIL import Image
fr = lambda v: v - int(v)
dg = math.radians
SP = [(1.7, .862, .35), (2.15, .981, .30), (2.404, 1.197, .25), (2.537, 1.472, .20), (2.63, 1.765, .17),
      (2.758, 2.038, .15), (3.0, 2.25, .13), (3.25, 2.42, .12)]
HA = [(-1.55, 2.138), (-2.1, 2.13), (-2.519, 2.095), (-2.78, 1.98), (-2.85, 1.8), (-2.8, 1.5),
      (-2.634, 1.254), (-2.35, .98), (-1.95, .75)]

def tube(A, B, Z, pts, radii, K):
    """Returns Q, the 1-based piece hit, or 0."""
    for q in range(len(pts) - 1):
        C, D = pts[q]; E, F = pts[q + 1]; G = radii[q]; H = radii[q + 1] - radii[q]
        S = ((A - C) * (E - C) + (B - D) * (F - D)) / ((E - C) ** 2 + (F - D) ** 2)
        S = min(1, max(0, S)); T = G + H * S; U = K if K > 0 else -K * T
        if ((A - C - S * (E - C)) ** 2 + (B - D - S * (F - D)) ** 2) / T ** 2 + (Z / U) ** 2 < 1: return q + 1
    return 0

def trace(M, N):
    A = .068 * M - 3.114
    if A < -3.05 or A > 3.35: return 0, 0
    L = .07503 * N - 1.201
    if L - .956 > 3.15 or L + .956 < .15: return 0, 0
    Z = 2.05
    while Z >= -2.05 - 1e-9:
        B = L + .4663 * Z; R = math.sqrt(A * A + Z * Z)
        body = ((.15 <= B <= .9 and R < -.9117 * B * B + 1.6647 * B + 1.2451) or
                (.9 < B <= 2.4 and R < -.1476 * B * B + .1357 * B + 2.012))
        if not body and B > 2.4 and ((R - 1.44) / .06) ** 2 + ((B - 2.4) / .1) ** 2 < 1: return 1, 0
        if not body: body = ((2.4 <= B <= 2.42 and R < 1.3) or
                             (2.42 < B <= 2.7 and R < .75 + .55 * math.cos(dg(600 * (B - 2.42)))))
        if body:
            s = int(math.degrees(math.atan(Z / A)) / 30 + 3) + int(B / .3)
            return 1, 1 if fr(s / 2) == 0 else 0
        if (2.7 < B < 2.9 and R < .2) or (R / .36) ** 2 + ((B - 3) / .15) ** 2 < 1:
            return 2, 1 if fr(int(math.degrees(math.atan(Z / A)) / 45 + 2) / 2) == 0 else 0
        for w, ok, pts, radii, K in ((3, abs(Z) < .4 and A > 1.3 and B < 2.3, [p[:2] for p in SP], [p[2] for p in SP], -.8),
                                     (4, abs(Z) < .18 and A < -1.4, HA, [.1] * 9, .18)):
            if ok:
                Q = tube(A, B, Z, pts, radii, K)
                if Q:
                    if Z > 0: Q += 1
                    return w, 1 if fr(Q / 2) != 0 else 0
        Z -= .05
    return 0, 0

def render():
    img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            X, Y = trace(I, J); black = False
            if X == 1: black = Y == 1
            else:
                if any((w := trace(I + a, J + b)[0]) != 0 and w != X for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                    black = True
                elif X != 0: black = Y == 1
            if black: px[I - 1, 63 - J] = 0
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('calc-model.png')

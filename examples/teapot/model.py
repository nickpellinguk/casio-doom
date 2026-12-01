"""Python model of the FX-8000G teapot program (screen.fx and trace.fx)."""
import math
from PIL import Image
fr = lambda v: v - int(v)

def trace(M, N, stats=None):
    A = .3158 * M - 13.66
    if abs(A - .25) > 12.75: return 0
    B, Z = .3577 * N - .192, 8.0
    if B > 24.5 or B < 0: return 0
    while Z >= -8:
        if stats is not None: stats[0] += 1
        R = A * A + Z * Z
        if B >= 0 and R / 64 + ((B - 6) / 6.2) ** 2 < 1: k = 5; break
        if 10.6 <= B <= 11.9 and R < 31.36: return 2
        if B >= 11.9 and R / 21 + ((B - 11.9) / 2.4) ** 2 < 1: k = 5; break
        if R + (B - 14.6) ** 2 < 1.69: return 1
        if A < -6.5 and (math.sqrt((A + 8.2) ** 2 + ((B - 6.6) / 1.15) ** 2) - 3.4) ** 2 + Z * Z < .7225: return 1
        S = (A + B - 10.5) / 11
        if 0 <= S <= 1 and (A - 6.5 - 5.5 * S) ** 2 + (B - 4 - 5.5 * S) ** 2 + Z * Z < (2 - S) ** 2: return 1
        Z -= .3; B -= .1595
    else:
        return 0
    sec = int(math.degrees(math.atan(Z / A)) / 30 + 3)
    return 2 if fr((sec + int(B / 2)) / 2) == 0 else 1

def render():
    stats = [0]; img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            W = trace(I, J, stats)
            if W == 2 or (W == 0 and any(trace(I + a, J + b, stats) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))):
                px[I - 1, 63 - J] = 0
    print(stats[0], 'march steps,', round(stats[0] / 5985, 1), 'per pixel')
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('teapot-model.png')

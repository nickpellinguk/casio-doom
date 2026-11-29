"""Python model of the fx-7000G corridor program (corridor.fx), pixel for pixel."""
import math
from PIL import Image

def render(off=0.0):
    """off: how far round the ring the camera has walked, in degrees."""
    img = Image.new('L', (95, 63), 255); px = img.load()
    def plot(i, j): px[i - 1, 63 - j] = 0
    for I in range(1, 96):
        G = I - 48
        A = -.92718 * G - 25.41; B = 62.89 - .37461 * G
        C = A * A + B * B; D = 21 * A
        T = (math.sqrt(D * D + 135 * C) - D) / C
        E = D * D - 185 * C
        if E >= 0 and A < 0: T = (-D - math.sqrt(E)) / C
        L = min(3 / T, 31)
        def line(a, b):
            for j in range(round(a), round(b) + 1): plot(I, j)
        line(32 - L, 32 - .85 * L); line(32 + .85 * L, 32 + L)       # top and bottom bands
        if abs(((math.degrees(math.atan(T * B / (21 + T * A))) + off) / 10) % 1 - .5) <= .35:
            line(32 - .7 * L, 32 - .1 * L); line(32 + .1 * L, 32 + .7 * L)   # panel insets
        J = 1
        while J < 64:
            V = abs(J - 32)
            if V <= L:
                if J < 32: J = int(32 + L)
            else:
                Q = 3 / V; P = 21 + Q * A; Z = Q * B; R = math.hypot(P, Z)
                if J < 32:
                    if (int((math.degrees(math.atan(Z / P)) + off) / 5) + int(.5 * R)) % 2 == 0: plot(I, J)
                elif (.75 * R) % 1 >= .3: plot(I, J)
            J += 1
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('corridor-model.png')

"""The best fire I can simulate offline, for recording: a 2D stable-fluids simulation (Stam), at
4x the LCD's resolution, with temperature driving buoyancy, vorticity confinement for curling
tongues, and a flickering fuel bed. The temperature field is then drawn as clean 1-bit shapes so
it suits the screen (and a column-transition video codec): paper, a black flame, a white hot core
inside it, and sparks.

    python3 examples/fire/sim.py [SECONDS]      # writes sim.gif (and sim.npy: the 1-bit frames)
"""
import os, sys
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, S = 96, 64, 12, int(os.environ.get("S", 2))              # LCD size, frame rate, simulation scale
GW, GH = W * S, H * S
rng = np.random.default_rng(3)
COOL, BUOY, TURB, VORT = (float(os.environ.get(k, d)) for k, d in
    [('COOL', 0.985), ('BUOY', 0.35), ('TURB', 0.02), ('VORT', 0.1)])
PATCH = int(os.environ.get('PATCH', 16))
EDGE, CORE = float(os.environ.get('EDGE', 0.12)), float(os.environ.get('CORE', 1.0))
yy, xx = np.mgrid[0:GH, 0:GW].astype(np.float32)
kx = np.fft.fftfreq(GW)[None, :] * 2 * np.pi; ky = np.fft.fftfreq(GH)[:, None] * 2 * np.pi
K2 = (2 - 2 * np.cos(kx)) + (2 - 2 * np.cos(ky)); K2[0, 0] = 1

def advect(f, u, v, dt):
    return cv2.remap(f, xx - u * dt, yy - v * dt, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def project(u, v):
    """Make the velocity divergence-free (periodic FFT Poisson solve)."""
    div = (np.roll(u, -1, 1) - np.roll(u, 1, 1) + np.roll(v, -1, 0) - np.roll(v, 1, 0)) / 2
    p = np.real(np.fft.ifft2(np.fft.fft2(div) / -K2))
    u = u - (np.roll(p, -1, 1) - np.roll(p, 1, 1)) / 2
    v = v - (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / 2
    return u.astype(np.float32), v.astype(np.float32)

def vorticity(u, v, eps):
    w = (np.roll(v, -1, 1) - np.roll(v, 1, 1) - np.roll(u, -1, 0) + np.roll(u, 1, 0)) / 2
    a = np.abs(w)
    gx = (np.roll(a, -1, 1) - np.roll(a, 1, 1)) / 2; gy = (np.roll(a, -1, 0) - np.roll(a, 1, 0)) / 2
    n = np.sqrt(gx * gx + gy * gy) + 1e-5; gx /= n; gy /= n
    return u + eps * gy * w, v - eps * gx * w

def smooth_noise(n, scale):
    k = max(2, n // scale)
    return cv2.resize(rng.random((1, k)).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]

def simulate(seconds, substeps=3):
    u = np.zeros((GH, GW), np.float32); v = np.zeros_like(u); T = np.zeros_like(u)
    prof = np.clip(1 - ((xx[0] - GW / 2) / (GW * 0.34)) ** 2, 0, 1).astype(np.float32)
    damp = np.clip((yy - 6) / 30, 0, 1)                    # the top rows soak up heat and motion
    SRC = 6 * S; ys = np.arange(SRC)[::-1][:, None] / SRC
    src = ((ys < 1 - np.abs(xx[0] - GW / 2)[None, :] / (GW * 0.36)) * (ys < 0.5)).astype(np.float32)
    bed_a, bed_b = smooth_noise(GW, 12), smooth_noise(GW, 12)
    dt = 1.0; out = []
    total = int(seconds * FPS) + 48                         # 4 s of warm-up are dropped
    for f in range(total):
        if f % 3 == 0: bed_a, bed_b = bed_b, smooth_noise(GW, PATCH)
        mix = (f % 3) / 3
        bed = (bed_a * (1 - mix) + bed_b * mix) * prof
        for _ in range(substeps):
            T[-SRC:] = np.maximum(T[-SRC:], src * (0.5 + 1.0 * bed))           # fuel: a log-shaped glowing bed
            v[-SRC:] -= 0.3 * src * bed                                         # gas leaving the bed
            v -= BUOY * T * dt                                                # buoyancy: hot rises
            u += (rng.random(u.shape, np.float32) - 0.5) * TURB * T          # turbulence
            u, v = vorticity(u, v, VORT)
            u, v = project(u, v)
            u, v = advect(u, u, v, dt), advect(v, u, v, dt)
            T = advect(T, u, v, dt) * COOL - 0.002                           # cooling
            T = np.clip(T, 0, None) * damp
            u *= damp; v *= damp
        if f >= 48: out.append(cv2.GaussianBlur(cv2.resize(T, (W, H), interpolation=cv2.INTER_AREA), (3, 3), 0.7))
    return out

def draw(t):
    """Paper, black flame (warm), white hot core inside it."""
    flame = t > EDGE
    core = cv2.erode((t > CORE).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    px = ~flame | core                                      # True = light pixel
    return px

def save_gif(frames, path):
    ims = [Image.fromarray(np.where(f, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)

if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    temps = simulate(secs)
    np.save(os.path.join(HERE, "temps.npy"), np.array(temps, np.float16))
    frames = [draw(t) for t in temps]
    np.save(os.path.join(HERE, "sim.npy"), np.array(frames))
    save_gif(frames, os.path.join(HERE, "sim.gif")); print(len(frames), "frames")

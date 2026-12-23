"""Mondo Casio: a square tunnel five layers deep, walls XOR-filled, pumping on the 130 bpm beat (Python model).

Like the trench run's filled panels (examples/trench), but walled on all four sides and seen straight down the
middle. Six square rings, each DEPTH times the size of the one outside it and turned TWIST degrees further
clockwise, bound five layers of wall. Each wall panel (a quad between two rings) is filled, alternate panels
around and along the tunnel, so they make a checker; the fill is XOR, as the edge-flag filler would do it.
On each beat the tunnel's size swells from LOW to HIGH times its rest and eases back (beat.py's pump). Two beats
of that; then two beats where it also spins SPIN degrees clockwise as it swells; then a vortex: every ring
spinning clockwise, all at one speed at first, then each one inward
drifting a little faster (VSWIRL, over VSPREAD frames) so the pattern turns kaleidoscopic; still pumping.
usage: python3 examples/mondo/tunnel.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw
import beat as B

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
OUTER = 120                                 # outer ring's side at rest, px (beyond the screen)
DEPTH = 0.55                                # each ring's size against the one outside it
TWIST = 15                                  # degrees each ring turns further than the one outside it
LAYERS = 5
LOW, HIGH = 1.0, 1.35
SPIN = 90                                   # degrees a spin-pump beat turns the square tunnel (its symmetry; 4 / n x this for n sides)
VSPIN = 14                                  # vortex: degrees per frame the outer ring turns, at full speed
VSWIRL = 0.12                               # vortex: in the end each ring inward turns this much faster than the one outside
VSPREAD = 24                                # vortex: frames over which the rings drift apart in speed (from all the same)
VRAMP = 6                                   # vortex: frames to reach full speed
FRAMES = B.BEAT * 4 * 9                     # 2 pump beats, 2 spin-pump beats, then 32 beats of vortex


def angle(t, j, n=4):
    """Degrees ring j is turned at frame t: pump beats 0-1 fixed; spin-pump beats 2-3 each snap SPIN round
    clockwise, as the pump rises, and stay; then the vortex, every ring spinning, the inner ones faster."""
    base = TWIST * j
    b, f = divmod(t, B.BEAT)
    if b < 2: return base
    if b < 4:
        e = min(1.0, f / B.RISE) if f < B.RISE else 1.0
        return base + SPIN * 4 / n * (b - 2 + e)
    v = t - 4 * B.BEAT                                                              # vortex frames
    run = sum(min(1.0, (i + 1) / VRAMP) * (1 + VSWIRL * j * min(1.0, i / VSPREAD)) for i in range(v))
    return base + 2 * SPIN * 4 / n + VSPIN * run                       # all together at first, then each inward a bit faster


def rings(t, n=4, reach=np.sqrt(2) / 2):
    """Each ring's n corners; reach is the outer ring's corner distance from the centre, in OUTERs at rest."""
    k = LOW + (HIGH - LOW) * B.heart(t)
    out = []
    for j in range(LAYERS + 1):
        a, r = np.radians(angle(t, j, n)), OUTER * reach * k * DEPTH ** j
        out.append([(W / 2 + r * np.cos(a + np.pi * (1.25 + 2 * i / n)), H / 2 + r * np.sin(a + np.pi * (1.25 + 2 * i / n)))
                    for i in range(n)])
    return out


def frame(t, n=4, reach=np.sqrt(2) / 2):
    img = np.zeros((H, W), np.uint8)
    R = rings(t, n, reach)
    for j in range(LAYERS):
        for side in range(n):
            if (j + side) % 2: continue
            q = [R[j][side], R[j][(side + 1) % n], R[j + 1][(side + 1) % n], R[j + 1][side]]
            m = Image.new("1", (W, H)); ImageDraw.Draw(m).polygon(q, fill=1)
            img ^= np.array(m, np.uint8)
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tunnel.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")

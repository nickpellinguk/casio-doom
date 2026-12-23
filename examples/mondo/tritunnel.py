"""Mondo Casio: the tunnel (tunnel.py) with triangular rings, on the 130 bpm beat (Python model).

The same five layers, twist, pump, spin-pumps (a third of a turn each, a triangle's symmetry) and vortex as
tunnel.py, with triangles for squares. REACH sizes the outer triangle so its walls still fill the screen.
usage: python3 examples/mondo/tritunnel.py [out.gif]"""
import os, sys
import beat as B, tunnel as T

HERE = os.path.dirname(os.path.abspath(__file__))
REACH = 1.0                                 # outer triangle's corner distance from the centre, in tunnel.OUTERs
FRAMES = T.FRAMES


def frame(t): return T.frame(t, 3, REACH)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tritunnel.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")

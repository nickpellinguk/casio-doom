"""Mondo Casio: a 5 x 5 checkerboard, XOR-filled, pumping on the 130 bpm beat like beat.py (Python model).

The board is the XOR of three full-height column stripes (columns 0, 2, 4) and three full-width row stripes
(rows 0, 2, 4), XORed over the whole board: that leaves the checkerboard, with its corners dark. It is drawn
exactly as beat.py's words are (and as beatnative.py would draw it): each rectangle's upright edges become
edge records, flagged per row and filled by a running XOR along each row. Its side swells from LOW to HIGH of the
screen's height on each beat (the board is square, so the height is what limits it) and eases back.
usage: python3 examples/mondo/checker.py [out.gif]"""
import os, sys, numpy as np
import beat as B

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
N = 5                                       # squares per side
LOW, HIGH = 0.50, 0.75                      # the board's side, as a fraction of the screen's height


def rects():
    """The stripes, in board units (the board is N x N, centred on 0, 0): (x0, y0, x1, y1)."""
    h = N / 2
    return ([(-h, -h, h, h)] +                                            # the whole board (corners dark)
            [(k - h, -h, k + 1 - h, h) for k in range(0, N, 2)] +         # columns 0, 2, 4
            [(-h, k - h, h, k + 1 - h) for k in range(0, N, 2)])          # rows 0, 2, 4


def records(side):
    """Edge records (row, rows, x8, slope8) for a board side px across, centred on the screen."""
    s = side / N; out = []
    for x0, y0, x1, y1 in rects():
        for x in (x0, x1):                                                # upright edges only; flat ones flag nothing
            r, e = int(np.ceil(H / 2 + s * y0 - 0.5)), int(np.ceil(H / 2 + s * y1 - 0.5))
            if e > r: out.append((r, e - r, round(256 * (W / 2 + s * x)) + 0x7F, 0))
    return out


def side(t):
    return H * (LOW + (HIGH - LOW) * B.heart(t))


def frame(t):
    return B.render(records(side(t)))                                     # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "checker.gif")
    fr = [frame(t) for t in range(B.BEAT * 4)]
    B.gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames at {B.FPS:g} fps, {B.BPM} bpm")

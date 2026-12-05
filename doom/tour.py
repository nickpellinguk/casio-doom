#!/usr/bin/env python3
"""A walkthrough of the map for the GIF: the game's own movement (turn, then step with sliding
collision, as native.py emit_input / emit_chk) simulated here, steered through waypoints with the
forward + turn keys (7, 9), and saved as one key byte a frame for the game's demo playback."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native as N, zones as Z

UP, K7, K9 = 0x20, 0x01, 0x04
OPEN = {(x, y) for (x0, y0, x1, y1) in Z.ZONES for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)}
V = N.VIEWS
DIRT = [(round(N.STEPLEN * math.cos(2 * math.pi * N.AK[k] / 256)),
         round(N.STEPLEN * math.sin(2 * math.pi * N.AK[k] / 256))) for k in range(V)]
START = (10 * 256 + 128, 5 * 256 + 128, V // 4)                    # the east stub (10.5, 5.5), facing south
WAYPOINTS = [  # (x, y, how near counts as reached)
    (10.5, 6.9, .4), (9.0, 7.5, .75), (4.5, 7.5, .5), (4.5, 5.0, .4), (5.0, 3.6, .5),
    (6.5, 3.5, .4), (7.5, 3.5, .3), (9.0, 3.5, .5), (13.0, 3.5, .75), (13.5, 1.6, .75),
    (9.0, 1.5, .75), (8.5, 3.5, .4), (7.5, 3.5, .3), (5.5, 3.2, .5)]


def free(x, y):
    R = N.RADIUS
    return all(((cy & 0xFFFF) >> 8, (cx & 0xFFFF) >> 8)[::-1] in OPEN
               for cx in (x - R, x + R) for cy in (y - R, y + R))


def step(state, keys):
    x, y, v = state
    if keys & K7: v = (v - 1) % V
    if keys & K9: v = (v + 1) % V
    if keys & (UP | K7 | K9):
        dx, dy = DIRT[v]
        if free(x + dx, y): x += dx
        if free(x, y + dy): y += dy
    return x, y, v


def plan():
    st, keys, path = START, [], [START]
    for wx, wy, near in WAYPOINTS:
        for _ in range(60):
            x, y, v = st
            ex, ey = wx * 256 - x, wy * 256 - y
            if math.hypot(ex, ey) < near * 256: break
            want = round(math.degrees(math.atan2(ey, ex)) * V / 360) % V
            d = (want - v) % V
            k = UP if d == 0 else (K9 if d < V // 2 else K7)
            if step(st, k)[:2] == (x, y):                              # blocked: whichever moves nearest
                k = min((c for c in (UP, K7, K9) if step(st, c)[:2] != (x, y)),
                        key=lambda c: math.hypot(wx * 256 - step(st, c)[0], wy * 256 - step(st, c)[1]))
            st = step(st, k); keys.append(k); path.append(st)
        else: raise RuntimeError(f"stuck going to {(wx, wy)} at {st}")
    return keys, path


if __name__ == "__main__":
    keys, path = plan()
    print(len(keys), "frames")
    for k, (x, y, v) in zip(keys, path[1:]): print({UP: "^", K7: "7", K9: "9"}[k], round(x / 256, 2), round(y / 256, 2), v)

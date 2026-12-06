#!/usr/bin/env python3
"""Racer: the game logic (8-bit friendly) and a demo drive rendered with model.py to a GIF.

Track: a loop of segments (length in track units, curve -1..1); the curve eases toward the segment's.
Player: pos along the track, camx across it (-100..100 on the road), speed. Steering moves camx; the
curve pushes camx outward in proportion to speed; off the road the car slows. Rivals: (pos, lane, speed),
slower than the player's top speed; a rival close ahead in the same lane is a bump (the player slows).
Place = 1 + rivals ahead by total distance. Three laps."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M

TRACK = [(40, 0.0), (30, 0.7), (20, 0.0), (25, -0.8), (15, -0.3), (30, 0.0), (20, 0.9), (25, 0.0), (30, -0.6), (25, 0.0)]
LEN = sum(l for l, _ in TRACK)
VMAX = 0.9                                    # track units a frame at top speed
KMH = 260 / VMAX


def seg_curve(p):
    p %= LEN
    for l, c in TRACK:
        if p < l: return c
        p -= l
    return 0.0


class Race:
    def __init__(self):
        self.pos, self.camx, self.v, self.curve, self.heading = 0.0, 0.0, 0.0, 0.0, 0.0
        self.rivals = [[6.0 + 7 * i, (-0.5, 0.5)[i % 2], 0.55 + 0.05 * i] for i in range(5)]
        self.lap, self.steer, self.done = 1, 0, False

    def step(self, keys):
        """keys: set of 'L', 'R', 'U' (accelerate), 'D' (brake)."""
        self.curve += (seg_curve(self.pos + 6) - self.curve) * 0.15
        self.v = min(VMAX, self.v + 0.02) if "U" in keys else max(0.0, self.v - (0.05 if "D" in keys else 0.01))
        self.steer = (-1 if "L" in keys else 0) + (1 if "R" in keys else 0)
        self.camx += self.steer * 9 * (0.3 + self.v) + self.curve * self.v * 14     # steering vs. the curve's push
        if abs(self.camx) > 100: self.v = max(0.25, self.v - 0.04)                  # off the road: grass drag
        self.camx = max(-160, min(160, self.camx))
        self.heading += self.curve * self.v * 6                                      # sky pan
        old = self.pos; self.pos += self.v
        if old % LEN > self.pos % LEN: self.lap += 1
        for r in self.rivals:
            r[0] += r[2]
            lane_x = r[1] * 50
            d = r[0] - self.pos
            if 0 < d < 1.2 and abs(lane_x - self.camx) < 45:                           # bump from behind
                self.v = min(self.v, r[2] * 0.8)
        self.done = self.lap > 3

    def place(self):
        return 1 + sum(r[0] > self.pos for r in self.rivals)

    def state(self):
        return dict(camx=self.camx, curve=self.curve, heading=int(self.heading), pos=self.pos * 2,
                    steer=self.steer, speed=round(self.v * KMH), place=self.place(), nrace=1 + len(self.rivals),
                    lap=min(3, self.lap), rivals=[(r[0] - self.pos, r[1]) for r in self.rivals])


def driver(race):
    """Demo input: keep to a lane that's clear, lean into curves, always accelerate."""
    target = 0.0
    for r in race.rivals:
        d = r[0] - race.pos
        if 0 < d < 8: target = -r[1] * 50            # the other lane from the rival just ahead
    target -= race.curve * 20
    keys = {"U"}
    if race.camx < target - 12: keys.add("R")
    elif race.camx > target + 12: keys.add("L")
    return keys


def demo(frames=300, out=os.path.join(HERE, "racer-model.gif")):
    race, imgs = Race(), []
    for _ in range(frames):
        race.step(driver(race))
        imgs.append(M.to_image(M.frame(race.state()), 3).convert("P"))
        if race.done: break
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=66, loop=0, optimize=True)
    print(f"{len(imgs)} frames -> {out}; place {race.place()}")


if __name__ == "__main__":
    demo()

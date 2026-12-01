#!/usr/bin/env python3
"""Reference model of Trogg's movement, ported from the BBC Master version (frak.asm:
trogg_standing, trogg_falling, trogg_climbing, platform_find(_f), ladder_find, read_keys
debounce, and trogg_update's landing rounding). Units as the BBC/Steam version: x in
pixels, y in twentieths of a pixel (Y = 20*y + f), velocity tv in twentieths a tick (+ up).
Levels come from the BBC converter's build_level (platforms, ladders, Trogg's start).
"""
import os, sys
B8 = os.environ.get("FRAK8", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../nickpellinguk/steamfrak-8bit"))
sys.path.insert(0, os.path.join(B8, "tools"))
import convert as BC                       # the BBC converter (build_level, Data)
import convert as _c                        # (name clash guard)

STEAM = os.environ.get("STEAMFRAK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../steamfrak"))
JUMP, TERMINAL = 25, 80
STAND, WALK, FALL, CLIMB = 0, 1, 2, 3
_DATA = None


def level(name):
    global _DATA
    if _DATA is None: _DATA = BC.Data(STEAM)
    lv = BC.build_level(_DATA, name)
    room = _DATA.rooms[name]
    return dict(plats=[(x, y, w) for (x, y, w, h) in lv["plats"]], ladders=lv["ladders"],
                trogg=lv["trogg"], w=room["w"], h=room["h"])


def ceil20(Y): return -(-Y // 20)


def platform_find(L, x, y1, y2):
    """Highest platform top in [y1, y2) (whole pixels) under column x; first wins ties."""
    best = None
    for i, (px, py, pw) in enumerate(L["plats"]):
        if y1 <= py < y2 and px <= x < px + pw:
            if best is None or py < best[0]: best = (py, i)
    return best


def platform_find_f(L, x, Y1, Y2):            # y1, y2 in twentieths
    return platform_find(L, x, ceil20(Y1), ceil20(Y2))


def ladder_find(L, x, Y1, Y2, onplat, jump):
    """Exact port of ladder_find: returns (found, rx, RY, i)."""
    rx, RY = x, Y1
    if Y2 == Y1: return (False, rx, RY, None)
    up = Y2 < Y1
    found, fi = False, None
    for i, (lx, top, ln, ext) in enumerate(L["ladders"]):
        if not (-6 <= x - lx <= 6): continue
        if up:
            t, l = top, ln
            if jump: t += ext; l -= ext
            if onplat and Y1 // 20 < t: continue
            if RY // 20 < t: continue
            if Y2 // 20 >= t + l: continue
            found, fi, rx = True, i, x + (lx > x) - (lx < x)
            if Y2 // 20 >= t: return (True, rx, Y2, i)
            RY = 20 * t
        else:
            t, l = top, ln
            if onplat and 20 * t < Y1: continue
            bot = t + l - 1
            if RY // 20 >= bot: continue
            if Y2 // 20 < t: continue
            found, fi, rx = True, i, x + (lx > x) - (lx < x)
            if Y2 <= 20 * bot: return (True, rx, Y2, i)
            RY = 20 * bot
    return (found, rx, RY, fi)


def ceil_px(Y): return Y // 20


class Trogg:
    def __init__(self, L):
        self.L = L; x, y = L["trogg"]
        self.x, self.Y, self.tv, self.xvel = x, 20 * y, 0, 0
        self.state, self.face, self.dead = STAND, 0, False
        self.ud_db = self.lr_db = 0
        self.x_max = L["w"] - 10

    def keys(self, left, right, up, down):
        if self.ud_db:
            self.ymove = 0
            if not (up or down): self.ud_db = 0
        else: self.ymove = up - down
        if self.lr_db:
            self.xmove = 0
            if not (left or right): self.lr_db = 0
        else: self.xmove = right - left

    def tick(self, left=0, right=0, up=0, down=0):
        if self.dead: return
        self.keys(left, right, up, down)
        st = self.state
        {FALL: self.falling, CLIMB: self.climbing}.get(st, self.standing)()
        if st == FALL and self.Y % 20:
            if self.state == STAND: self.Y += 20 - self.Y % 20
            elif self.state == CLIMB:
                f = self.Y % 20; y = self.Y // 20
                if f > 10 or (f == 10 and y & 1): y += 1
                self.Y = 20 * y

    def standing(self):
        L = self.L; nx = self.x + self.xmove
        hit = platform_find_f(L, nx, self.Y, self.Y + 20)
        if hit is None or self.Y % 20:
            self.x = nx; self.xvel = self.xmove
            self.tv = JUMP if self.ymove > 0 else 0
            self.state = FALL; return
        if self.ymove:
            f, rx, RY, i = ladder_find(L, nx, self.Y, self.Y - 20 * self.ymove, 1, 1)
            if f:
                self.x, self.Y = rx, RY; self.start_climbing(); return
            if self.ymove > 0:
                self.x = nx; self.xvel = self.xmove; self.tv = JUMP; self.state = FALL; return
        self.x = nx
        if self.xmove: self.face = 0 if self.xmove > 0 else 1; self.state = WALK
        else: self.state = STAND

    def falling(self):
        L = self.L
        self.x = max(12, min(self.x_max, self.x + self.xvel))
        tv_prev = self.tv
        if self.tv != -TERMINAL: self.tv -= 1
        if self.ymove and self.tv + 25 >= 0:
            f, rx, RY, i = ladder_find(L, self.x, self.Y, self.Y - self.tv, 0, 1)
            if f:
                self.x, self.Y = rx, RY; self.xvel = self.tv = 0; self.lr_db = 1
                self.start_climbing(); return
        Y2 = self.Y - self.tv
        if self.tv < 0:
            hit = platform_find_f(L, self.x, self.Y, Y2)
            if hit is not None:
                land_v = self.tv
                self.xvel = self.tv = 0; self.ud_db = 1; self.state = STAND
                if land_v + 32 <= 0: self.dead = True
                return self.bottom()
        self.Y = Y2
        self.bottom()

    def bottom(self):
        if self.Y // 20 >= self.L["h"]:
            self.Y = 20 * (self.L["h"] - 1); self.xvel = 0; self.dead = True

    def start_climbing(self):
        self.state = CLIMB

    def climbing(self):
        L = self.L; self.xvel = self.tv = 0
        def moved(r):
            f, rx, RY, i = r
            return f and RY != self.Y, rx, RY, i
        def step_off(i):
            if not self.xmove: return False
            lx, top, ln, ext = L["ladders"][i]
            if self.Y // 20 < top + ext: return False
            self.xvel = self.xmove; self.tv = 0; self.state = FALL
            self.face = 1 if self.xvel < 0 else 0; return True
        if self.ymove > 0:
            m, rx, RY, i = moved(ladder_find(L, self.x, self.Y, self.Y - 20, 0, 0))
            if m:
                self.x, self.Y = rx, RY
                if step_off(i): return
                return
            if platform_find_f(L, self.x, self.Y - 20, self.Y + 40) is not None:
                self.ud_db = 1; self.Y -= 20; self.tv = 0; self.state = FALL
                self.face = 1 if self.xvel < 0 else 0
            else: self.ud_db = 1
            return
        if self.ymove == 0:
            m, rx, RY, i = moved(ladder_find(L, self.x, self.Y, self.Y + 40, 0, 0))
            if m:
                self.x = rx
                step_off(i); return
            if self.xmove:
                self.xvel = self.xmove; self.tv = 0; self.state = FALL
                self.face = 1 if self.xvel < 0 else 0
            return
        if platform_find_f(L, self.x, self.Y, self.Y + 20) is not None:
            self.ud_db = 1; self.state = STAND; self.face = 0; return
        m, rx, RY, i = moved(ladder_find(L, self.x, self.Y, self.Y + 20, 0, 0))
        if m:
            self.x, self.Y = rx, RY
            step_off(i); return
        self.xvel = 0; self.Y += 20; self.ud_db = 1; self.tv = -20; self.state = FALL; self.face = 0


if __name__ == "__main__":
    L = level("room_A_1"); t = Trogg(L)
    print("start", t.x, t.Y / 20, "plats", len(L["plats"]), "ladders", len(L["ladders"]))
    for n in range(400):
        t.tick(right=1)
        if n % 40 == 0: print(n, t.x, round(t.Y / 20, 2), t.state, t.dead)

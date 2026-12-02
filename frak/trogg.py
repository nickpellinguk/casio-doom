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
KEY, GEM, MEANIE, BULB = 1, 2, 3, 4
# Balloons and daggers, Easy (the BBC's default): timers in ticks, speeds in 1/256 pixel a tick
MAX_MOVERS, MV_BALLOON, MV_DAGGER, MV_FLYING = 12, 1, 2, 3
BAL_TIME, DAG_TIME, PAUSE, SPREAD = 180, 220, 60, 270
BAL_VY, DAG_VX, DAG_VY = -307, -205, 154
RNG_SEED = (0x01, 0x5A)
STAND, WALK, FALL, CLIMB, YOYO_OUT, YOYO_BACK = 0, 1, 2, 3, 4, 5
YOYO_MAX, YOYO_HIT_SPEED, MOVER_RANGE = 80, 8, 400
_DATA = None


def level(name):
    level_data()
    lv = BC.build_level(_DATA, name)
    room = _DATA.rooms[name]
    objs = []                                  # collidable objects, in the BBC's order
    # (meanies that would move stay where they start: this port has no moving meanies yet)
    insts = [i for i in room["inst"] if -256 <= int(i[1]) < 2048 and -256 <= int(i[2]) < 2048]   # (as build_level)
    held = [(BC.DEPTH["oMeanie"], s["order"], s["spr"], s["x"], s["y"], insts[s["order"]][0])
            for s in lv["slow"] if s["kind"] != BC.SL_PLATFORM]
    for depth, order, spr, x, y, obj in sorted(lv["draw"] + held, key=lambda d: (-d[0], d[1])):
        if obj == "spring": continue
        k = {"oKey": KEY, "oGem": GEM, "oBulb": BULB}.get(obj, MEANIE if _DATA.kind(obj) == "oMeanie" else None)
        if k is None: continue
        im = image(spr, 0)
        objs.append(dict(kind=k, spr=spr, img=im, l=x - im["xo"], t=y - im["yo"], x=x, y=y))
    return dict(plats=[(x, y, w) for (x, y, w, h) in lv["plats"]], bouncy=lv["plat_bouncy"], ladders=lv["ladders"],
                trogg=lv["trogg"], w=room["w"], h=room["h"], objs=objs)


_IMG = {}
def image(spr, frame):
    """Collision data of a BBC image: spans per row (255 = empty), bbox, h, xo, yo."""
    key = (spr, frame)
    if key not in _IMG:
        if _DATA is None: level_data()
        rows = BC.sprite_pixels(_DATA, spr)[frame]
        sp = BC.row_spans(rows)
        used = [i for i, (l, r) in enumerate(sp) if l != 255]
        bb = (min(sp[i][0] for i in used), max(sp[i][1] for i in used), used[0], used[-1]) if used else (255, 0, 255, 0)
        info = _DATA.sprites[spr]
        _IMG[key] = dict(spans=sp, bbox=bb, h=len(rows), w=info["w"], xo=info["xo"], yo=info["yo"], name=spr, frame=frame)
    return _IMG[key]


def level_data():
    global _DATA
    if _DATA is None: _DATA = BC.Data(STEAM)
    return _DATA


def hit_test(ti, oi, dx, dy):
    """Port of hit_test: Trogg image ti, object image oi at offset (dx, dy) from Trogg."""
    tb, ob = ti["bbox"], oi["bbox"]
    if not (ob[0] + dx <= tb[1] and ob[1] + dx >= tb[0]): return False
    if not (ob[2] + dy <= tb[3] and ob[3] + dy >= tb[2]): return False
    rs = max(0, dy); e = dy + oi["h"]
    if e < 0: return False
    re = min(ti["h"], e)
    if re <= rs: return False
    for r in range(rs, re):
        tl, tr = ti["spans"][r]; ol, orr = oi["spans"][r - dy]
        if tl == 255 or ol == 255: continue
        if ol + dx <= tr and orr + dx >= tl: return True
    return False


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
        self.anim = 0; self.tclimb = 0
        self.alive = [1] * len(L["objs"]); self.gems = self.keys_found = 0; self.won = False
        self.num_keys = sum(1 for o in L["objs"] if o["kind"] == KEY)
        self.rng = list(RNG_SEED); self.bal_timer = self.dag_timer = 0
        self.yo_db = 0; self.doyoyo = 0; self.yo_t = self.yo_p = 0; self.yo_x = self.yo_y = 0
        self.movers = [None] * MAX_MOVERS     # dict(kind, pause, X, Y, vx, vy): X, Y in 1/256 pixel

    # ---- balloons and daggers (ports of spawn_hazards, spawn_balloon/dagger, random_x,
    #      random, update_movers, and the moving half of check_collisions)
    def random(self):                           # 16-bit xorshift (7/9/8), exactly as the 6502 does it
        lo, hi = self.rng
        a = ((hi & 1) << 7) | (lo >> 1); c = lo & 1
        a ^= hi; hi = a
        a = (c << 7) | (a >> 1); a ^= lo; lo = a
        hi ^= lo; self.rng = [lo, hi]

    def random_x(self, mid, spread):
        while True:
            self.random(); t = ((self.rng[1] & 1) << 8) | self.rng[0]
            if not spread < t: break
        return mid + t - (spread >> 1)

    def find_mover(self):
        for i in range(MAX_MOVERS - 1, -1, -1):
            if self.movers[i] is None: return i
        return None

    def spawn_hazards(self):
        if self.bal_timer == 0 or self._dec("bal_timer"):
            self.spawn(MV_BALLOON); self.bal_timer = BAL_TIME
        if self.dag_timer == 0 or self._dec("dag_timer"):
            self.spawn(MV_DAGGER); self.dag_timer = DAG_TIME

    def _dec(self, name):                       # dec; True if it reached 0
        v = getattr(self, name) - 1; setattr(self, name, v); return v == 0

    def spawn(self, kind):
        i = self.find_mover()
        if i is None: return
        if kind == MV_BALLOON:
            x = self.random_x(self.x, SPREAD)
            self.movers[i] = dict(kind=kind, pause=PAUSE, X=x * 256, Y=(self.L["h"] - 4) * 256, vx=0, vy=BAL_VY)
        else:
            h = max(0, self.Y // 20 - 4)
            mid = self.x + h + ((h * 85) >> 8)
            x = self.random_x(mid, SPREAD)
            self.movers[i] = dict(kind=kind, pause=PAUSE, X=x * 256, Y=4 * 256, vx=DAG_VX, vy=DAG_VY)

    def update_movers(self):
        for i in range(MAX_MOVERS - 1, -1, -1):
            m = self.movers[i]
            if m is None: continue
            if m["pause"]: m["pause"] -= 1; continue
            m["X"] += m["vx"]; m["Y"] += m["vy"]
            x, y = m["X"] >> 8, m["Y"] >> 8
            if m["kind"] == MV_BALLOON:
                if y < 0: self.movers[i] = None
            elif m["kind"] == MV_FLYING:
                if x < 0 or abs(x - self.x) >= MOVER_RANGE: self.movers[i] = None
            elif y >= self.L["h"] or x < -10: self.movers[i] = None

    def mover_image(self, m):
        if m["kind"] == MV_FLYING: return m["img"]
        return image("sBalloon_Beeb" if m["kind"] == MV_BALLOON else "sDaggerLR_Beeb", 0)

    # ---- the yoyo (ports of start_yoyo, yoyo_out, yoyo_back, yoyo_position, yoyo_collide)
    def start_yoyo(self):
        self.state = YOYO_OUT; self.yo_t = 0; self.yo_p = 1
        self.yoyo_position()
        if self.yoyo_collide(): self.state = YOYO_BACK; self.yo_db = 1
        self.yo_p = 0

    def yoyo_out(self):
        turn = 0
        if self.doyoyo and self.yo_p < YOYO_MAX:
            self.yo_t += 3
            if self.yo_t >= 10: self.yo_t -= 10; self.yo_p += 1
            self.yo_p += 1
        else: turn = 1
        self.yoyo_position()
        hit = self.yoyo_collide()
        if hit or turn or self.yo_x < 2: self.state = YOYO_BACK; self.yo_db = 1

    def yoyo_back(self):
        t, p = self.yo_t - 3, self.yo_p - 1
        if t < 0: t += 10; p -= 1
        self.yo_t, self.yo_p = t, p
        if p < 0 or (p == 0 and t == 0):
            self.state = STAND; self.yo_t = self.yo_p = 0; return
        self.yoyo_position(); self.yoyo_collide()

    def yoyo_position(self):
        d = self.yo_p + 12
        self.yo_x = self.x + d if self.face == 0 else self.x - d - (1 if self.yo_t else 0)
        self.yo_y = self.Y // 20 - 11

    def yoyo_collide(self):
        hit = False
        bl, br, bt, bb = self.yo_x - 3, self.yo_x + 3, self.yo_y - 7, self.yo_y
        objs = self.L["objs"]
        for i in range(len(objs) - 1, -1, -1):
            o = objs[i]
            if not self.alive[i] or o["kind"] != MEANIE: continue
            w, h = o["img"]["w"], o["img"]["h"]
            if bl >= o["l"] + w or br < o["l"] or bt >= o["t"] + h or bb < o["t"]: continue
            hit = True; self.alive[i] = 0
            j = self.find_mover()
            if j is not None:
                self.movers[j] = dict(kind=MV_FLYING, pause=0, X=o["x"] * 256, Y=o["y"] * 256,
                                      vx=(YOYO_HIT_SPEED if self.face == 0 else -YOYO_HIT_SPEED) * 256, vy=0, img=o["img"], obj=i)
        for i in range(MAX_MOVERS - 1, -1, -1):
            m = self.movers[i]
            if m is None: continue
            mi = self.mover_image(m); left = (m["X"] >> 8) - mi["xo"]; top = (m["Y"] >> 8) - mi["yo"]
            if br < left or bl >= left + mi["w"] or bb < top or bt >= top + mi["h"]: continue
            hit = True
            if m["kind"] != MV_FLYING: self.movers[i] = None
        return hit

    def image(self):
        """trogg_image: the BBC image for his state."""
        if self.state == WALK: return image("sTrogg_wl_Beeb" if self.face else "sTrogg_wr_Beeb", self.anim >> 6)
        if self.state >= YOYO_OUT: return image("sTrogg_yl_Beeb" if self.face else "sTrogg_yr_Beeb", 0)
        if self.state == CLIMB:
            if self.tclimb == 0: return image("sTrogg_cn_Beeb", 0)
            return image("sTrogg_cu_Beeb" if self.tclimb == 1 else "sTrogg_cd_Beeb", self.anim >> 7)
        return image("sTrogg_sr_Beeb" if self.face == 0 else "sTrogg_sl_Beeb", 0)

    def collisions(self):
        ti = self.image(); tl, tt = self.x - ti["xo"], self.Y // 20 - ti["yo"]
        for i, o in enumerate(self.L["objs"]):
            if not self.alive[i]: continue
            dx, dy = o["l"] - tl, o["t"] - tt
            if not (-64 <= dx <= 63 and -64 <= dy <= 63): continue
            if not hit_test(ti, o["img"], dx, dy): continue
            if o["kind"] == MEANIE:
                if not self.won: self.dead = True
                continue
            self.alive[i] = 0
            if o["kind"] == GEM: self.gems += 1
            elif o["kind"] == KEY:
                self.keys_found += 1
                if self.keys_found == self.num_keys: self.won = True
        for i in range(MAX_MOVERS - 1, -1, -1):
            m = self.movers[i]
            if m is None: continue
            mi = self.mover_image(m)
            dx, dy = (m["X"] >> 8) - mi["xo"] - tl, (m["Y"] >> 8) - mi["yo"] - tt
            if not (-64 <= dx <= 63 and -64 <= dy <= 63): continue
            if hit_test(ti, mi, dx, dy) and not self.won: self.dead = True

    def keys(self, left, right, up, down, yoyo=0):
        if self.yo_db:
            self.doyoyo = 0
            if not yoyo: self.yo_db = 0
        else: self.doyoyo = yoyo
        if self.ud_db:
            self.ymove = 0
            if not (up or down): self.ud_db = 0
        else: self.ymove = up - down
        if self.lr_db:
            self.xmove = 0
            if not (left or right): self.lr_db = 0
        else: self.xmove = right - left

    def tick(self, left=0, right=0, up=0, down=0, yoyo=0):
        if self.dead or self.won: return
        self.keys(left, right, up, down, yoyo)
        st = self.state
        {FALL: self.falling, CLIMB: self.climbing, YOYO_OUT: self.yoyo_out,
         YOYO_BACK: self.yoyo_back}.get(st, self.standing)()
        if st == FALL and self.Y % 20:
            if self.state == STAND: self.Y += 20 - self.Y % 20
            elif self.state == CLIMB:
                f = self.Y % 20; y = self.Y // 20
                if f > 10 or (f == 10 and y & 1): y += 1
                self.Y = 20 * y
        self.spawn_hazards(); self.update_movers()
        if not self.dead: self.collisions()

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
        if self.doyoyo: return self.start_yoyo()
        if self.xmove: self.face = 0 if self.xmove > 0 else 1; self.state = WALK; self.anim = (self.anim + 30) & 0xFF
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
            if hit is not None and L["bouncy"][hit[1]]:
                # a bouncy platform throws him back up from its top: speed before gravity, reversed, + 2
                self.Y = 20 * hit[0]; self.tv = 2 - tv_prev
                return self.bottom()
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
        self.tclimb = 0 if self.ymove == 0 else (1 if self.ymove > 0 else 2)

    def climbing_label(self):                  # BBC .climbing: start_climbing, animate if moving
        self.start_climbing()
        if self.tclimb: self.anim = (self.anim + 30) & 0xFF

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
                if not step_off(i): self.climbing_label()
                return
            self.ud_db = 1
            if platform_find_f(L, self.x, self.Y - 20, self.Y + 40) is not None:
                self.Y -= 20; self.tv = 0; self.state = FALL; self.face = 1 if self.xvel < 0 else 0
            else: self.climbing_label()
            return
        if self.ymove == 0:
            m, rx, RY, i = moved(ladder_find(L, self.x, self.Y, self.Y + 40, 0, 0))
            if m:
                self.x = rx
                if not step_off(i): self.climbing_label()
                return
            if self.xmove:
                self.xvel = self.xmove; self.tv = 0; self.state = FALL
                self.face = 1 if self.xvel < 0 else 0
            else: self.climbing_label()
            return
        if platform_find_f(L, self.x, self.Y, self.Y + 20) is not None:
            self.ud_db = 1; self.state = STAND; self.face = 0; return
        m, rx, RY, i = moved(ladder_find(L, self.x, self.Y, self.Y + 20, 0, 0))
        if m:
            self.x, self.Y = rx, RY
            if not step_off(i): self.climbing_label()
            return
        self.xvel = 0; self.Y += 20; self.ud_db = 1; self.tv = -20; self.state = FALL; self.face = 0

if __name__ == "__main__":
    L = level("room_A_1"); t = Trogg(L)
    print("objects", [(o["kind"], o["x"], o["y"]) for o in L["objs"]][:8], "keys", t.num_keys)
    print("start", t.x, t.Y / 20, "plats", len(L["plats"]), "ladders", len(L["ladders"]))
    for n in range(400):
        t.tick(right=1)
        if n % 40 == 0: print(n, t.x, round(t.Y / 20, 2), t.state, t.dead)

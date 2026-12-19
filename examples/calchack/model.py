"""CalcHack: a small roguelike in the spirit of NetHack, for the fx-7000G (the reference model).

Everything here is written the way the calculator will do it, so the native version can be checked
against it screen for screen: byte-sized numbers, fixed slots for monsters, items and the pack,
one 16-bit random generator (s = 5 s + $3619, the high byte used), and lowercase text in minibox's
64-glyph font on its 24 x 10 grid. Row 0 is the message line, rows 1-8 a window onto the 40 x 16
level, row 9 the status line.

Levels are six rooms on a 3 x 2 grid joined by a random spanning tree of corridors plus one extra,
so every room and both staircases can always be reached. Five levels; the orb of ages waits on the
last, with a troll. Potions and scrolls start unidentified, you get hungry, and you die.

The game opens on a seed screen: type 1-65535 (AC clears) and EXE; the same seed always makes the
same dungeon. Keys in the game: 1-9 move (the numeric keypad's directions), 5 rests, EXE goes down stairs, AC opens the pack
(then 1-8 uses an item), and any key clears --more--.

    python3 examples/calchack/model.py      # a bot plays a game; writes calchack-model.gif
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, os.pardir, "minibox")]
import shell as SH

COLS, ROWS, VROWS = 24, 10, 8
MW, MH = 40, 16
DEPTH = 5
SEEN = 0x80
NMON, NITEM, NINV, NMSG = 8, 16, 8, 4

# name, glyph, depth, hp dice (d8), to-hit, damage die, speed (moves per 12 ticks), xp
MONSTERS = [
    ("rat", "r", 1, 1, 0, 3, 12, 1), ("newt", ":", 1, 1, 0, 2, 6, 1), ("jackal", "j", 1, 2, 1, 2, 12, 2),
    ("bat", "b", 2, 1, 1, 3, 18, 3), ("kobold", "k", 2, 2, 1, 4, 9, 3), ("goblin", "g", 2, 2, 2, 5, 9, 4),
    ("snake", "s", 3, 3, 3, 6, 12, 6), ("zombie", "z", 3, 4, 2, 8, 6, 6), ("orc", "o", 4, 5, 4, 8, 9, 9),
    ("wraith", "w", 4, 5, 5, 6, 12, 12), ("troll", "t", 5, 7, 6, 10, 12, 20),
]
POTIONS = ["healing", "full healing", "sickness", "sight"]
SCROLLS = ["teleport", "magic map", "enchant", "light"]
COLOURS = ["pink", "murky", "fizzy", "golden"]
LABELS = ["xuzon", "elbib", "foobie", "kirje"]
WEAPONS = [("dagger", 4), ("short sword", 6), ("axe", 8), ("long sword", 10)]
ARMOURS = [("leather armour", 2), ("ring mail", 3), ("chain mail", 5)]
XPNEED = [10, 20, 40, 80, 160, 250]          # xp for levels 2..7
EDGES = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
DIRS = {"1": (-1, 1), "2": (0, 1), "3": (1, 1), "4": (-1, 0), "6": (1, 0), "7": (-1, -1), "8": (0, -1), "9": (1, -1)}
K_EXE, K_AC = "E", "A"


class Rng:
    def __init__(self, s): self.s = s
    def byte(self):
        self.s = (self.s * 5 + 0x3619) & 0xFFFF
        return self.s >> 8
    def below(self, n):
        r = self.byte()
        while r >= n: r -= n
        return r
    def d(self, n, k):
        t = 0
        for _ in range(n): t += self.below(k) + 1
        return t
    def chance(self, pct): return self.below(100) < pct


class Game:
    """One game. step(key) -> the screens shown until the next key is wanted (each a list of 10 strings)."""

    def __init__(self, rng=None):
        self.r = r = rng or Rng(11111)
        self.pcol, self.slab = [0, 1, 2, 3], [0, 1, 2, 3]
        for i in range(3, 0, -1):
            j = r.below(i + 1); self.pcol[i], self.pcol[j] = self.pcol[j], self.pcol[i]
            j = r.below(i + 1); self.slab[i], self.slab[j] = self.slab[j], self.slab[i]
        self.kp, self.ks = [0] * 4, [0] * 4
        self.hp = self.maxhp = 16; self.xl = 1; self.xp = 0; self.ac = 8; self.gold = 0
        self.nut = 900; self.dlvl = 1; self.wb = 0; self.regen = 0; self.px = self.py = 0
        self.inv = [[")", 0, 1, 1], ["[", 0, 1, 1], ["%", 0, 2, 0], ["!", 0, 1, 0]] + [None] * 4  # cls, sub, n, in use
        self.dead = None; self.won = False; self.mode = "play"
        self.msgs = []
        self.new_level()
        self.say("welcome to calchack!")

    # ------------------------------------------------------------ levels
    def m(self, x, y): return self.map[y * MW + x] & 0x7F
    def setm(self, x, y, c): self.map[y * MW + x] = ord(c)

    def new_level(self):
        r = self.r
        self.map = [32] * (MW * MH)
        self.rooms = []
        for gy in range(2):
            for gx in range(3):
                w = 4 + r.below(6); h = 3 + r.below(2)
                x0 = gx * 13 + 1 + r.below(13 - w - 2); y0 = gy * 8 + 1 + r.below(8 - h - 2)
                self.rooms.append((x0, y0, w, h))
                for y in range(y0 - 1, y0 + h + 1):
                    for x in range(x0 - 1, x0 + w + 1):
                        if y == y0 - 1 or y == y0 + h: c = "-"
                        elif x == x0 - 1 or x == x0 + w: c = "|"
                        else: c = "."
                        self.setm(x, y, c)
        edges = list(EDGES)
        for i in range(6, 0, -1):
            j = r.below(i + 1); edges[i], edges[j] = edges[j], edges[i]
        comp = list(range(6)); extra = 1
        def find(a):
            while comp[a] != a: a = comp[a]
            return a
        for a, b in edges:
            fa, fb = find(a), find(b)
            if fa != fb: comp[fa] = fb; self.dig(a, b)
            elif extra: extra = 0; self.dig(a, b)
        order = list(range(6))
        for i in range(5, 0, -1):
            j = r.below(i + 1); order[i], order[j] = order[j], order[i]
        self.mons = [None] * NMON; self.items = [None] * NITEM
        x, y = self.spot(order[0]); self.px, self.py = x, y; self.setm(x, y, "<")
        if self.dlvl < DEPTH:
            x, y = self.spot(order[1]); self.setm(x, y, ">")
        else:
            x, y = self.spot(order[1]); self.add_item(["*", 0, x, y, 1])
            self.add_mon(len(MONSTERS) - 1, *self.spot(order[1]))
        for _ in range(3 + r.below(3)):
            x, y = self.spot(order[1 + r.below(5)]); self.random_item(x, y)
        for _ in range(2 + self.dlvl + r.below(2)):
            self.spawn(order[1 + r.below(5)])
        self.see()

    def dig(self, a, b):
        r = self.r
        (ax, ay, aw, ah), (bx, by, bw, bh) = self.rooms[a], self.rooms[b]
        horiz = b == a + 1
        if horiz: x, y = ax + aw, ay + r.below(ah); tx, ty = bx - 1, by + r.below(bh)
        else: x, y = ax + r.below(aw), ay + ah; tx, ty = bx + r.below(bw), by - 1
        self.setm(x, y, "+" if r.chance(60) else ".")
        self.setm(tx, ty, "+" if r.chance(60) else ".")
        if horiz: cx, cy, ex, ey = x + 1, y, tx - 1, ty; mid = (cx + ex) // 2
        else: cx, cy, ex, ey = x, y + 1, tx, ty - 1; mid = (cy + ey) // 2
        while True:
            if self.m(cx, cy) == 32: self.setm(cx, cy, "#")
            if (cx, cy) == (ex, ey): break
            if horiz:
                if cx != mid or cy == ey: cx += 1 if ex > cx else -1
                else: cy += 1 if ey > cy else -1
            else:
                if cy != mid or cx == ex: cy += 1 if ey > cy else -1
                else: cx += 1 if ex > cx else -1

    def spot(self, room):
        x0, y0, w, h = self.rooms[room]
        for _ in range(50):
            x, y = x0 + self.r.below(w), y0 + self.r.below(h)
            if self.m(x, y) == ord(".") and self.mon_at(x, y) is None and (x, y) != (self.px, self.py):
                return x, y
        return x0, y0

    def add_item(self, it):
        for i in range(NITEM):
            if self.items[i] is None: self.items[i] = it; return

    def random_item(self, x, y):
        r = self.r; k = r.below(10)
        if k < 3: it = ["$", 0, x, y, r.d(self.dlvl + 1, 8)]
        elif k < 5: it = ["!", r.below(4), x, y, 1]
        elif k < 7: it = ["?", r.below(4), x, y, 1]
        elif k < 8: it = ["%", 0, x, y, 1]
        elif k < 9: it = [")", min(3, r.below(self.dlvl + 1)), x, y, 1]
        else: it = ["[", min(2, r.below(self.dlvl)), x, y, 1]
        self.add_item(it)

    def add_mon(self, k, x, y):
        for i in range(NMON):
            if self.mons[i] is None:
                self.mons[i] = [k, x, y, self.r.d(MONSTERS[k][3], 8), 0, 1 if self.r.chance(30) else 0]  # kind x y hp energy awake
                return

    def nmons(self): return sum(m is not None for m in self.mons)

    def spawn(self, room=None):
        r = self.r
        n = sum(1 for k in MONSTERS[:-1] if k[2] <= self.dlvl)
        k = r.below(n)
        if room is None: room = r.below(6)
        x, y = self.spot(room)
        if abs(x - self.px) + abs(y - self.py) > 3 and self.nmons() < NMON: self.add_mon(k, x, y)

    # ------------------------------------------------------------ seeing
    def room_of(self, x, y):
        for i, (x0, y0, w, h) in enumerate(self.rooms):
            if x0 - 1 <= x <= x0 + w and y0 - 1 <= y <= y0 + h: return i
        return 255

    def visible(self, x, y):
        i = self.room_of(self.px, self.py)
        if i != 255 and self.m(self.px, self.py) != ord("+") and self.room_of(x, y) == i: return True
        return abs(x - self.px) <= 1 and abs(y - self.py) <= 1

    def see(self):
        i = self.room_of(self.px, self.py)
        if i != 255 and self.m(self.px, self.py) != ord("+"):
            x0, y0, w, h = self.rooms[i]
            for y in range(y0 - 1, y0 + h + 1):
                for x in range(x0 - 1, x0 + w + 1): self.map[y * MW + x] |= SEEN
        for y in range(self.py - 1, self.py + 2):
            for x in range(self.px - 1, self.px + 2):
                if 0 <= x < MW and 0 <= y < MH: self.map[y * MW + x] |= SEEN

    def reveal(self):
        for i in range(MW * MH):
            if self.map[i] & 0x7F != 32: self.map[i] |= SEEN

    def mon_at(self, x, y):
        for i, m in enumerate(self.mons):
            if m is not None and m[1] == x and m[2] == y: return i
        return None

    def walkable(self, x, y):
        return 0 <= x < MW and 0 <= y < MH and chr(self.m(x, y)) in ".#+<>"

    # ------------------------------------------------------------ text
    def say(self, s):
        if len(self.msgs) < NMSG: self.msgs.append(s[:COLS])

    def iname(self, it):
        c, s, n = it[0], it[1], it[2]
        if c == "%": return "food ration" if n == 1 else f"{n} food rations"
        if c == ")": return WEAPONS[s][0]
        if c == "[": return ARMOURS[s][0]
        if c == "!": return "potion of " + POTIONS[s] if self.kp[s] else COLOURS[self.pcol[s]] + " potion"
        return "scroll of " + SCROLLS[s] if self.ks[s] else "scroll labeled " + LABELS[self.slab[s]]

    # ------------------------------------------------------------ the player's turn
    def act(self, key):
        took = False
        if key in DIRS: took = self.move(*DIRS[key])
        elif key == "5": took = True
        elif key == K_EXE:
            if self.m(self.px, self.py) == ord(">"):
                self.dlvl += 1; self.new_level(); self.say(f"you reach level {self.dlvl}."); took = True
            else: self.say("there are no stairs here.")
        if took: self.tick()

    def move(self, dx, dy):
        x, y = self.px + dx, self.py + dy
        i = self.mon_at(x, y)
        if i is not None: self.attack(i); return True
        if not self.walkable(x, y): return False
        if dx and dy and (self.m(x, y) == ord("+") or self.m(self.px, self.py) == ord("+")):
            self.say("doors block diagonals."); return False
        self.px, self.py = x, y
        for i in range(NITEM):
            it = self.items[i]
            if it is not None and it[2] == x and it[3] == y: self.pickup(i)
        if self.m(x, y) == ord(">"): self.say("there are stairs here.")
        return True

    def pickup(self, i):
        it = self.items[i]; c = it[0]
        if c == "$": self.gold += it[4]; self.items[i] = None; self.say(f"{it[4]} gold pieces."); return
        if c == "*": self.won = True; self.items[i] = None; self.say("the orb is yours!"); return
        if c == "%":
            for o in self.inv:
                if o is not None and o[0] == "%":
                    o[2] += 1; self.items[i] = None; self.say("you have " + self.iname(o) + "."); return
        n = self.ninv()
        if n == NINV: self.say("your pack is full."); return
        self.inv[n] = [c, it[1], 1, 0]; self.items[i] = None
        self.say(f"{n + 1} - " + self.iname(self.inv[n]) + ".")

    def ninv(self): return sum(o is not None for o in self.inv)

    def attack(self, i):
        r = self.r; m = self.mons[i]; k = MONSTERS[m[0]]
        m[5] = 1
        if r.d(1, 20) + self.xl + self.wb >= 10 + k[4] // 2:
            wd = next(WEAPONS[o[1]][1] for o in self.inv if o is not None and o[0] == ")" and o[3])
            dmg = r.d(1, wd) + self.wb
            if dmg >= m[3]:
                self.mons[i] = None; self.say(f"you kill the {k[0]}!"); self.gain(k[7])
                if r.chance(20): self.add_item(["%", 0, m[1], m[2], 1])
            else: m[3] -= dmg; self.say(f"you hit the {k[0]}.")
        else: self.say(f"you miss the {k[0]}.")

    def gain(self, xp):
        self.xp = min(255, self.xp + xp)
        while self.xl < 7 and self.xp >= XPNEED[self.xl - 1]:
            self.xl += 1; up = self.r.d(1, 8); self.maxhp += up; self.hp += up
            self.say(f"welcome to xp level {self.xl}.")

    def hurt(self, n, by):
        if n >= self.hp: self.hp = 0; self.dead = by; self.say("you die...")
        else: self.hp -= n

    def use(self, i):
        it = self.inv[i]
        if it is None: return False
        c, s = it[0], it[1]; r = self.r
        if c == "%":
            self.nut = min(1500, self.nut + 800); self.say("this food is delicious!")
            it[2] -= 1
            if it[2] == 0: self.drop_inv(i)
        elif c == ")":
            for o in self.inv:
                if o is not None and o[0] == ")": o[3] = 0
            it[3] = 1; self.say("you wield the " + WEAPONS[s][0] + ".")
        elif c == "[":
            for o in self.inv:
                if o is not None and o[0] == "[": o[3] = 0
            it[3] = 1; self.ac = 10 - ARMOURS[s][1]; self.say("you wear the " + ARMOURS[s][0] + ".")
        elif c == "!":
            self.drop_inv(i); self.kp[s] = 1
            if s == 0:
                self.hp = min(self.maxhp + 1, self.hp + r.d(4, 4)); self.maxhp = max(self.maxhp, self.hp)
                self.say("you feel better.")
            elif s == 1: self.maxhp += 3; self.hp = self.maxhp; self.say("you feel much better.")
            elif s == 2: self.say("yecch! it tastes rotten."); self.hurt(r.d(1, 6), "potion")
            else: self.reveal(); self.say("you feel perceptive.")
        else:
            self.drop_inv(i); self.ks[s] = 1
            if s == 0: self.px, self.py = self.spot(r.below(6)); self.say("you feel jumpy.")
            elif s == 1: self.reveal(); self.say("a map forms in your mind.")
            elif s == 2: self.wb += 1; self.say("your weapon glows blue.")
            else: self.say("the room lights up.")
        self.tick()
        return True

    def drop_inv(self, i):
        self.inv[i:] = self.inv[i + 1:] + [None]

    def tick(self):
        r = self.r
        for i in range(NMON):
            m = self.mons[i]
            if m is None: continue
            m[4] += MONSTERS[m[0]][6]
            while m[4] >= 12 and not self.dead:
                m[4] -= 12; self.mon_move(m)
        if self.dead: return
        if self.nut > 0:
            self.nut -= 1
            if self.nut == 150: self.say("you are getting hungry.")
            if self.nut == 0: self.say("you faint from hunger.")
        else:
            self.hurt(1, "hunger")
            if self.dead: return
        self.regen += 1
        if self.regen >= 20 - min(10, self.xl):
            self.regen = 0
            if self.hp < self.maxhp: self.hp += 1
        if r.chance(2) and self.nmons() < NMON: self.spawn()
        self.see()

    def mon_move(self, m):
        r = self.r; k = MONSTERS[m[0]]
        dx, dy = self.px - m[1], self.py - m[2]
        if not m[5]:
            if self.visible(m[1], m[2]) and r.chance(40): m[5] = 1
            return
        if -1 <= dx <= 1 and -1 <= dy <= 1:
            if r.d(1, 20) + k[4] >= 10 + self.ac:
                self.say(f"the {k[0]} hits!"); self.hurt(r.d(1, k[5]), k[0])
            else: self.say(f"the {k[0]} misses.")
            return
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        rx, ry = r.below(3) - 1, r.below(3) - 1
        for tx, ty in ((sx, sy), (sx, 0), (0, sy), (rx, ry)):
            x, y = m[1] + tx, m[2] + ty
            if (tx or ty) and self.walkable(x, y) and self.mon_at(x, y) is None and (x, y) != (self.px, self.py):
                if tx and ty and (self.m(x, y) == ord("+") or self.m(m[1], m[2]) == ord("+")): continue
                m[1], m[2] = x, y; return

    # ------------------------------------------------------------ screens
    def status(self):
        s = f"dl{self.dlvl} ${self.gold} hp{self.hp}/{self.maxhp} xl{self.xl}"
        if self.nut < 150: s += " hun"
        return s

    def view(self, msg, status=None):
        rows = [msg]
        ox = min(max(self.px - 12, 0), MW - COLS); oy = min(max(self.py - 4, 0), MH - VROWS)
        for vy in range(VROWS):
            rows.append("".join(chr(self.map[(oy + vy) * MW + ox + vx] & 0x7F) if self.map[(oy + vy) * MW + ox + vx] & SEEN
                                else " " for vx in range(COLS)))
        rows.append(status if status is not None else self.status())
        g = [list(r.ljust(COLS)[:COLS]) for r in rows]
        for it in self.items:
            if it is not None and self.map[it[3] * MW + it[2]] & SEEN and ox <= it[2] < ox + COLS and oy <= it[3] < oy + VROWS:
                g[1 + it[3] - oy][it[2] - ox] = it[0]
        for m in self.mons:
            if m is not None and self.visible(m[1], m[2]) and ox <= m[1] < ox + COLS and oy <= m[2] < oy + VROWS:
                g[1 + m[2] - oy][m[1] - ox] = MONSTERS[m[0]][1]
        g[1 + self.py - oy][self.px - ox] = "@"
        return ["".join(r) for r in g]

    def flush(self):
        """The screens for the queued messages: all but the last wait on --more--."""
        msgs = self.msgs or [""]; self.msgs = []
        return [self.view(m, "--more--") for m in msgs[:-1]], self.view(msgs[-1])

    def pack(self):
        rows = ["what do you want to use?"]
        for i, o in enumerate(self.inv):
            if o is None: rows.append(""); continue
            s = f"{i + 1} " + self.iname(o)
            if o[3]: s += " (in use)"
            rows.append(s)
        rows.append("1-8, or another key")
        return [r.ljust(COLS)[:COLS] for r in rows]

    def tomb(self):
        rows = TOMB[:]
        rows[7] = rows[7][:8] + (self.dead + rows[7][8 + len(self.dead):])
        g = f"{self.gold} au"; rows[8] = rows[8][:8] + g + rows[8][8 + len(g):]
        return [r.ljust(COLS)[:COLS] for r in rows]

    def victory(self):
        rows = WIN[:]
        rows[6] = f"   {self.gold} gold, xp level {self.xl}"
        return [r.ljust(COLS)[:COLS] for r in rows]


TOMB = ["", "      .----------.", "      |   rest   |", "      |    in    |", "      |  peace   |",
        "      |  killed  |", "      |    by    |", "      |          |", "    __|          |__", "press a key"]
WIN = ["", "", "   you escape the", "   dungeon with the", "   orb of ages!", "", "", "", "", "press a key"]


class Session:
    """Keys in, screens out, over game after game: the whole program, as the calculator runs it.
    It opens on the seed screen; each screen is where the program waits for a key, and press(k)
    returns the next one. After a game ends it goes back to the seed screen."""

    def __init__(self):
        self.state = "seed"; self.digits = ""; self.pending = []; self.g = None
        self.screen = self.seed_screen()

    def seed_screen(self):
        rows = list(SEEDROWS); rows[5] = "  seed: " + self.digits + "_"
        return [r.ljust(COLS)[:COLS] for r in rows]

    def press(self, k):
        g = self.g
        if self.pending:                       # a --more-- screen: any key
            self.screen = self.pending.pop(0); return self.screen
        if self.state == "seed":
            if k in "0123456789" and len(self.digits) < 5: self.digits += k
            elif k == K_AC: self.digits = ""
            elif k == K_EXE and self.digits:
                v = int(self.digits)
                if 1 <= v <= 65535:
                    self.g = g = Game(Rng(v)); self.state = "play"
                    more, last = g.flush(); self.pending = more + [last]
                    self.screen = self.pending.pop(0); return self.screen
                self.digits = ""
            self.screen = self.seed_screen(); return self.screen
        if self.state == "after":              # the last message is up; the tombstone or victory follows
            self.state = "end"; self.screen = g.tomb() if g.dead else g.victory(); return self.screen
        if self.state == "end":
            self.state = "seed"; self.digits = ""; self.screen = self.seed_screen(); return self.screen
        elif self.state == "pack":
            self.state = "play"
            if k in "12345678" and g.inv[int(k) - 1] is not None: g.use(int(k) - 1)
        elif k == K_AC:
            self.state = "pack"; self.screen = g.pack(); return self.screen
        else: g.act(k)
        more, last = g.flush()
        if g.dead or g.won: self.state = "after"
        self.pending = more + [last]
        self.screen = self.pending.pop(0); return self.screen


SEEDROWS = ["", "        calchack", "", " enter a seed, 1-65535", " exe starts, ac clears", "", "",
            " 1-9  walk, fight", " 5    rest   exe  stairs", " ac   pack, 1-8 use"]


# ---------------------------------------------------------------- a bot, for the demo
def bot(g):
    """A key: fight, drink when hurt, eat when hungry, use new things, pick things up, explore, descend."""
    def use(i): return [K_AC, str(i + 1)]
    inv = [o for o in g.inv if o is not None]
    if g.nut < 150:
        for i, o in enumerate(inv):
            if o[0] == "%": return use(i)
    if g.hp < g.maxhp // 3:
        for i, o in enumerate(inv):
            if o[0] == "!" and (not g.kp[o[1]] or o[1] < 2): return use(i)
    for m in g.mons:
        if m is not None and max(abs(m[1] - g.px), abs(m[2] - g.py)) == 1:
            dx, dy = m[1] - g.px, m[2] - g.py
            if not (dx and dy and ord("+") in (g.m(m[1], m[2]), g.m(g.px, g.py))):
                return [next(k for k, v in DIRS.items() if v == (dx, dy))]
    wd = next(o for o in inv if o[0] == ")" and o[3]); ar = next(o for o in inv if o[0] == "[" and o[3])
    for i, o in enumerate(inv):
        if o[0] == ")" and WEAPONS[o[1]][1] > WEAPONS[wd[1]][1]: return use(i)
        if o[0] == "[" and ARMOURS[o[1]][1] > ARMOURS[ar[1]][1]: return use(i)
        if o[0] == "?" and not g.ks[o[1]]: return use(i)
    full = g.ninv() == NINV
    want = [it for it in g.items if it is not None and g.map[it[3] * MW + it[2]] & SEEN and (not full or it[0] in "$%*")]
    if g.m(g.px, g.py) == ord(">") and not want: return [K_EXE]
    from collections import deque
    goals = [lambda x, y: any((it[2], it[3]) == (x, y) for it in want),
             lambda x, y: any(0 <= x + a < MW and 0 <= y + b < MH and not g.map[(y + b) * MW + x + a] & SEEN
                              and g.m(x + a, y + b) != 32 for a in (-1, 0, 1) for b in (-1, 0, 1)),
             lambda x, y: g.m(x, y) == ord(">")]
    for goal in goals:
        prev = {(g.px, g.py): None}; q = deque([(g.px, g.py)])
        while q:
            x, y = q.popleft()
            if (x, y) != (g.px, g.py) and goal(x, y):
                while prev[(x, y)] != (g.px, g.py): x, y = prev[(x, y)]
                return [next(k for k, v in DIRS.items() if v == (x - g.px, y - g.py))]
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    nx, ny = x + a, y + b
                    if (nx, ny) in prev or not g.walkable(nx, ny) or not g.map[ny * MW + nx] & SEEN: continue
                    if a and b and ord("+") in (g.m(nx, ny), g.m(x, y)): continue
                    prev[(nx, ny)] = (x, y); q.append((nx, ny))
    return ["5"]


def bot_keys(nkeys=4000, games=1):
    """Keys for the bot over the session, and the screens after each."""
    s = Session(); keys, screens = [], [s.screen]; played = 0
    while len(keys) < nkeys:
        if s.state == "seed":                  # game n gets seed 11111 + 1000 n, with a slip of the finger first
            ks = list(str(11111 + 1000 * played))
            if played % 2: ks = ["9", "9", "9", "9", "9", K_EXE, "7", K_AC] + ks    # 99999 is refused
            ks.append(K_EXE)
        elif s.pending or s.state in ("after", "end"):
            if s.state == "end": played += 1
            if played == games: break
            ks = [K_EXE]
        else: ks = bot(s.g)
        for k in ks: keys.append(k); screens.append(s.press(k))
    return keys, screens


def image(rows):
    t = SH.Term(); t.grid = [list(r) for r in rows]; t.r, t.c = 9, COLS
    return t.image(cursor=False)


def save_gif(screens, path, ms=150):
    from PIL import Image
    ims = [Image.fromarray(np.where(image(s), 35, 215).astype(np.uint8)).resize((96 * 4, 64 * 4), Image.NEAREST)
           for s in screens]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[ms] * (len(ims) - 1) + [3000], loop=0)


if __name__ == "__main__":
    keys, screens = bot_keys(6000)
    print(len(keys), "keys")
    for s in screens[-12:]: print("\n".join(s)); print()
    save_gif(screens, os.path.join(HERE, "calchack-model.gif"))

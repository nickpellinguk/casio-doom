"""Delve: a small roguelike in the spirit of NetHack, for the fx-7000G's 96 x 64 screen (Python model).

The screen is minibox's 24 x 10 grid of 4 x 6 cells: row 0 is the message line, rows 1-8 a window onto the
40 x 16 level that follows the player, row 9 the status line. Levels are rooms on a 3 x 2 grid joined by
corridors into a spanning tree plus extras, so the down stairs are always reachable. Five levels; the Orb
waits on the last. Monsters are letters, potions and scrolls start unidentified, you get hungry, you die.
Everything random comes from one 16-bit xorshift, as the native version will use.

    python3 examples/rogue/model.py      # writes delve.gif, a bot playing
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, os.pardir, "minibox")]
import shell as SH

W, H = 96, 64
COLS, VROWS = 24, 8
MW, MH = 40, 16
DEPTH = 5


class Rng:
    def __init__(self, seed): self.s = seed & 0xFFFF or 1
    def next(self):
        s = self.s
        s ^= (s << 7) & 0xFFFF; s ^= s >> 9; s ^= (s << 8) & 0xFFFF
        self.s = s; return s
    def below(self, n): return self.next() % n
    def d(self, n, k=1): return sum(self.below(k) + 1 for _ in range(n))
    def chance(self, pct): return self.below(100) < pct


# ---------------------------------------------------------------- content
# name, glyph, depth from, hp dice, to-hit, damage die, speed (moves per 12 ticks), xp
MONSTERS = [
    ("rat", "r", 1, 1, 0, 3, 12, 1), ("newt", ":", 1, 1, 0, 2, 6, 1), ("jackal", "d", 1, 2, 1, 2, 12, 2),
    ("bat", "B", 2, 1, 1, 3, 18, 3), ("kobold", "k", 2, 2, 1, 4, 9, 3), ("goblin", "o", 2, 2, 2, 5, 9, 4),
    ("snake", "S", 3, 3, 3, 6, 12, 6), ("zombie", "Z", 3, 4, 2, 8, 6, 6), ("orc", "O", 4, 5, 4, 8, 9, 9),
    ("wraith", "W", 4, 5, 5, 6, 12, 12), ("troll", "T", 5, 7, 6, 10, 12, 20),
]
POTIONS = ["healing", "extra healing", "sickness", "sight"]
SCROLLS = ["teleport", "magic map", "enchant weapon", "light"]
COLOURS = ["pink", "murky", "fizzy", "golden"]
LABELS = ["XUZON", "ELBIB", "FOOBIE", "KIRJE"]
WEAPONS = [("dagger", 4), ("short sword", 6), ("axe", 8), ("long sword", 10)]
ARMOURS = [("leather armour", 2), ("ring mail", 3), ("chain mail", 5)]
WALL, FLOOR, CORR, DOOR, DOWN, UP, ROCK = "-", ".", "#", "+", ">", "<", " "


class Mon:
    def __init__(self, kind, x, y, rng):
        self.k = kind; self.x, self.y = x, y
        self.hp = rng.d(kind[3], 8); self.energy = 0; self.awake = rng.chance(30)


class Item:
    def __init__(self, cls, sub, x=0, y=0, n=1):
        self.cls, self.sub, self.x, self.y, self.n = cls, sub, x, y, n


class Game:
    def __init__(self, seed=0x5EED):
        self.rng = Rng(seed)
        r = self.rng
        self.pcol = list(range(4)); self.slab = list(range(4))
        for i in range(3, 0, -1):
            j = r.below(i + 1); self.pcol[i], self.pcol[j] = self.pcol[j], self.pcol[i]
            j = r.below(i + 1); self.slab[i], self.slab[j] = self.slab[j], self.slab[i]
        self.known_p, self.known_s = set(), set()
        self.hp = self.maxhp = 16; self.lvl = 1; self.xp = 0; self.ac = 8; self.gold = 0
        self.nut = 900; self.dlvl = 1; self.turn = 0; self.dead = None; self.won = False
        self.weapon = Item(")", 0); self.armour = Item("[", 0); self.wbonus = 0
        self.inv = [self.weapon, self.armour, Item("%", 0, n=2), Item("!", 0)]
        self.msgs = []
        self.new_level()
        self.say("Welcome to the dungeon. Find the Orb!")

    # ------------------------------------------------------------ levels
    def new_level(self):
        r = self.rng
        self.map = [[ROCK] * MW for _ in range(MH)]
        self.seen = [[False] * MW for _ in range(MH)]
        self.lit = [[False] * MW for _ in range(MH)]
        rooms = []
        for gy in range(2):
            for gx in range(3):
                cx0, cy0 = gx * 13, gy * 8              # each room and its walls stays clear of its cell's last row and column
                w = 4 + r.below(6); h = 3 + r.below(2)
                x0 = cx0 + 1 + r.below(13 - w - 2); y0 = cy0 + 1 + r.below(8 - h - 2)
                rooms.append((x0, y0, w, h))
                for y in range(y0 - 1, y0 + h + 1):
                    for x in range(x0 - 1, x0 + w + 1):
                        inside = x0 <= x < x0 + w and y0 <= y < y0 + h
                        self.map[y][x] = FLOOR if inside else (WALL if y in (y0 - 1, y0 + h) else "|")
                        self.lit[y][x] = True
        self.rooms = rooms
        # corridors: a random spanning tree over the 3 x 2 grid, plus one extra
        edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
        for i in range(len(edges) - 1, 0, -1):
            j = r.below(i + 1); edges[i], edges[j] = edges[j], edges[i]
        comp = list(range(6)); extra = 1
        def find(a):
            while comp[a] != a: a = comp[a]
            return a
        for a, b in edges:
            if find(a) != find(b): comp[find(a)] = find(b); self.dig(a, b)
            elif extra: extra -= 1; self.dig(a, b)
        # stairs, then contents
        order = list(range(6))
        for i in range(5, 0, -1):
            j = r.below(i + 1); order[i], order[j] = order[j], order[i]
        self.px, self.py = self.spot(order[0]); self.map[self.py][self.px] = UP
        if self.dlvl < DEPTH:
            sx, sy = self.spot(order[1]); self.map[sy][sx] = DOWN
        self.items, self.mons = [], []
        if self.dlvl == DEPTH:
            x, y = self.spot(order[1]); self.items.append(Item("*", 0, x, y))
            self.mons.append(Mon(MONSTERS[-1], *self.spot(order[1]), r))
        for k in range(3 + r.below(3)):
            x, y = self.spot(order[1 + r.below(5)]); self.items.append(self.random_item(x, y))
        for k in range(2 + self.dlvl + r.below(2)):
            self.spawn(order[1 + r.below(5)])
        self.see()

    def dig(self, a, b):
        r = self.rng
        (ax, ay, aw, ah), (bx, by, bw, bh) = self.rooms[a], self.rooms[b]
        if b == a + 1:    # left to right: leave a's east wall, enter b's west wall
            x, y = ax + aw, ay + r.below(ah); tx, ty = bx - 1, by + r.below(bh)
        else:             # top to bottom
            x, y = ax + r.below(aw), ay + ah; tx, ty = bx + r.below(bw), by - 1
        self.map[y][x] = DOOR if r.chance(60) else FLOOR
        self.map[ty][tx] = DOOR if r.chance(60) else FLOOR
        horiz = b == a + 1
        cx, cy = (x + 1, y) if horiz else (x, y + 1)
        ex, ey = (tx - 1, ty) if horiz else (tx, ty - 1)
        mid = (cx + ex) // 2 if horiz else (cy + ey) // 2
        while (cx, cy) != (ex, ey):
            if self.map[cy][cx] == ROCK: self.map[cy][cx] = CORR
            if horiz:
                if cx != mid or cy == ey: cx += 1 if ex > cx else -1
                else: cy += 1 if ey > cy else -1
            else:
                if cy != mid or cx == ex: cy += 1 if ey > cy else -1
                else: cx += 1 if ex > cx else -1
        if self.map[cy][cx] == ROCK: self.map[cy][cx] = CORR

    def spot(self, room):
        x0, y0, w, h = self.rooms[room]
        for _ in range(50):
            x, y = x0 + self.rng.below(w), y0 + self.rng.below(h)
            if self.map[y][x] == FLOOR and not self.mon_at(x, y) and (x, y) != (getattr(self, "px", -1), getattr(self, "py", -1)):
                return x, y
        return x0, y0

    def random_item(self, x, y):
        r = self.rng; k = r.below(10)
        if k < 3: return Item("$", 0, x, y, r.d(self.dlvl + 1, 8))
        if k < 5: return Item("!", r.below(4), x, y)
        if k < 7: return Item("?", r.below(4), x, y)
        if k < 8: return Item("%", 0, x, y)
        if k < 9: return Item(")", min(3, r.below(self.dlvl + 1)), x, y)
        return Item("[", min(2, r.below(self.dlvl)), x, y)

    def spawn(self, room=None):
        r = self.rng
        pool = [m for m in MONSTERS[:-1] if m[2] <= self.dlvl]
        k = pool[r.below(len(pool))]
        if room is None: room = r.below(6)
        x, y = self.spot(room)
        if abs(x - self.px) + abs(y - self.py) > 3: self.mons.append(Mon(k, x, y, r))

    # ------------------------------------------------------------ helpers
    def say(self, s): self.msgs.append(s)
    def mon_at(self, x, y):
        for m in getattr(self, "mons", []):
            if (m.x, m.y) == (x, y): return m
    def walkable(self, x, y):
        return 0 <= x < MW and 0 <= y < MH and self.map[y][x] in (FLOOR, CORR, DOOR, DOWN, UP)
    def room_of(self, x, y):
        for i, (x0, y0, w, h) in enumerate(self.rooms):
            if x0 - 1 <= x <= x0 + w and y0 - 1 <= y <= y0 + h: return i
    def visible(self, x, y):
        i = self.room_of(self.px, self.py)
        if i is not None and self.map[self.py][self.px] != DOOR and self.room_of(x, y) == i: return True
        return abs(x - self.px) <= 1 and abs(y - self.py) <= 1
    def see(self):
        for y in range(MH):
            for x in range(MW):
                if self.visible(x, y): self.seen[y][x] = True
    def iname(self, it, a=True):
        c = it.cls
        if c == "$": return f"{it.n} gold pieces"
        if c == "*": return "the Orb of Ages"
        if c == "%": return ("a food ration" if it.n == 1 else f"{it.n} food rations") if a else "food ration"
        if c == ")": return ("a " if a else "") + WEAPONS[it.sub][0]
        if c == "[": return ("a " if a else "") + ARMOURS[it.sub][0]
        if c == "!":
            s = f"potion of {POTIONS[it.sub]}" if it.sub in self.known_p else f"{COLOURS[self.pcol[it.sub]]} potion"
        else:
            s = f"scroll of {SCROLLS[it.sub]}" if it.sub in self.known_s else f"scroll labeled {LABELS[self.slab[it.sub]]}"
        if not a: return s
        return ("an " if s[0] in "aeiou" else "a ") + s

    # ------------------------------------------------------------ the player's turn
    def act(self, cmd):
        """cmd: ('move', dx, dy) | ('rest',) | ('down',) | ('use', index). Returns True if time passed."""
        if self.dead or self.won: return False
        took = False
        if cmd[0] == "move": took = self.move(cmd[1], cmd[2])
        elif cmd[0] == "rest": took = True
        elif cmd[0] == "down":
            if self.map[self.py][self.px] == DOWN:
                self.dlvl += 1; self.new_level(); self.say(f"You descend to level {self.dlvl}."); took = True
            else: self.say("You can't go down here.")
        elif cmd[0] == "use": took = self.use(cmd[1])
        if took: self.tick()
        return took

    def move(self, dx, dy):
        x, y = self.px + dx, self.py + dy
        m = self.mon_at(x, y)
        if m: self.attack(m); return True
        if not self.walkable(x, y): return False
        if dx and dy and DOOR in (self.map[y][x], self.map[self.py][self.px]):
            self.say("You can't move diagonally through a door."); return False
        self.px, self.py = x, y
        for it in [i for i in self.items if (i.x, i.y) == (x, y)]:
            self.pickup(it)
        if self.map[y][x] == DOWN: self.say("There is a staircase down here.")
        return True

    def pickup(self, it):
        self.items.remove(it)
        if it.cls == "$": self.gold += it.n; self.say(f"{it.n} gold pieces."); return
        if it.cls == "*": self.won = True; self.say("You grab the Orb of Ages! You win!"); return
        for o in self.inv:
            if it.cls == "%" and o.cls == "%": o.n += 1; self.say("You now have " + self.iname(o) + "."); return
        if len(self.inv) >= 8: self.items.append(it); self.say("Your pack is full."); return
        self.inv.append(it); self.say(chr(97 + len(self.inv) - 1) + " - " + self.iname(it) + ".")

    def attack(self, m):
        r = self.rng
        if r.d(1, 20) + self.lvl + self.wbonus >= 10 + m.k[4] // 2:
            dmg = r.d(1, WEAPONS[self.weapon.sub][1]) + self.wbonus
            m.hp -= dmg; m.awake = True
            if m.hp <= 0:
                self.mons.remove(m); self.say(f"You kill the {m.k[0]}!"); self.gain(m.k[7])
                if r.chance(20): self.items.append(Item("%", 0, m.x, m.y))
            else: self.say(f"You hit the {m.k[0]}.")
        else: self.say(f"You miss the {m.k[0]}."); m.awake = True

    def gain(self, xp):
        self.xp += xp
        while self.xp >= 10 * 2 ** (self.lvl - 1):
            self.lvl += 1; up = self.rng.d(1, 8); self.maxhp += up; self.hp += up
            self.say(f"Welcome to experience level {self.lvl}.")

    def use(self, i):
        if i >= len(self.inv): return False
        it = self.inv[i]; r = self.rng
        if it.cls == "%":
            self.nut = min(1500, self.nut + 800); self.say("This food ration is delicious!")
            it.n -= 1
            if it.n == 0: self.inv.remove(it)
            return True
        if it.cls == ")":
            self.weapon = it; self.say("You wield " + self.iname(it) + "."); return True
        if it.cls == "[":
            self.armour = it; self.ac = 10 - ARMOURS[it.sub][1]; self.say("You put on " + self.iname(it) + "."); return True
        if it.cls == "!":
            self.inv.remove(it); s = it.sub; self.known_p.add(s)
            if s == 0: self.hp = min(self.maxhp + 1, self.hp + r.d(4, 4)); self.maxhp = max(self.maxhp, self.hp); self.say("You feel better.")
            elif s == 1: self.hp = self.maxhp = self.maxhp + 3; self.say("You feel much better.")
            elif s == 2: self.hp -= r.d(1, 6); self.say("Yecch! This tastes rotten."); self.check_dead("a bad potion")
            else: self.reveal(); self.say("You feel very perceptive.")
            return True
        if it.cls == "?":
            self.inv.remove(it); s = it.sub; self.known_s.add(s)
            if s == 0: self.px, self.py = self.spot(r.below(6)); self.say("You feel very jumpy.")
            elif s == 1: self.reveal(); self.say("A map coalesces in your mind!")
            elif s == 2: self.wbonus += 1; self.say("Your weapon glows blue for a moment.")
            else: self.say("A lit field surrounds you!")
            return True
        return False

    def reveal(self):
        for y in range(MH):
            for x in range(MW):
                if self.map[y][x] != ROCK: self.seen[y][x] = True

    def check_dead(self, by):
        if self.hp <= 0 and not self.dead: self.dead = by; self.say("You die...")

    def tick(self):
        r = self.rng; self.turn += 1
        for m in list(self.mons):
            if self.dead: break
            m.energy += m.k[6]
            while m.energy >= 12 and not self.dead:
                m.energy -= 12; self.mon_move(m)
        self.nut -= 1
        if self.nut == 150: self.say("You are beginning to feel hungry.")
        if self.nut == 0: self.say("You faint from lack of food."); 
        if self.nut < 0: self.hp -= 1; self.check_dead("starvation")
        if self.turn % (20 - min(10, self.lvl)) == 0 and self.hp < self.maxhp: self.hp += 1
        if r.chance(2) and len(self.mons) < 8: self.spawn()
        self.see()

    def mon_move(self, m):
        r = self.rng
        dx, dy = self.px - m.x, self.py - m.y
        if not m.awake:
            if self.visible(m.x, m.y) and r.chance(40): m.awake = True
            return
        if max(abs(dx), abs(dy)) == 1:
            if r.d(1, 20) + m.k[4] >= 10 + self.ac:
                self.hp -= r.d(1, m.k[5]); self.say(f"The {m.k[0]} hits!"); self.check_dead(("an " if m.k[0][0] in "aeiou" else "a ") + m.k[0])
            else: self.say(f"The {m.k[0]} misses.")
            return
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        for tx, ty in ((sx, sy), (sx, 0), (0, sy), (r.below(3) - 1, r.below(3) - 1)):
            x, y = m.x + tx, m.y + ty
            if (tx or ty) and self.walkable(x, y) and not self.mon_at(x, y) and (x, y) != (self.px, self.py):
                if tx and ty and DOOR in (self.map[y][x], self.map[m.y][m.x]): continue
                m.x, m.y = x, y; return

    # ------------------------------------------------------------ the screen
    def cells(self, msg):
        """24 x 10 characters (and an invert mask) for the current state."""
        g = [[" "] * COLS for _ in range(10)]; inv = np.zeros((10, COLS), bool)
        for i, c in enumerate(msg[:COLS]): g[0][i] = c
        ox = min(max(self.px - COLS // 2, 0), MW - COLS); oy = min(max(self.py - VROWS // 2, 0), MH - VROWS)
        for vy in range(VROWS):
            for vx in range(COLS):
                x, y = ox + vx, oy + vy
                if not self.seen[y][x]: continue
                c = self.map[y][x]
                if c == FLOOR and not self.visible(x, y) and self.lit[y][x] is False: c = " "
                g[1 + vy][vx] = c
        for it in self.items:
            if self.seen[it.y][it.x] and ox <= it.x < ox + COLS and oy <= it.y < oy + VROWS:
                g[1 + it.y - oy][it.x - ox] = it.cls
        for m in self.mons:
            if self.visible(m.x, m.y) and ox <= m.x < ox + COLS and oy <= m.y < oy + VROWS:
                g[1 + m.y - oy][m.x - ox] = m.k[1]
        g[1 + self.py - oy][self.px - ox] = "@"; inv[1 + self.py - oy, self.px - ox] = True
        st = f"D{self.dlvl} ${self.gold} HP{max(self.hp,0)}/{self.maxhp} XL{self.lvl}"
        if self.nut < 150: st += " Hun"
        for i, c in enumerate(st[:COLS]): g[9][i] = c
        return g, inv


def draw(g, inv):
    img = np.ones((H, W), np.uint8)
    for r in range(10):
        for c in range(COLS):
            cols = SH.glyph_cols(g[r][c]) if g[r][c] != " " else [0, 0, 0]
            y0 = 6 * r + 2 if r < 9 else 6 * r + 3
            if r == 0: y0 = 1
            for x in range(3):
                for k in range(5):
                    if cols[x] >> k & 1: img[y0 + k, 4 * c + x] = 0
            if inv[r, c]:
                img[y0 - 1:y0 + 6, 4 * c:4 * c + 4] ^= 1
    img[7, :] = 0                       # rule under the message line
    img[57, :] = 0                      # rule above the status line
    return img


def tombstone(g):
    lines = ["", "      ----------", "     /  REST   \\", "    /   IN      \\", "    |  PEACE    |",
             "    | " + f"killed by"[:10].ljust(10) + "|", "    | " + g.dead[:10].ljust(10) + "|",
             "    | " + f"{g.gold} au".ljust(10) + "|", "   *|  *  *  *  |*", "  _______________"]
    G = [[" "] * COLS for _ in range(10)]
    for r, s in enumerate(lines):
        for i, c in enumerate(s[:COLS]): G[r][i] = c
    img = np.ones((H, W), np.uint8)
    for r in range(10):
        for c in range(COLS):
            cols = SH.glyph_cols(G[r][c]) if G[r][c] != " " else [0, 0, 0]
            for x in range(3):
                for k in range(5):
                    if cols[x] >> k & 1: img[6 * r + 2 + k, 4 * c + x] = 0
    return img


# ---------------------------------------------------------------- a bot, for the demo
def bot(g):
    """Fight, drink when hurt, eat when hungry, pick things up, explore, then take the stairs."""
    if g.nut < 150:
        for i, it in enumerate(g.inv):
            if it.cls == "%": return ("use", i)
    if g.hp < g.maxhp // 3:
        for i, it in enumerate(g.inv):
            if it.cls == "!" and (it.sub not in g.known_p or it.sub < 2): return ("use", i)
    for m in g.mons:
        if max(abs(m.x - g.px), abs(m.y - g.py)) == 1:
            dx, dy = m.x - g.px, m.y - g.py
            if not (dx and dy and DOOR in (g.map[m.y][m.x], g.map[g.py][g.px])): return ("move", dx, dy)
    for i, it in enumerate(g.inv):
        if it.cls == ")" and it is not g.weapon and WEAPONS[it.sub][1] > WEAPONS[g.weapon.sub][1]: return ("use", i)
        if it.cls == "[" and it is not g.armour and ARMOURS[it.sub][1] > ARMOURS[g.armour.sub][1]: return ("use", i)
        if it.cls == "?" and it.sub not in g.known_s: return ("use", i)
    if g.map[g.py][g.px] == DOWN and not any(g.seen[i.y][i.x] and (len(g.inv) < 8 or i.cls in "$%*") for i in g.items): return ("down",)
    # BFS to: a seen item, else an unseen frontier, else the down stairs
    from collections import deque
    want = [i for i in g.items if g.seen[i.y][i.x] and (len(g.inv) < 8 or i.cls in "$%*")]
    goals = [lambda x, y: any((i.x, i.y) == (x, y) for i in want),
             lambda x, y: any(0 <= x + a < MW and 0 <= y + b < MH and not g.seen[y + b][x + a] and g.map[y + b][x + a] != ROCK
                              for a in (-1, 0, 1) for b in (-1, 0, 1)),
             lambda x, y: g.map[y][x] == DOWN]
    for goal in goals:
        prev = {(g.px, g.py): None}; q = deque([(g.px, g.py)])
        while q:
            x, y = q.popleft()
            if (x, y) != (g.px, g.py) and goal(x, y):
                while prev[(x, y)] != (g.px, g.py): x, y = prev[(x, y)]
                return ("move", x - g.px, y - g.py)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    nx, ny = x + a, y + b
                    if (nx, ny) in prev or not g.walkable(nx, ny) or not g.seen[ny][nx]: continue
                    if a and b and DOOR in (g.map[ny][nx], g.map[y][x]): continue
                    prev[(nx, ny)] = (x, y); q.append((nx, ny))
    return ("rest",)


def play(seed, maxturns=3000):
    """Frames of a bot game: each message shown on its own frame, like --More--."""
    g = Game(seed); frames = []
    def show():
        msgs = g.msgs or [""]; g.msgs = []
        for i, m in enumerate(msgs):
            frames.append(draw(*g.cells(m + (" --More--" if i < len(msgs) - 1 and len(m) < 16 else ""))))
    show()
    while not g.dead and not g.won and g.turn < maxturns:
        g.act(bot(g)); show()
    if g.dead: frames += [tombstone(g)] * 20
    else: frames += [frames[-1]] * 20
    return g, frames


if __name__ == "__main__":
    from PIL import Image
    best = None
    for seed in range(1, 40):
        g, fr = play(seed)
        print(seed, "won" if g.won else f"died on {g.dlvl} ({g.dead})" if g.dead else "timeout", len(fr))
        if g.won and (best is None or len(fr) < len(best[1])): best = (seed, fr)
    seed, fr = best or (1, play(1)[1])
    ims = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fr]
    ims[0].save(os.path.join(HERE, "delve.gif"), save_all=True, append_images=ims[1:], duration=120, loop=0)
    ims[len(ims) // 3].save(os.path.join(HERE, "delve.png"))
    print("gif: seed", seed, len(fr), "frames")

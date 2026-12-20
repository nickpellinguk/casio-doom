"""9x9 Go on the fx-7000G: the Python model (rules, the computer player, the screen) before any native code.

The computer player is flat Monte Carlo with AMAF ("all moves as first"): from the position, play P random games
to the end; every point the player to move took first in a game shares in that game's win or loss; play the point
with the best win rate. No tree, so it fits the calculator's 2 KB of RAM: an 11x11 board with a border (121 bytes),
a copy for the playout, and 81 points x (wins, visits).

Playouts: capture anything the last move left in atari, else a random legal point that does not fill one of the
player's own eyes; a game ends after two passes or 160 moves. Scoring: area (stones + territory), komi 7.

    python3 examples/go/gomodel.py           # a game between two computer players -> go-game.gif, and strength checks
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "binface"))
import model as BM                      # the 3x5 font and GIF writer

N, S = 9, 11                            # board size; stride with a border
EMPTY, BLACK, WHITE, EDGE = 0, 1, 2, 3
PASS = 0
KOMI = 7
DIRS = (-S, 1, S, -1)
POINTS = [(y + 1) * S + x + 1 for y in range(N) for x in range(N)]


class RNG:                              # the same 16-bit Galois LFSR the other native builds use
    def __init__(s, v=0xACE1): s.v = v

    def __call__(s):
        lsb = s.v & 1; s.v >>= 1
        if lsb: s.v ^= 0xB400
        return s.v & 0xFF


class Board:
    """The board as the native code keeps it: colours, and for each string (a chain of stones) a ring list of its
    stones, its head, and its pseudo-liberty count (each empty neighbour counted once per stone touching it; zero
    exactly when the string has no liberties). 121 bytes each; work counts the cells touched."""
    def __init__(s):
        s.c = [EDGE] * (S * S)
        for p in POINTS: s.c[p] = EMPTY
        s.head = list(range(S * S)); s.nxt = list(range(S * S)); s.plib = [0] * (S * S)
        s.ko = 0; s.caps = [0, 0, 0]; s.passes = 0; s.moves = 0; s.last = 0
        s.work = 0

    def copy(s):
        b = Board.__new__(Board)
        b.c = s.c[:]; b.head = s.head[:]; b.nxt = s.nxt[:]; b.plib = s.plib[:]
        b.ko = s.ko; b.caps = s.caps[:]; b.passes = s.passes; b.moves = s.moves; b.last = s.last
        b.work = 0
        return b

    def stones(s, h):
        p = h
        while True:
            yield p
            p = s.nxt[p]
            if p == h: return

    def adj(s, p):
        """The distinct neighbouring strings of p: {head: adjacencies}."""
        out = {}
        for d in DIRS:
            q = p + d; s.work += 1
            if s.c[q] in (BLACK, WHITE):
                h = s.head[q]; out[h] = out.get(h, 0) + 1
        return out

    def legal(s, p, col):
        if s.c[p] != EMPTY or p == s.ko: return False
        for d in DIRS:
            s.work += 1
            if s.c[p + d] == EMPTY: return True
        for h, n in s.adj(p).items():
            if s.c[h] == col and s.plib[h] > n: return True          # joins a string that keeps a liberty
            if s.c[h] != col and s.plib[h] == n: return True         # captures
        return False

    def play(s, p, col):
        """Play a legal move (or PASS) for col."""
        s.moves += 1; s.last = p
        if p == PASS: s.passes += 1; s.ko = 0; return
        s.passes = 0
        s.c[p] = col; s.head[p] = p; s.nxt[p] = p
        s.plib[p] = sum(s.c[p + d] == EMPTY for d in DIRS); s.work += 4
        taken = 0; lastcap = 0
        for h, n in s.adj(p).items():
            s.plib[h] -= n
            if s.c[h] == col:                                      # merge into p's string
                hp = s.head[p]
                for q in s.stones(h): s.head[q] = hp; s.work += 1
                s.nxt[hp], s.nxt[h] = s.nxt[h], s.nxt[hp]
                s.plib[hp] += s.plib[h]
            elif s.plib[h] == 0:                                   # capture
                for q in list(s.stones(h)):
                    s.c[q] = EMPTY; taken += 1; lastcap = q
                for q in list(s.stones(h)):
                    for d in DIRS:
                        r = q + d; s.work += 1
                        if s.c[r] in (BLACK, WHITE): s.plib[s.head[r]] += 1
        s.caps[col] += taken
        s.ko = 0
        hp = s.head[p]
        if taken == 1 and s.nxt[hp] == hp and s.plib[hp] == 1: s.ko = lastcap

    def eye(s, p, col):
        """p is empty and every neighbour is col's (or the edge): one of col's eyes."""
        s.work += 4
        return all(s.c[p + d] in (col, EDGE) for d in DIRS)

    def score(s):
        """Area score, black minus white (before komi): stones, and empty points bordering only one colour."""
        sc = 0
        for p in POINTS:
            v = s.c[p]; s.work += 1
            if v == BLACK: sc += 1
            elif v == WHITE: sc -= 1
            else:
                nb = {s.c[p + d] for d in DIRS} - {EDGE, EMPTY}; s.work += 4
                if nb == {BLACK}: sc += 1
                elif nb == {WHITE}: sc -= 1
        return sc

    def territory(s):
        """Full area count by flood fill (for the final result)."""
        sc = 0; seen = set()
        for p in POINTS:
            v = s.c[p]
            if v == BLACK: sc += 1
            elif v == WHITE: sc -= 1
            elif p not in seen:
                reg, border, st = {p}, set(), [p]
                while st:
                    q = st.pop()
                    for d in DIRS:
                        r = q + d
                        if s.c[r] == EMPTY and r not in reg: reg.add(r); st.append(r)
                        elif s.c[r] in (BLACK, WHITE): border.add(s.c[r])
                seen |= reg
                if border == {BLACK}: sc += len(reg)
                elif border == {WHITE}: sc -= len(reg)
        return sc


def playout_move(b, col, rng):
    """The playout policy: capture the last move's string if it is down to one liberty, else a random sensible point."""
    if b.last and b.c[b.last] == 3 - col:
        h = b.head[b.last]
        if b.plib[h] == 1:                                         # pseudo 1 = exactly one liberty
            for q in b.stones(h):
                for d in DIRS:
                    b.work += 1
                    if b.c[q + d] == EMPTY and b.legal(q + d, col): return q + d
    start = (rng() * 81) >> 8
    for i in range(81):
        p = POINTS[(start + i) % 81]; b.work += 1
        if b.c[p] == EMPTY and not b.eye(p, col) and b.legal(p, col): return p
    return PASS


def choose(board, col, nplay, rng, stats=None):
    """Flat Monte Carlo with AMAF: nplay random games; the root move with the best win rate (or PASS)."""
    wins = [0] * (S * S); visits = [0] * (S * S); work = 0
    for _ in range(nplay):
        b = board.copy(); who = col; first = {}
        while b.passes < 2 and b.moves < board.moves + 160:
            p = playout_move(b, who, rng)
            if p and p not in first: first[p] = who
            b.play(p, who); who = 3 - who
        sc = b.score() - KOMI
        won = (sc > 0) == (col == BLACK)
        for p, w in first.items():
            if w == col: visits[p] += 1; wins[p] += won
        work += b.work
    best, br = PASS, -1
    for p in POINTS:
        if visits[p] and board.legal(p, col) and not board.eye(p, col):
            r = wins[p] / visits[p]
            if r > br: best, br = p, r
    if stats is not None: stats.append(work / nplay)
    if br < 0.05: return PASS, br                           # hopeless (or nothing sensible left): pass
    return best, br


def random_move(board, col, rng):
    return playout_move(board, col, rng)


def name(p):
    if p == PASS: return "PASS"
    y, x = divmod(p, S)
    return "ABCDEFGHJ"[x - 1] + str(N + 1 - y)


# ---------------------------------------------------------------- the screen
W, H = 96, 64
X0, Y0, GAP = 4, 4, 7                   # the top-left intersection, and the spacing
DISC = ["..###..", ".#####.", "#######", "#######", "#######", ".#####.", "..###.."]


def draw(b, cursor=None, info=()):
    img = np.zeros((H, W), bool)
    for i in range(N):                  # the grid
        img[Y0 + GAP * i, X0:X0 + GAP * (N - 1) + 1] = True
        img[Y0:Y0 + GAP * (N - 1) + 1, X0 + GAP * i] = True
    for i in (2, 6):                    # the star points
        for j in (2, 6):
            img[Y0 + GAP * i - 1:Y0 + GAP * i + 2, X0 + GAP * j - 1:X0 + GAP * j + 2] = True
    img[Y0 + GAP * 4 - 1:Y0 + GAP * 4 + 2, X0 + GAP * 4 - 1:X0 + GAP * 4 + 2] = True
    for p in POINTS:
        v = b.c[p]
        if v not in (BLACK, WHITE): continue
        y, x = divmod(p, S); cy, cx = Y0 + GAP * (y - 1), X0 + GAP * (x - 1)
        for dy, row in enumerate(DISC):
            for dx, ch in enumerate(row):
                yy, xx = cy - 3 + dy, cx - 3 + dx
                if not (0 <= yy < H and 0 <= xx < W): continue
                edge = ch == "#" and (dy in (0, 6) or dx in (0, 6) or row[dx - 1] == "." or row[dx + 1] == "."
                                      or DISC[dy - 1][dx] == "." or DISC[dy + 1][dx] == ".")
                if ch == "#": img[yy, xx] = True if v == BLACK else edge
                elif ch == ".": pass
        if p == b.last:                 # the last move: a dot in the other colour
            img[cy, cx] = v == WHITE; img[cy, cx - 1:cx + 1] = v == WHITE
    if cursor:
        y, x = divmod(cursor, S); cy, cx = Y0 + GAP * (y - 1), X0 + GAP * (x - 1)
        for d in (-3, 3):
            img[cy + d, cx - 3:cx + 4] ^= True; img[cy - 3:cy + 4, cx + d] ^= True
    xp = 68
    for i, line in enumerate(info):
        BM.text(img, line, xp, 2 + 7 * i)
    return img


# ---------------------------------------------------------------- a game, and strength checks
def game(black, white, rng_seed=7, frames=None, label=("", "")):
    """Play a game; a computer player resigns when no move wins 1 playout in 20. Returns (board, margin, work)."""
    b = Board(); rng = RNG(rng_seed); col = BLACK; works = []; resigned = 0
    while b.passes < 2 and b.moves < 150:
        who = black if col == BLACK else white
        if who == "random": p = random_move(b, col, rng)
        else:
            p, r = choose(b, col, who, rng, works)
            if p == PASS and 0 <= r < 0.05 and b.moves > 10: resigned = col; break
        b.play(p, col)
        if frames is not None:
            frames.append(draw(b, info=["GO 9x9", f"MOVE{b.moves:>3}", ("B " if col == BLACK else "W ") + name(p), "",
                                        f"B {label[0]}", f"W {label[1]}", f"CAP {b.caps[BLACK]}", f"    {b.caps[WHITE]}"]))
        col = 3 - col
    sc = b.territory() - KOMI
    if resigned: sc = 99 if resigned == WHITE else -99
    if frames is not None:
        res = ("W" if resigned == BLACK else "B") + " RESIGN" if resigned else ("B+" if sc > 0 else "W+") + str(abs(sc))
        frames += [draw(b, info=["GO 9x9", f"MOVE{b.moves:>3}", "", "RESULT", res.replace(" RESIGN", "+R"), "", "", ""])] * 8
    return b, sc, works


if __name__ == "__main__":
    print("MC32 vs random:", [G for G in (game(32, "random", 1)[1], -game("random", 32, 4)[1])])
    res = []
    for sd in range(4):
        res.append(game(128, 32, 20 + sd)[1]); res.append(-game(32, 128, 40 + sd)[1])
    print("MC128 vs MC32 (positive: 128 won, 99 = resigned):", res)
    fr = []
    b, sc, works = game(128, 64, 11, fr, ("128", "64"))
    print(f"MC128 (black) vs MC64: margin {sc} after {b.moves} moves; cells touched per playout "
          f"{min(works):.0f}-{max(works):.0f}, mean {sum(works) / len(works):.0f}")
    BM.save_gif(fr, os.path.join(HERE, "go-game.gif"), ms=400)

"""Binface Karate: the game model. The soundbite pool, the opponent AI, and a gauntlet of fights.

Fights: walk (LEFT/RIGHT), punch, high kick, low kick, block. A block stops punches and high kicks,
not low kicks. Each opponent has an AI: how fast it walks, how keen it is to attack, how often it
blocks, which moves it likes, and how hard it hits.

Soundbites: when an opponent's health drops past a mark, or the fight drags on, it stops and fires a
soundbite of one of four types. The Count has three replies to pick from (1, 2, 3) before the timer
runs out; each type has one kind of reply that beats it:
    PROMISE  is beaten by  FACTS     (ask for the sums)
    SMEAR    is beaten by  BIN       (a bin doesn't do gossip)
    SLOGAN   is beaten by  POLICY    (a better, sillier pledge)
    U-TURN   is beaten by  RECEIPTS  (what they said last week)
The right reply staggers the opponent and costs it 30; a wrong one, or none, costs the Count.

The Count is played here by a bot (a stand-in for the player); the GIF runs the whole gauntlet:
Tory Boy, Boris, Andy, then the end boss, Nigel the slug.

    python3 examples/binface/game.py        # binface-game.gif, and the pool's size
"""
import os, random
import numpy as np
import model as M, heads as Hd, slug as SL

H, W = M.H, M.W

COUNTERS = {"PROMISE": "FACTS", "SMEAR": "BIN", "SLOGAN": "POLICY", "U-TURN": "RECEIPTS"}

REPLIES = {                                   # the Count's replies, by kind (22 characters at most)
    "FACTS":    ["costed? on a napkin?", "show us the sums.", "the figures say no."],
    "BIN":      ["i am a bin. next.", "bins don't do gossip.", "my lid stays shut."],
    "POLICY":   ["a bin in every home!", "vote bin: clean sweep.", "my pledge: no slogans."],
    "RECEIPTS": ["you said the opposite.", "tuesday you said no.", "i kept the leaflet."],
}

OPPONENTS = [                                 # name, HUD label, head, AI, soundbites (type, line, line)
    dict(name="TORY BOY", tag="TORY", head=Hd.TORYBOY, body="fat",
         ai=dict(speed=1.2, attack=0.10, block=0.30, moves={"punch": 3, "high": 1, "low": 1}, power=1.0),
         bites=[("PROMISE", "potholes fixed by 2040.", "probably."),
                ("SMEAR", "my opponent lives in", "a bin. literally."),
                ("SLOGAN", "strong, stable and", "very, very strong."),
                ("U-TURN", "we never said that.", "if we did, we didn't.")]),
    dict(name="BORIS", tag="BORIS", head=Hd.BORIS, body="fat",
         ai=dict(speed=1.6, attack=0.16, block=0.15, moves={"punch": 2, "high": 2, "low": 1}, power=1.1),
         bites=[("PROMISE", "forty new hospitals!", "well, forty-ish."),
                ("SMEAR", "cripes! the bin chap", "is a total plonker."),
                ("SLOGAN", "get it done! whatever", "it is. done!"),
                ("U-TURN", "i was always against it.", "passionately. sort of.")]),
    dict(name="ANDY", tag="ANDY", head=Hd.ANDY, body="fat",
         ai=dict(speed=1.4, attack=0.14, block=0.45, moves={"punch": 1, "high": 1, "low": 3}, power=1.1),
         bites=[("PROMISE", "a tram to every door", "by next thursday."),
                ("SMEAR", "he's not even from", "round here, our kid."),
                ("SLOGAN", "king of the north!", "(self-appointed.)"),
                ("U-TURN", "i'm not running for", "leader. this week.")]),
    dict(name="NIGEL", tag="NIGEL", head=None, body="slug",
         ai=dict(speed=1.0, attack=0.20, block=0.25, moves={"punch": 2, "high": 2, "low": 2}, power=1.4),
         bites=[("PROMISE", "take back control of", "the pub car park."),
                ("SMEAR", "the bin is a foreign", "plot. probably french."),
                ("SLOGAN", "i'm just saying what", "the pint is thinking."),
                ("U-TURN", "i quit. i'm back. i", "quit. i'm back again.")]),
]

MOVES = {          # start-up ticks, active tick, recovery ticks, reach (px), damage, height
    "punch": (1, 1, 2, 24, 8, "high"),
    "high":  (2, 1, 3, 27, 12, "high"),
    "low":   (2, 1, 2, 26, 8, "low"),
}
GAP = 18                                      # the closest two fighters stand
SB_SHOW, SB_PICK, SB_SAY = 18, 24, 14         # soundbite phases, in ticks (10 a second)


class Fighter:
    def __init__(s, x, f, power=1.0, reach=1.0):
        s.x, s.f, s.power, s.reach = x, f, power, reach
        s.hp, s.pose, s.move, s.t, s.stun, s.block, s.walk = 100, "stand", None, 0, 0, 0, 0

    def winding_up(s):
        return s.move is not None and s.t < MOVES[s.move][0]

    def act(s, foe, events):
        """One tick of the move in hand (or standing, walking, blocking)."""
        if s.stun:
            s.stun -= 1; s.pose = "hit" if s.hp > 0 else "down"; return
        if s.hp <= 0: s.pose = "down"; return
        if s.move:
            su, act, rec, reach, dmg, ht = MOVES[s.move]
            s.pose = s.move if s.t >= su else "stand"
            if s.t == su:
                blocked = foe.block > 0 and ht == "high"
                if abs(foe.x - s.x) <= reach * s.reach and not blocked and foe.hp > 0:
                    d = int(round(dmg * s.power))
                    foe.hp = max(0, foe.hp - d); foe.stun = 3; foe.move = None
                    foe.x += 3 * -foe.f                          # knocked back
                    events.append((foe, f"-{d}"))
                elif blocked: events.append((foe, "block"))
            s.t += 1
            if s.t >= su + act + rec: s.move = None
            return
        if s.block > 0: s.block -= 1; s.pose = "block"; return
        if s.walk:
            s.pose = "walk1" if (int(s.x) // 3) % 2 else "walk2"; s.walk = 0
        else: s.pose = "stand"

    def step(s, dx, foe):
        if s.move or s.stun or s.block or s.hp <= 0: return
        nx = s.x + dx
        if abs(foe.x - nx) < GAP and abs(foe.x - nx) < abs(foe.x - s.x): return
        s.x = nx; s.walk = 1

    def start(s, m):
        if not (s.move or s.stun or s.block) and s.hp > 0: s.move, s.t = m, 0


class OpponentAI:
    def __init__(s, me, ai, rng):
        s.me, s.ai, s.rng = me, ai, rng

    def think(s, count):
        me, ai, r = s.me, s.ai, s.rng
        dist = abs(count.x - me.x)
        if count.winding_up() and dist < 30 and r.random() < ai["block"] and \
                MOVES[count.move][5] == "high": me.block = 4; return
        if dist > 24: me.step(me.f * ai["speed"], count); return
        if r.random() < ai["attack"]:
            moves = [m for m, w in ai["moves"].items() for _ in range(w)]
            me.start(r.choice(moves))
        elif r.random() < 0.05: me.step(-me.f * ai["speed"], count)      # back off now and then


class CountBot:
    """The player's stand-in: closes in, attacks, blocks some high attacks, and mostly picks the
    right reply to a soundbite (but not always, and not instantly)."""
    def __init__(s, me, rng, skill=0.75):
        s.me, s.rng, s.skill = me, rng, skill

    def think(s, foe):
        me, r = s.me, s.rng
        dist = abs(foe.x - me.x)
        if foe.winding_up() and MOVES[foe.move][5] == "high" and r.random() < 0.5: me.block = 4; return
        if dist > 22: me.step(me.f * 2, foe); return
        if r.random() < 0.22: me.start(r.choice(["punch", "punch", "high", "low", "low"]))

    def pick(s, right, n=3):
        """The reply chosen (0-2) and the tick it is chosen on."""
        k = right if s.rng.random() < s.skill else s.rng.choice([i for i in range(n) if i != right])
        return k, s.rng.randrange(6, SB_PICK - 4)


def hud(img, count, foe, tag):
    img[0:6, :] = False
    M.text(img, "COUNT", 1, 0); M.text(img, tag, W - 1 - 4 * len(tag), 0)
    for x in range(20):
        img[2, 22 + x] = x < count.hp * 20 // 100
        img[2, 72 - x] = x < foe.hp * 20 // 100
    img[1, 22:42] = img[3, 22:42] = True; img[1, 53:73] = img[3, 53:73] = True


def draw_foe(img, opp, foe, sx, t):
    if opp["body"] == "slug": SL.draw(img, sx, foe.pose, foe.f); return
    wob = (0, (t // 2) % 2) if foe.pose.startswith("walk") else (1 if t % 2 else -1, 0) if foe.pose == "hit" else (0, 0)
    M.fighter(img, sx, foe.pose, foe.f, opp["head"], dims=M.FAT, bob=wob, fat=True)


def gauntlet(seed=11, max_ticks=3000):
    rng = random.Random(seed)
    frames, stats = [], []
    count = Fighter(10, 1)
    bot = CountBot(count, rng)
    world = 0
    for oi, opp in enumerate(OPPONENTS):
        foe = Fighter(count.x + 110, -1, power=opp["ai"]["power"], reach=0.9 if opp["body"] == "fat" else 1.0)
        ai = OpponentAI(foe, opp["ai"], rng)
        marks = [75, 45, 20]                    # soundbite when health drops past these
        bites = opp["bites"][:]; rng.shuffle(bites)
        sb = None; pops = []; quiet = 0; end = None; st = dict(foe=opp["name"], bites=0, right=0)
        count.hp = 100
        t = 0
        while True:
            t += 1
            if len(frames) >= max_ticks: return frames, stats
            img = np.zeros((H, W), bool)
            events = []
            if sb is None and end is None:
                bot.think(foe); ai.think(count)
                count.act(foe, events); foe.act(count, events)
                quiet += 1
                due = marks and foe.hp <= marks[0] or quiet > 150
                if due and foe.hp > 0 and count.hp > 0 and not (foe.move or foe.stun or count.move or count.stun):
                    while marks and foe.hp <= marks[0]: marks.pop(0)
                    kind, l1, l2 = bites[st["bites"] % len(bites)]
                    right_kind = COUNTERS[kind]
                    wrong = rng.sample([k for k in REPLIES if k != right_kind], 2)
                    opts = [rng.choice(REPLIES[k]) for k in [right_kind] + wrong]
                    order = [0, 1, 2]; rng.shuffle(order)
                    opts = [opts[i] for i in order]; right = order.index(0)
                    pick, at = bot.pick(right)
                    sb = dict(k=0, kind=kind, lines=(l1, l2), opts=opts, right=right, pick=pick, at=at, chosen=None)
                    st["bites"] += 1; quiet = 0
                if foe.hp <= 0 or count.hp <= 0: end = 0
            elif sb is not None:
                k = sb["k"]; foe.pose = "spin"; count.pose = "stand"
                if k == SB_SHOW + sb["at"]: sb["chosen"] = sb["pick"]
                if k == SB_SHOW + SB_PICK + SB_SAY:
                    if sb["chosen"] == sb["right"]:
                        foe.hp = max(0, foe.hp - 30); foe.stun = 6; events.append((foe, "-30")); st["right"] += 1
                    else:
                        count.hp = max(0, count.hp - 15); count.stun = 4; events.append((count, "-15"))
                    sb = None
                    if foe.hp <= 0 or count.hp <= 0: end = 0
                else: sb["k"] += 1
            else:
                end += 1
                count.act(foe, events); foe.act(count, events)
                if count.hp > 0 and end > 12: count.pose = "stand"
            cam = int(np.clip((count.x + foe.x) / 2 - 48, count.x - 60, count.x - 12))
            M.street(img, cam)
            M.fighter(img, int(count.x - cam), count.pose, 1, M.BIN, cape=True, armour=True)
            draw_foe(img, opp, foe, int(foe.x - cam), t)
            for who, s in events: pops.append([who, s, 8])
            for p in pops:
                if p[2] > 0: M.text(img, p[1], int(p[0].x - cam) - 4, 8 - (8 - p[2]) // 2); p[2] -= 1
            hud(img, count, foe, opp["tag"])
            if t < 8: M.band(img, ["", f"   ROUND {oi + 1}: {opp['name']}"])
            if sb is not None:
                k = sb["k"]
                if k < SB_SHOW:
                    M.band(img, [f"{opp['name']}: {sb['kind']}", *sb["lines"]])
                elif k < SB_SHOW + SB_PICK:
                    hi = sb["chosen"] if sb["chosen"] is not None else None
                    M.band(img, [f"{i + 1} {o}" for i, o in enumerate(sb["opts"])], hi=hi,
                           timer=1 - (k - SB_SHOW) / SB_PICK)
                else:
                    said = sb["opts"][sb["chosen"]] if sb["chosen"] is not None else "..."
                    M.band(img, ["COUNT BINFACE:", said, "  NAILED IT!" if sb["chosen"] == sb["right"] else "  OOF."])
            if end is not None and end > 6:
                M.band(img, ["", " BIN THERE, DONE THAT." if foe.hp <= 0 else "  THE COUNT IS BINNED."])
            frames.append(img)
            if end is not None and end > 30:
                if count.hp <= 0:                                           # binned: try again
                    st["lost"] = st.get("lost", 0) + 1
                    count.hp = 100; foe.hp = 100; end = None; count.x -= 10; marks = [75, 45, 20]; continue
                stats.append(st); break
        if oi == len(OPPONENTS) - 1:              # the end: the Count stands alone
            for k in range(40):
                img = np.zeros((H, W), bool); cam = int(count.x - 30); M.street(img, cam)
                M.fighter(img, 30, "spin" if k % 10 < 5 else "stand", 1, M.BIN, cape=True, armour=True)
                M.band(img, ["  THE ESTABLISHMENT", "    HAS BEEN BINNED.", ""])
                frames.append(img)
            break
        # walk on to the next one
        for k in range(24):
            if len(frames) >= max_ticks: return frames, stats
            img = np.zeros((H, W), bool)
            count.x += 2; count.pose = "walk1" if k % 4 < 2 else "walk2"
            cam = int(count.x - 30); M.street(img, cam)
            M.fighter(img, 30, count.pose, 1, M.BIN, cape=True, armour=True)
            frames.append(img)
    return frames, stats


def pool_bytes():
    n = sum(len(l) + 1 for opp in OPPONENTS for _, a, b in opp["bites"] for l in (a, b))
    n += sum(len(r) + 1 for rs in REPLIES.values() for r in rs)
    return n


if __name__ == "__main__":
    for opp in OPPONENTS:
        for kind, a, b in opp["bites"]: assert len(a) <= 24 and len(b) <= 24, (a, b)
    for rs in REPLIES.values():
        for r in rs: assert len(r) <= 22, r
    frames, stats = gauntlet()
    M.save_gif(frames, os.path.join(M.HERE, "binface-game.gif"), ms=100)
    print(f"{len(frames)} frames ({len(frames) / 10:.0f} s at 10 fps)")
    for st in stats: print(f"  {st['foe']:9s} soundbites {st['bites']}, countered {st['right']}, lost first {st.get('lost', 0)} time(s)")
    print(f"text pool: {pool_bytes()} bytes")

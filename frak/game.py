#!/usr/bin/env python3
"""Frak! (quarter scale) on the fx-7000G: playable level with Trogg's movement.

Frame: keys -> TICKS game ticks (logic.py) -> camera on Trogg -> draw the moving sprites into the
level bitmap, pushing the bytes under them onto a side stack -> copy the window straight to the
LCD -> pop the side stack to put the level back.
Bitmap (LCD bit order): $48-$4F (guards $47, $50). Side stack: $4600 up.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, HERE)
from asm import Asm, CMD, DAT
import drawkernel as D
import fconvert as C, fengine as E, logic as G, trogg as T
from mac import *

ROOT = os.path.join(HERE, "..")
CODE = 0x1800
TICKS = 2
TROGG = G.TROGG_IMGS


def build(level="room_A_1", ticks=TICKS, script=None):
    """The multi-level ROM (frakrom.py) with just this level, started directly (no menu)."""
    import frakrom as F
    labels, dst, info = F.build([level], script=script, ticks=ticks)
    return labels, dst, C.levels()[level], T.level(level), info["main"] + info["code2"], None


def model_screen(level, script, ticks=TICKS):
    """The model run frame by frame like the native game (a death pauses 50 ticks, then the
    level restarts and the rest of that frame's ticks are skipped)."""
    lv = C.levels()[level]
    lv = dict(lv, objs=[t for t in lv["objs"] if t[0] != "oTrogg" and C.kind_of(t[0]) not in ("oPickup", "oMeanie")])
    L = T.level(level); t = T.Trogg(L); pause = 0; pos = 0
    frames = 0
    while frames < len(script) // ticks:
        restarted = False
        for _ in range(ticks):
            k = script[pos] if pos < len(script) else 0; pos += 1
            t.tick(left=k & 1, right=(k >> 1) & 1, up=(k >> 2) & 1, down=(k >> 3) & 1, yoyo=(k >> 4) & 1)
            if t.dead:
                pause += 1
                if pause >= 50: t = T.Trogg(L); pause = 0; restarted = True; break
        if not restarted: frames += 1              # (the native restart skips the frame count)
    img = C.render(lv, {})
    for i, o in enumerate(t.L["objs"]):
        if not t.alive[i]: continue
        ink, mask, xo, yo = C.sprite(o["spr"])
        ox, oy = round(o["x"] / 4), round(o["y"] / 4)
        for j, row in enumerate(mask):
            for k, m in enumerate(row):
                X, Y = ox - xo + k, oy - yo + j
                if m and 0 <= X < lv["w"] and 0 <= Y < 64: img[Y][X] = ink[j][k]
    for m in t.movers:                       # balloons and daggers, in slot order, before Trogg
        if m is None: continue
        x, y = m["X"] >> 8, m["Y"] >> 8
        if not (0 <= x < 1024): continue
        ink, mask, xo, yo = C.sprite(t.L["objs"][m["obj"]]["spr"] if m["kind"] == T.MV_FLYING else
                                     "sBalloon_Beeb" if m["kind"] == T.MV_BALLOON else "sDaggerLR_Beeb")
        for j, row in enumerate(mask):
            for k, mm in enumerate(row):
                X, Y = (x >> 2) - xo + k, ((y & 0xFFFF) >> 2) - yo + j
                if mm and 0 <= X < 256 and 0 <= Y < 64: img[Y][X] = ink[j][k]
    if t.state >= T.YOYO_OUT:               # the string, a row from his hand, then the yoyo
        hx = ((t.x + (12 if t.face == 0 else -12)) & 0xFFFF) >> 2; yx = (t.yo_x & 0xFFFF) >> 2
        r = ((t.yo_y - 1) & 0xFFFF) >> 2 & 0xFF
        for X in range(min(hx, yx) & 0xFF, (max(hx, yx) & 0xFF) + 1):
            if r < 64 and X < lv["w"]: img[r][X] = 1
        ink, mask, xo, yo = C.sprite("sYoyo")
        for j, row in enumerate(mask):
            for k, mm in enumerate(row):
                X, Y = yx - xo + k, ((t.yo_y & 0xFFFF) >> 2) - yo + j
                if mm and 0 <= X < lv["w"] and 0 <= Y < 64: img[Y][X] = ink[j][k]
    qx, qy = (t.x & 0xFFFF) >> 2, (t.Y // 20) >> 2
    cx = min(max(qx - 48, 0), max(0, lv["w"] - 96))
    ti = t.image()
    ink, mask, xo, yo = C.sprite(ti["name"], ti["frame"])
    for j, row in enumerate(mask):
        for i, m in enumerate(row):
            X, Y = qx - xo + i, qy - yo + j
            if m and 0 <= X < lv["w"] and 0 <= Y < 64: img[Y][X] = ink[j][i]
    return [[img[y][cx + x] if cx + x < lv["w"] else 0 for x in range(96)] for y in range(64)], (t.x, t.Y, t.state, t.gems, t.keys_found)


def run_script(level, script, shot):
    labels, dst, lv, Lv, cs, tid = build(level, script=script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="26,27,28,29,2F,73,72")
    open("/tmp/claude-0/frak/g.txt", "w").write(f"wait 2500\npress AC\nwait {3000 + len(script) * 120}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/frak/g.txt"],
                         capture_output=True, text=True, env=env).stderr
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS"):
            for tkn in l.split()[1:]:
                k, v = tkn.split("="); rd[int(k, 16)] = int(v, 16)
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return (rd[0x26] | rd[0x27] << 8, rd[0x28] | rd[0x29] << 8, rd[0x2F], rd[0x73], rd[0x72]), cyc, cs


if __name__ == "__main__":
    import random
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    random.seed(seed); ok = True
    yo = [("room_A_4", [1] * 24 + [16] * 12 + [0] * 6), ("room_A_4", [1] * 28 + [16] * 12 + [0] * 2),
          ("room_A_4", [1] * 24 + [16] * 12 + [0] * 30), ("room_A_4", [0] * 10 + [16] * 30 + [0] * 40), ("room_A_4", [1] * 20 + [16] * 6 + [0] * 30),
          ("room_A_1", [1] * 30 + [17] * 40 + [0] * 30), ("room_D_1", [2] * 16 + [16] * 50 + [0] * 20)]
    if len(sys.argv) > 2 and sys.argv[2] == "yoyo":
        cases = yo
        for lvl in ("room_A_1", "room_A_4", "room_D_1"):
            sc = []
            while len(sc) < 300: sc += [random.choice([0, 1, 2, 4, 16, 17, 18, 0, 16])] * random.randint(2, 30)
            cases.append((lvl, sc[:300]))
    else: cases = [("room_A_1", [4] * 120), ("room_A_1", [4] * 100 + [2] * 60), ("room_A_2", [2] * 80), ("room_E_2", [0] * 20)]
    for lvl in (() if len(sys.argv) > 2 else ("room_A_1", "room_A_2", "room_B_1", "room_E_2", "room_A_3", "room_A_6", "room_A_9", "room_F_2")):
        for _ in range(2):
            sc = []
            while len(sc) < 300: sc += [random.choice([0, 1, 2, 4, 8, 6, 5, 9, 10])] * random.randint(2, 30)
            cases.append((lvl, sc[:300]))
    for lvl, sc in cases:
        pose, cyc, cs = run_script(lvl, sc, "/tmp/claude-0/frak/t.pgm")
        want, mpose = model_screen(lvl, sc)
        got = D.read_pgm("/tmp/claude-0/frak/t.pgm")
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0 and pose == mpose
        print(f"{lvl} {len(sc)} ticks: native (x,Y,state,gems,keys) {pose} model {mpose}  pixel diffs {diff}")
    print("code", cs, "all exact:", ok)

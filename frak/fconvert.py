#!/usr/bin/env python3
"""Frak! for the Casio fx-7000G: quarter-scale data from the Steam/BBC data.

Reads the steamfrak repository (rooms, objects, sprites and the BBC sprite sheets) and
makes 1-bit, quarter-scale sprites (ink + mask) and each level as a list of objects
(kind, x, y in quarter pixels). Usage: python3 convert.py [STEAMFRAK=../../steamfrak]
"""
import json, os, re, sys
from PIL import Image

S = os.environ.get("STEAMFRAK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../steamfrak"))
Q = 4                                       # quarter scale


def _js(path, name):
    t = open(os.path.join(S, path)).read()
    return json.loads(t[t.index("{", t.index(name)):t.rindex("}") + 1])


ROOMS = _js("js/data/rooms.js", "ROOM_DATA")
OBJS = _js("js/data/objects.js", "OBJECT_DATA")
SPR = _js("js/data/sprites.js", "=")


def ancestry(o):
    out = []
    while o:
        out.append(o); o = OBJS.get(o, {}).get("parent")
    return out


def kind_of(o):
    a = ancestry(o)
    for k in ("oPlatform", "oLadder", "oPickup", "oMeanie", "oTrogg", "oStaticObject"):
        if k in a: return k
    return None


# Hand-drawn quarter-scale sprites: 'x' black, '-' white, '.' transparent.
GEM = ["xxx",
       "x-x",
       ".x."]
KEY = ["....xxx",
       "xxxxx-x",
       "xx..xxx"]
SCRUBBLY = ["..xxxx..",
            "...xx...",
            "..x--x..",
            ".x----x.",
            "x-x--x-x",
            "x------x",
            "x-xxxx-x",
            "x-x--x-x",
            "x------x",
            ".xxxxxx.",
            "..x..x.."]                 # footpads
HOOTER = ["_xx_xx_",           # (your design: '_' cells reachable from outside are transparent,
          "x_xxx_x",           #  enclosed ones white)
          "_xx_xx_",
          "xx___xx",
          "xxxxxxx",
          "_x___x_",
          "xxx_xxx"]
POGLET = ["..xxx..",           # hook
          ".xx....",
          ".x_xxx.",           # head
          "x_____x",
          "x_x_x_x",           # eyes
          ".x___x.",
          ".x___x.",
          "x_xxx_x",           # mouth
          "xxxxxxx"]
BALLOON = ["_x_",
           "x_x",
           "_x_"]
DAGGER = [".xx",               # hilt top right, blade down to the left
          ".x.",
          "x.."]
CHAIN_TILE = [".x.",          # one link: the joins narrow, the holes white
              "x-x",
              "x-x"]
GIRDER_TILE = ["xxx",
               "-x-",
               "xxx"]


def hand(rows, xo, yo):
    ink = [[1 if c == "x" else 0 for c in r] for r in rows]
    mask = [[0 if c == "." else 1 for c in r] for r in rows]
    return ink, mask, xo, yo


def enclosed(rows):
    """'_' cells not reachable (4-way) from the edge become white '-', the rest transparent '.'."""
    h, w = len(rows), len(rows[0]); out = [list(r) for r in rows]; seen = set()
    todo = [(y, x) for y in range(h) for x in range(w) if (y in (0, h - 1) or x in (0, w - 1)) and rows[y][x] == "_"]
    while todo:
        y, x = todo.pop()
        if (y, x) in seen: continue
        seen.add((y, x))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and rows[ny][nx] == "_": todo.append((ny, nx))
    for y in range(h):
        for x in range(w):
            if rows[y][x] == "_": out[y][x] = "." if (y, x) in seen else "-"
    return ["".join(r) for r in out]


def override(name):
    if name == "sGem_Beeb": return hand(GEM, 1, 2)                     # (bottom row on the gem's y)
    if name == "sKey_Beeb": return hand(KEY, 3, 2)
    if name == "sScrubbly_Beeb": return hand(SCRUBBLY, 4, 10)
    if name == "sHooter_Beeb": return hand(enclosed(HOOTER), 3, 6)
    if name == "sPoglet_Beeb": return hand(enclosed(POGLET), 3, 9)
    if name == "sBalloon_Beeb": return hand(enclosed(BALLOON), 1, 2)
    if name == "sDaggerLR_Beeb": return hand(DAGGER, 0, 0)
    if name == "sYoyo": return hand(["xx", "xx"], 1, 1)
    if name == "sSpring_Beeb": return hand(["x.x", ".x.", "x.x"], 1, 0)      # a bouncy platform's spring
    m = re.fullmatch(r"sChain(\d)_Beeb", name)
    if m:
        h = round(SPR[name]["h"] / Q)
        return hand([CHAIN_TILE[r % 3] for r in range(h)], 1, 0)
    m = re.fullmatch(r"sGirder(\d)_Beeb", name)
    if m:
        w = round(SPR[name]["w"] / Q)
        return hand([(t * (w // 3 + 1))[:w] for t in GIRDER_TILE], 0, 0)
    return None


def sprite(name, frame=0):
    """Quarter-scale (ink, mask, xo, yo) of a BBC sprite frame. ink: 1 = black pixel."""
    ov = override(name)
    if ov: return ov
    d = SPR[name]; w, h = d["w"], d["h"]
    im = Image.open(os.path.join(S, "assets/sprites", name + ".png")).convert("RGBA")
    im = im.crop((frame * w, 0, frame * w + w, h)) if im.width >= (frame + 1) * w else im.crop((0, 0, w, h))
    W, H = max(1, round(w / Q)), max(1, round(h / Q))
    ink = [[0] * W for _ in range(H)]; mask = [[0] * W for _ in range(H)]
    for j in range(H):
        for i in range(W):
            px = [im.getpixel((x, y)) for y in range(j * Q, min(h, j * Q + Q)) for x in range(i * Q, min(w, i * Q + Q))]
            op = [p for p in px if p[3] > 100]
            if len(op) * 3 < len(px): continue
            mask[j][i] = 1
            dark = sum(1 for p in op if (p[0] + p[1] + p[2]) < 200)
            # thin sprites (ropes, chains: 1-2 columns at this scale) keep any outline pixel,
            # or their twisting outline breaks up into dots on the white background
            ink[j][i] = 1 if (dark and W <= 2) or dark * 2 >= len(op) else 0
    return ink, mask, round(d.get("xo", 0) / Q), round(d.get("yo", 0) / Q)


OBJS["oSpring"] = {"parent": "oStaticObject", "sprite": "sSpring_Beeb", "visible": True, "props": {}}


def springs(name):
    import trogg as T, convert as BC
    return [d for d in BC.build_level(T.level_data(), name)["draw"] if d[5] == "spring"]


def levels():
    out = {}
    for name, R in ROOMS.items():
        if not name.startswith("room_"): continue
        objs = []
        for ins in R["inst"]:
            o, x, y = ins[0], ins[1], ins[2]
            k = kind_of(o)
            if k is None: continue
            objs.append((o, round(x / Q), round(y / Q), ins[3] if len(ins) > 3 else {}))
        # the spring under each bouncy platform that stays put (the BBC converter places them)
        for d in springs(name): objs.append(("oSpring", round(d[3] / Q), round(d[4] / Q), {}))
        out[name] = dict(w=round(R["w"] / Q), h=round(R["h"] / Q), objs=objs)
    return out


def render(lv, sprites):
    """Whole level as a 1-bit image (list of rows, 1 = black)."""
    W, H = lv["w"], lv["h"]
    img = [[0] * W for _ in range(H)]
    order = {"oLadder": 0, "oPlatform": 1, "oStaticObject": 1, "oPickup": 2, "oMeanie": 3, "oTrogg": 4}
    for o, x, y, _ in sorted(lv["objs"], key=lambda t: order[kind_of(t[0])]):
        sname = OBJS[o]["sprite"] if o != "oTrogg" else "sTrogg_sr_Beeb"
        if sname not in sprites: sprites[sname] = sprite(sname)
        ink, mask, xo, yo = sprites[sname]
        for j, row in enumerate(mask):
            for i, m in enumerate(row):
                X, Y = x - xo + i, y - yo + j
                if m and 0 <= X < W and 0 <= Y < H: img[Y][X] = ink[j][i]
    return img


if __name__ == "__main__":
    lv = levels(); sprites = {}
    sizes = {n: 3 * len(v["objs"]) for n, v in lv.items()}
    print(f"{len(lv)} levels, {sum(sizes.values())} bytes as 3-byte objects "
          f"(avg {sum(sizes.values())/len(lv):.0f}, max {max(sizes.values())})")
    names = sys.argv[1:] or ["room_A_1", "room_A_2", "room_B_1", "room_C_1"]
    rows = []
    for n in names:
        img = render(lv[n], sprites)
        im = Image.new("L", (lv[n]["w"], lv[n]["h"])); im.putdata([30 if v else 220 for r in img for v in r])
        rows.append(im)
    sheet = Image.new("L", (max(r.width for r in rows) * 3, sum(r.height * 3 + 6 for r in rows)), 255)
    y = 0
    for r in rows:
        sheet.paste(r.resize((r.width * 3, r.height * 3), Image.NEAREST), (0, y)); y += r.height * 3 + 6
    sheet.save("/tmp/claude-0/frak/levels.png")
    print("sprites used:", len(sprites), "bytes as ink+mask columns:",
          sum(2 * len(s[0][0]) * ((len(s[0]) + 7) // 8) for s in sprites.values()))

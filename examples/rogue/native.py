"""Delve on the fx-7000G: game.py compiled by bcc.py to minibox VM code, run by minibox's native VM.

RAM is the real machine's 2 KB ($4000-$47FF; the 8 KB aperture holds four copies of it): the VM's
variables and stack, the screen grid, the 40 x 16 map (bit 7: seen), monsters, items, the pack,
rooms and the message queue all fit below $4600, leaving the top for the CPU stack. The program and
its tables live in ROM at $0000-$3FFF; minibox's interpreter and font sit at $A220 and $B200.

    python3 examples/rogue/native.py          # compile, check the Python VM against the model, build the ROM,
                                              # check the calculator's screens, and record delve-native.gif
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "minibox"), os.path.join(HERE, os.pardir, "eliza"),
                os.path.join(ROOT, "tools")]
import model as M
import bcc
from vm import VM, OPS

CODE = 0x0010                        # the VM program, then its tables
SEED = 0x2B67
# RAM: everything below $4600
VARS, STACK = 0x4000, 0x4080
GRID, KP = 0x4100, 0x41F0
MAPA = 0x4200                        # 640 bytes
RAM = {}
_at = 0x4480
for name, n in [("MK", 8), ("MX", 8), ("MY", 8), ("MH", 8), ("ME", 8), ("MA", 8),
                ("IC", 16), ("IS", 16), ("IX", 16), ("IY", 16), ("IN", 16),
                ("VC", 8), ("VS", 8), ("VN", 8), ("VU", 8), ("RX", 6), ("RY", 6), ("RW", 6), ("RH", 6),
                ("EA", 7), ("EB", 7), ("COMP", 6), ("ORD", 6), ("PCOL", 4), ("SLAB", 4), ("KNOWNP", 4), ("KNOWNS", 4),
                ("LB", 24), ("MSGQ", 96)]:
    RAM[name] = _at; _at += n
RAMTOP = _at
assert RAMTOP <= 0x4600, hex(RAMTOP)
RAM["GRID"] = GRID

WORDS = ["rs", "gold", "nut", "wt"]
GLOBALS = "hp maxhp xl xp ac dlvl wb regen px py dead won nm ll sx sy".split()

GLYPHS = " abcdefghijklmnopqrstuvwxyz0123456789/|$~*:=()#+<\"@[]%&;-.,'!?>_"


def gly():
    out = bytearray(4 * GLYPHS.index("?") for _ in range(256))
    for g, ch in enumerate(GLYPHS): out[ord(ch)] = 4 * g
    return bytes(out)


# ---------------------------------------------------------------- strings and tables
class Strings:
    def __init__(self): self.ids = {}; self.list = [""]
    def __call__(self, s):
        if s not in self.ids: self.ids[s] = len(self.list); self.list.append(s)
        return self.ids[s]


def tables():
    S = Strings(); consts = {"SEED": SEED}
    named = {"S_FOODR": "food ration", "S_FOODRS": " food rations", "S_POTOF": "potion of ", "S_POTION": " potion",
             "S_SCROF": "scroll of ", "S_SCRLAB": "scroll labeled ", "S_REACH": "you reach level ",
             "S_NOSTAIRS": "there are no stairs here.", "S_DIAG": "doors block diagonals.", "S_STAIRS": "there are stairs here.",
             "S_GOLDP": " gold pieces.", "S_ORB": "the orb is yours!", "S_YOUHAVE": "you have ", "S_FULL": "your pack is full.",
             "S_DASH": " - ", "S_YOUKILL": "you kill the ", "S_YOUHIT": "you hit the ", "S_YOUMISS": "you miss the ",
             "S_WELXP": "welcome to xp level ", "S_DIE": "you die...", "S_FOOD": "this food is delicious!",
             "S_WIELD": "you wield the ", "S_WEAR": "you wear the ", "S_BETTER": "you feel better.",
             "S_MUCHBETTER": "you feel much better.", "S_ROTTEN": "yecch! it tastes rotten.", "S_POTIONC": "potion",
             "S_PERCEPT": "you feel perceptive.", "S_JUMPY": "you feel jumpy.", "S_MAPF": "a map forms in your mind.",
             "S_GLOWS": "your weapon glows blue.", "S_LIGHT": "the room lights up.", "S_HUNGRY": "you are getting hungry.",
             "S_FAINT": "you faint from hunger.", "S_HUNGERC": "hunger", "S_THE": "the ", "S_HITS": " hits!",
             "S_MISSES": " misses.", "S_MORE": "--more--", "S_HUN": " hun", "S_WHAT": "what do you want to use?",
             "S_INUSE": " (in use)", "S_PICK": "1-8, or another key", "S_SP3": "   ", "S_GOLDXP": " gold, xp level ",
             "S_WELCOME": "welcome to delve!"}
    for k, v in named.items(): consts[k] = S(v)
    rom = {}
    def tab(name, vals, n=None):
        vals = list(vals); rom[name] = bytes((v & 0xFF) for v in vals + [0] * ((n or len(vals)) - len(vals)))
    tab("MUL24", [24 * i for i in range(10)])
    dxt, dyt = [1] * 58, [1] * 58
    for k, (dx, dy) in M.DIRS.items(): dxt[ord(k)] = dx + 1; dyt[ord(k)] = dy + 1
    tab("DXT", dxt); tab("DYT", dyt)
    tab("GX13", [0, 13, 26]); tab("GY8", [0, 8])
    tab("EDGEA", [a for a, b in M.EDGES]); tab("EDGEB", [b for a, b in M.EDGES])
    tab("NKINDS", [0] + [sum(1 for k in M.MONSTERS[:-1] if k[2] <= d) for d in range(1, 6)])
    ks = M.MONSTERS
    tab("MHD", [k[3] for k in ks]); tab("MHIT", [k[4] for k in ks]); tab("MHIT2", [10 + k[4] // 2 for k in ks])
    tab("MDMG", [k[5] for k in ks]); tab("MSPD", [k[6] for k in ks]); tab("MXP", [k[7] for k in ks])
    tab("MNAME", [S(k[0]) for k in ks]); tab("MGLY", [ord(k[1]) for k in ks])
    tab("WNAME", [S(w[0]) for w in M.WEAPONS]); tab("ANAME", [S(a[0]) for a in M.ARMOURS])
    tab("PNAME", [S(x) for x in M.POTIONS]); tab("SNAME", [S(x) for x in M.SCROLLS])
    tab("COLOUR", [S(x) for x in M.COLOURS]); tab("LABEL", [S(x) for x in M.LABELS])
    tab("WDIE", [w[1] for w in M.WEAPONS]); tab("ADEF", [10 - a[1] for a in M.ARMOURS])
    tab("XPNEED", [0] + M.XPNEED + [255])
    tab("REGEN", [0] + [20 - min(10, x) for x in range(1, 9)])
    tab("SCREENS", [S(r) if r else 0 for r in M.TOMB] + [S(r) if r else 0 for r in M.WIN])
    tab("ROWLO", [(MAPA + 40 * y) & 0xFF for y in range(16)]); tab("ROWHI", [(MAPA + 40 * y) >> 8 for y in range(16)])
    rom["GLY"] = gly()
    return S, consts, rom


def build():
    """-> the program image (bytes at CODE), the compiler, and the table addresses."""
    S, consts, rom = tables()
    src = open(os.path.join(HERE, "game.py")).read()
    # lay the tables after the code: compile once to size the code, then again with the addresses
    for _ in range(2):
        addr = getattr(build, "_addr", None) or {k: 0 for k in list(rom) + ["STRLO", "STRHI"]}
        c = bcc.Compiler(src, CODE, consts, RAM, words=WORDS, globals_=GLOBALS,
                         rom=addr, map2d={"MAP": (addr["ROWLO"], addr["ROWHI"]), "STR": (addr["STRLO"], addr["STRHI"])})
        p = c.compile("main"); code = p.assemble()
        at = CODE + len(code); new = {}; blob = bytearray()
        for k in ["GLY"] + [k for k in rom if k != "GLY"]:
            if k == "GLY":                       # page-aligned not needed, but keep it tidy
                pad = (-(at + len(blob))) & 0xFF; blob += bytes(pad)
            new[k] = at + len(blob); blob += rom[k]
        sl, sh, sblob = [], [], bytearray()
        sbase = at + len(blob) + 2 * len(S.list)
        for s in S.list:
            a = sbase + len(sblob); sl.append(a & 0xFF); sh.append(a >> 8); sblob += s.encode() + b"\0"
        new["STRLO"] = at + len(blob); blob += bytes(sl); new["STRHI"] = at + len(blob); blob += bytes(sh)
        blob += sblob
        build._addr = new
    image = code + bytes(blob)
    assert CODE + len(image) <= 0x4000, hex(len(image))
    return image, c, new, len(code)


# ---------------------------------------------------------------- the Python VM, with a memory-backed screen
class MemTerm:
    """minibox's terminal on the GRID bytes (glyph offsets), as the native code keeps it."""
    def __init__(self, mem): self.m = mem; self.r = self.c = 0
    def clear(self):
        self.m[GRID:GRID + 240] = bytes(240); self.r = self.c = 0
    def put(self, ch):
        if ch == "\n": self.c = 0; self.r += 1; return
        if self.c == 24: self.c = 0; self.r += 1
        self.m[GRID + 24 * self.r + self.c] = gly()[ord(ch)]; self.c += 1
    def bs(self): pass
    def save(self): pass
    def restore(self): pass
    def rows(self):
        return ["".join(GLYPHS[self.m[GRID + 24 * r + c] // 4] for c in range(24)) for r in range(10)]


KEYCODE = {M.K_EXE: 13, M.K_AC: 12}


def vm_screens(keys):
    image, c, addr, n = build()
    mem = bytearray(65536); mem[CODE:CODE + len(image)] = image
    t = MemTerm(mem); shots = []
    def feed():
        for k in keys:
            shots.append(t.rows()); yield KEYCODE.get(k, ord(k))
        shots.append(t.rows())
    vm = VM(mem, CODE, VARS, STACK, t, feed())
    vm.run(10 ** 9)
    return shots, vm


def check_vm(nkeys=3000):
    keys, want = M.bot_keys(nkeys, games=99)
    got, vm = vm_screens(keys)
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            print(f"screen {i} (after {keys[max(0, i - 1)]!r}) differs:")
            for a, b in zip(g, w): print(f"  {a!r}  {b!r}{'   <--' if a != b else ''}")
            return False
    print(f"all {len(want)} screens match the model ({len(keys)} keys, {vm.steps} VM steps)")
    return True


if __name__ == "__main__":
    image, c, addr, n = build()
    print(f"code {n} bytes, with tables and strings {len(image)}; {c.nvars} variables")
    check_vm(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)

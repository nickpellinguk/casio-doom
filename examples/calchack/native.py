"""CalcHack on the fx-7000G: game.py compiled by bcc.py to minibox VM code, run by minibox's native VM.

RAM is the real machine's 2 KB ($4000-$47FF; the 8 KB aperture holds four copies of it): the VM's
variables and stack, the screen grid, the 40 x 16 map (bit 7: seen), monsters, items, the pack,
rooms and the message queue all fit below $4600, leaving the top for the CPU stack. The program and
its tables live in ROM at $0000-$3FFF; minibox's interpreter and font sit at $A220 and $B200.

    python3 examples/calchack/native.py          # compile, check the Python VM against the model, build the ROM,
                                              # check the calculator's screens, and record calchack-native.gif
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "minibox"), os.path.join(HERE, os.pardir, "eliza"),
                os.path.join(ROOT, "tools")]
import model as M
import bcc
import vm as VMOD
from vm import VM, OPS

EXTRA = {"BELOW": "vv", "DRAWMAP": "vv", "HLINE": "vvvv", "COPYROW": "vvv",     # native instructions for CalcHack
         "ROOMOF": "vvv", "MAPGET": "vvv", "MAPSET": "vvv", "LSN": "vv", "SHOW": ""}
for _k, _o in enumerate(EXTRA): VMOD.OPC[_o] = len(OPS) + 1 + _k; VMOD.SHAPE[_o] = EXTRA[_o]
EXTRA = list(EXTRA)
NATIVES = {"below": ("BELOW", True), "drawmap": ("DRAWMAP", False), "hline": ("HLINE", False), "copyrow": ("COPYROW", False),
           "roomof": ("ROOMOF", True), "lsn": ("LSN", False), "show": ("SHOW", False)}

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
                ("SD", 5), ("LB", 24), ("MSGQ", 96)]:
    RAM[name] = _at; _at += n
RAMTOP = _at
assert RAMTOP <= 0x4600, hex(RAMTOP)
RAM["GRID"] = GRID

WORDS = ["rs", "gold", "nut", "wt", "acc", "wc"]
GLOBALS = "hp maxhp xl xp ac dlvl wb regen px py dead won nm ll sx sy seenroom".split()
TEXTP = 0x4500                       # LB and MSGQ share this page: COPYROW's source is TEXTP + an offset
assert RAM["LB"] >> 8 == RAM["MSGQ"] >> 8 == (RAM["MSGQ"] + 95) >> 8 == TEXTP >> 8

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
    S = Strings(); consts = {"SEED": SEED, "LBOFF": RAM["LB"] - TEXTP, "MSGOFF": RAM["MSGQ"] - TEXTP}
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
             "S_WELCOME": "welcome to calchack!", "S_SEED": "  seed: ", "S_BUILD": "   building level..."}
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
    tab("SCREENS", [S(r) if r else 0 for r in M.TOMB + M.WIN + M.SEEDROWS])
    tab("LIM", [6, 5, 5, 3, 5])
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
                         rom=addr, map2d={"MAP": (addr["ROWLO"], addr["ROWHI"]), "STR": (addr["STRLO"], addr["STRHI"])},
                         natives=NATIVES, mapops={"MAP": ("MAPGET", "MAPSET")})
        p = c.compile("main"); code = p.assemble()
        at = CODE + len(code); new = {}; blob = bytearray()
        PAGED = ["GLY", "ROWLO", "ROWHI"]         # read natively with an index register's low byte
        for k in PAGED + [k for k in rom if k not in PAGED]:
            if k in PAGED: blob += bytes((-(at + len(blob))) & 0xFF)
            new[k] = at + len(blob); blob += rom[k]
        sl, sh, sblob = [], [], bytearray()
        for s in S.list:
            sl.append(len(sblob)); sblob += s.encode() + b"\0"
        blob += bytes((-(at + len(blob))) & 0xFF)
        new["STRLO"] = at + len(blob); blob += bytes(256)
        new["STRHI"] = at + len(blob); blob += bytes(256)
        sbase = at + len(blob)
        for i, o in enumerate(sl):
            a = sbase + o; blob[new["STRLO"] - at + i] = a & 0xFF; blob[new["STRHI"] - at + i] = a >> 8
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


class RVM(VM):
    """vm.py's VM plus CalcHack's native instructions."""
    def __init__(self, *a, rs=0, addr=None, **k):
        super().__init__(*a, **k); self.rs = rs; self.addr = addr

    def run(self, max_steps=10 ** 9):
        m = self.m
        while self.steps < max_steps:
            o = m[self.pc]
            if o <= len(OPS):
                r = super().run(self.steps + 1)
                if r == "keys": return r
                continue
            self.steps += 1
            name = EXTRA[o - len(OPS) - 1]; n = len(VMOD.SHAPE[name])
            a, b, c3, d = (list(m[self.pc + 1:self.pc + 1 + n]) + [0, 0, 0, 0])[:4]; self.pc += 1 + n
            g = self.addr["GLY"]
            if name == "HLINE":
                y, x, k, ch = self.v(a), self.v(b), self.v(c3), self.v(d)
                for i in range(k): m[MAPA + 40 * y + x + i] = ch
                continue
            if name == "ROOMOF":
                x, y = self.v(b), self.v(c3); r = 255
                for i in range(6):
                    rx, ry, rw, rh = (m[RAM[k] + i] for k in ("RX", "RY", "RW", "RH"))
                    if x + 1 >= rx and x <= rx + rw and y + 1 >= ry and y <= ry + rh: r = i; break
                self.setv(a, r); continue
            if name == "SHOW": continue                  # the LCD shows the screen now; nothing to model
            if name == "MAPGET": self.setv(a, m[MAPA + 40 * self.v(b) + self.v(c3)]); continue
            if name == "MAPSET": m[MAPA + 40 * self.v(a) + self.v(b)] = self.v(c3); continue
            if name == "LSN":
                sid, ll = self.v(a), self.v(b)
                p = m[self.addr["STRLO"] + sid] | m[self.addr["STRHI"] + sid] << 8
                while m[p] and ll < 24: m[RAM["LB"] + ll] = m[p]; p += 1; ll += 1
                self.setv(b, ll); continue
            if name == "COPYROW":
                r, off, k = self.v(a), self.v(b), self.v(c3)
                for i in range(24): m[GRID + 24 * r + i] = m[g + m[TEXTP + off + i]] if i < k else 0
                self.t.r, self.t.c = 0, 24
                continue
            if name == "BELOW":
                s = self.v(self.rs) | self.v(self.rs + 1) << 8
                s = (s * 5 + 0x3619) & 0xFFFF; self.setv(self.rs, s); self.setv(self.rs + 1, s >> 8)
                r, n = s >> 8, self.v(b)
                while r >= n: r -= n
                self.setv(a, r)
            else:
                ox, oy = self.v(a), self.v(b)
                for vy in range(8):
                    for vx in range(24):
                        c = m[MAPA + 40 * (oy + vy) + ox + vx]
                        m[GRID + 24 + 24 * vy + vx] = m[g + (c & 0x7F)] if c & 0x80 else 0
        return "steps"


KEYCODE = {M.K_EXE: 13, M.K_AC: 12}


def vm_screens(keys):
    image, c, addr, n = build()
    mem = bytearray(65536); mem[CODE:CODE + len(image)] = image
    t = MemTerm(mem); shots = []
    def feed():
        for k in keys:
            shots.append(t.rows()); yield KEYCODE.get(k, ord(k))
        shots.append(t.rows())
    vm = RVM(mem, CODE, VARS, STACK, t, feed(), rs=c.vars["rs"], addr=addr)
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


# ---------------------------------------------------------------- the ROM, on minibox's native VM
def native_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("minibox_native", os.path.join(HERE, os.pardir, "minibox", "native.py"))
    MN = importlib.util.module_from_spec(spec); spec.loader.exec_module(MN)
    image = build()[0]

    class Prog:                                   # stands in for minibox's prog module
        pass
    P = Prog(); P.VARS, P.STACK, P.CODE = VARS, STACK, CODE
    P.build = lambda: type("Img", (), {"assemble": staticmethod(lambda: image)})
    MN.P = P; MN.GRID, MN.KP, MN.SAVEG = GRID, KP, GRID
    MN.NCODE = 0xA240                             # past the longer jump tables (JHI at $A200 + opcodes)
    _, c, addr, _ = build(); rs = c.vars["rs"]
    base_ops, term = MN.OPS, MN.emit_term

    def emit_term(a):
        term(a); emit_extra(a, MN, addr, rs)
        MN.OPS = base_ops + EXTRA                 # so the jump tables cover the new opcodes
    MN.emit_term = emit_term
    MN.KEYCH = {d: d for d in "0123456789"}
    MN.SHIFTED = {}
    MN.CTRL = {"EXE": 13, "AC": 12}
    return MN


def emit_extra(a, MN, addr, rs):
    rv, wv, nxt = MN.rv, MN.wv, MN.nxt
    # rnd: rs = 5 rs + $3619; bank 1 $45 <- the high byte. Clobbers bank 0 $12-$17, bank 1 $44, $45.
    a.label("x_rnd")
    a.ld0(0x12, rs); rv(a, 0x44, 0x12); a.ld0(0x13, rs + 1); rv(a, 0x45, 0x13)
    a.movrr0(0x16, 0x44); a.movrr0(0x17, 0x45)
    for k in range(2):
        a.movrr0(0x14, 0x44); a.movrr0(0x15, 0x45); a.addrr(0x44, 0x14); a.jmp(f"x_r{k}", cc="C", neg=True)
        a.sb(0x45, 0xFF); a.label(f"x_r{k}"); a.addrr(0x45, 0x15)
    a.addrr(0x44, 0x16); a.jmp("x_r2", cc="C", neg=True); a.sb(0x45, 0xFF); a.label("x_r2"); a.addrr(0x45, 0x17)
    a.sb(0x44, 0x100 - 0x19); a.jmp("x_r3", cc="C"); a.sb(0x45, 0xFF); a.label("x_r3"); a.sb(0x45, 0x100 - 0x36)
    wv(a, 0x44, 0x12); wv(a, 0x45, 0x13); a.rtn()

    a.label("op_BELOW")                           # BELOW dst, n
    a.ldm(0x10, 0x11, ireg=1, bank1=False); a.cal("x_rnd")
    rv(a, 0x46, 0x11); a.movrr0(0x16, 0x46)
    a.label("x_bl"); a.subrr(0x45, 0x16); a.jmp("x_bl", cc="C", neg=True); a.addrr(0x45, 0x16)
    wv(a, 0x45, 0x10); nxt(a)

    a.label("op_DRAWMAP")                         # DRAWMAP ox, oy: the 24 x 8 window of the map onto rows 1-8
    a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x44, 0x10); rv(a, 0x45, 0x11)
    a.movrr(0x46, 0x39); a.movrr0(0x16, 0x79)                       # keep the VM's pc (I1)
    a.ld(0x78, addr["ROWLO"] >> 8); a.movrr0(0x38, 0x45); a.ldm(0x40, 0x40, ireg=0)
    a.ld(0x78, addr["ROWHI"] >> 8); a.movrr0(0x38, 0x45); a.ldm(0x41, 0x41, ireg=0)
    a.movrr0(0x14, 0x44); a.addrr(0x40, 0x14); a.jmp("x_d0", cc="C", neg=True); a.sb(0x41, 0xFF); a.label("x_d0")
    a.movrr0(0x38, 0x40); a.movrr0(0x14, 0x41); a.movrr(0x78, 0x14)  # I0: the map
    a.ldw(2, GRID + 23); a.ldw(1, addr["GLY"])                       # I2: the screen (pre-increment); I1: glyphs
    a.ld(0x42, 8)
    a.label("x_dr"); a.ld(0x43, 24)
    a.label("x_dc"); a.ldm(0x44, 0x44, ireg=0)
    a.bit_i(0x44, 0x80); a.jmp("x_du", cc="NZ")
    a.an(0x44, 0x7F); a.movrr0(0x14, 0x44); a.ld_ro(0x45, 0x14, 1); a.st_inc(0x45, 2); a.jmp("x_dn")
    a.label("x_du"); a.ld(0x45, 0); a.st_inc(0x45, 2)
    a.label("x_dn"); a.sb(0x43, 1); a.jmp("x_dc", cc="NZ")
    a.adw(0, 16); a.sb(0x42, 1); a.jmp("x_dr", cc="NZ")
    a.movrr0(0x39, 0x46); a.movrr(0x79, 0x16); a.ldw(2, VARS); nxt(a)

    a.label("op_HLINE")                           # HLINE y, x, n, c: n map squares from (x, y) set to c
    a.ldm(0x10, 0x13, ireg=1, bank1=False)
    rv(a, 0x44, 0x10); rv(a, 0x45, 0x11); rv(a, 0x46, 0x12); rv(a, 0x47, 0x13)
    a.ld(0x78, addr["ROWLO"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x40, 0x40, ireg=0)
    a.ld(0x78, addr["ROWHI"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x41, 0x41, ireg=0)
    a.movrr0(0x14, 0x45); a.addrr(0x40, 0x14); a.jmp("x_h0", cc="C", neg=True); a.sb(0x41, 0xFF); a.label("x_h0")
    a.movrr0(0x38, 0x40); a.movrr0(0x14, 0x41); a.movrr(0x78, 0x14); a.sbw(0, 1)
    a.sb(0x46, 0); a.jmp("x_h2", cc="NZ", neg=True)
    a.label("x_h1"); a.st_inc(0x47, 0); a.sb(0x46, 1); a.jmp("x_h1", cc="NZ")
    a.label("x_h2"); nxt(a)

    a.label("op_SHOW")                            # SHOW: the screen onto the LCD now, without waiting for a key
    a.cal("t_render"); a.ldw(2, VARS); nxt(a)

    a.label("op_COPYROW")                         # COPYROW r, off, n: TEXTP + off, n characters then blanks, onto row r
    a.ldm(0x10, 0x12, ireg=1, bank1=False); rv(a, 0x44, 0x10); rv(a, 0x45, 0x11); rv(a, 0x46, 0x12)
    a.movrr(0x47, 0x39); a.movrr0(0x16, 0x79)
    a.ld(0x78, TEXTP >> 8); a.movrr0(0x38, 0x45)
    a.ld(0x40, GRID & 0xFF); a.sb(0x44, 0); a.jmp("x_c1", cc="NZ", neg=True)
    a.label("x_c0"); a.sb(0x40, 0x100 - 24); a.sb(0x44, 1); a.jmp("x_c0", cc="NZ")
    a.label("x_c1"); a.ld(0x7A, GRID >> 8); a.movrr0(0x3A, 0x40); a.ldw(1, addr["GLY"]); a.ld(0x41, 24)
    a.label("x_c2"); a.sb(0x46, 0); a.jmp("x_c3", cc="NZ", neg=True)
    a.ldm(0x42, 0x42, ireg=0); a.movrr0(0x14, 0x42); a.ld_ro(0x43, 0x14, 1); a.movrr0(0x15, 0x43); a.sb(0x46, 1); a.jmp("x_c4")
    a.label("x_c3"); a.ld0(0x15, 0)
    a.label("x_c4"); a.st_io(0x15, 2, 0); a.adw(2, 1); a.sb(0x41, 1); a.jmp("x_c2", cc="NZ")
    a.movrr0(0x39, 0x47); a.movrr(0x79, 0x16); a.ldw(2, VARS); a.ld0(MN.CC, 24); a.ld0(MN.RB, 0); nxt(a)

    def map_ptr(tag):                             # I0 <- MAP + 40 y + x; y, x in bank 1 $44, $45
        a.ld(0x78, addr["ROWLO"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x40, 0x40, ireg=0)
        a.ld(0x78, addr["ROWHI"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x41, 0x41, ireg=0)
        a.movrr0(0x14, 0x45); a.addrr(0x40, 0x14); a.jmp(tag, cc="C", neg=True); a.sb(0x41, 0xFF); a.label(tag)
        a.movrr0(0x38, 0x40); a.movrr0(0x14, 0x41); a.movrr(0x78, 0x14)

    a.label("op_MAPGET")                          # MAPGET dst, y, x
    a.ldm(0x10, 0x12, ireg=1, bank1=False); rv(a, 0x44, 0x11); rv(a, 0x45, 0x12); map_ptr("x_mg")
    a.ldm(0x46, 0x46, ireg=0); wv(a, 0x46, 0x10); nxt(a)
    a.label("op_MAPSET")                          # MAPSET y, x, v
    a.ldm(0x10, 0x12, ireg=1, bank1=False); rv(a, 0x44, 0x10); rv(a, 0x45, 0x11); rv(a, 0x47, 0x12); map_ptr("x_ms")
    a.movrr0(0x14, 0x47); a.st_io(0x14, 0, 0); nxt(a)

    a.label("op_ROOMOF")                          # ROOMOF dst, x, y
    for k in ("RX", "RY", "RW", "RH"): assert RAM[k] >> 8 == RAM["RX"] >> 8 and (RAM[k] & 0xFF) + 6 < 256
    a.ldm(0x10, 0x12, ireg=1, bank1=False); rv(a, 0x44, 0x11); rv(a, 0x45, 0x12)
    a.movrr0(0x11, 0x44); a.movrr0(0x12, 0x45)
    a.ld(0x78, RAM["RX"] >> 8); a.ld0(0x38, 0)
    a.label("x_ro")
    for r, k in zip((0x14, 0x15, 0x16, 0x17), ("RX", "RY", "RW", "RH")): a.ld_io(r, 0, RAM[k] & 0xFF)
    a.movrr(0x40, 0x11); a.sb(0x40, 0xFF); a.subrr(0x40, 0x14); a.jmp("x_rf", cc="C")
    a.movrr(0x41, 0x14); a.addrr(0x41, 0x16); a.subrr(0x41, 0x11); a.jmp("x_rf", cc="C")
    a.movrr(0x40, 0x12); a.sb(0x40, 0xFF); a.subrr(0x40, 0x15); a.jmp("x_rf", cc="C")
    a.movrr(0x41, 0x15); a.addrr(0x41, 0x17); a.subrr(0x41, 0x12); a.jmp("x_rf", cc="C")
    a.movrr(0x40, 0x38); a.jmp("x_rd")
    a.label("x_rf"); a.ad(0x38, 1); a.movrr(0x40, 0x38); a.sb(0x40, 6); a.jmp("x_ro", cc="NZ"); a.ld(0x40, 255)
    a.label("x_rd"); wv(a, 0x40, 0x10); nxt(a)

    a.label("op_LSN")                             # LSN id, ll: string id appended to LB at ll (to 24); ll updated
    a.ldm(0x10, 0x11, ireg=1, bank1=False); rv(a, 0x44, 0x10); rv(a, 0x45, 0x11)
    a.ld(0x78, addr["STRLO"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x40, 0x40, ireg=0)
    a.ld(0x78, addr["STRHI"] >> 8); a.movrr0(0x38, 0x44); a.ldm(0x41, 0x41, ireg=0)
    a.movrr0(0x38, 0x40); a.movrr0(0x14, 0x41); a.movrr(0x78, 0x14)
    a.movrr(0x46, 0x39); a.movrr0(0x16, 0x79)
    a.ld(0x79, TEXTP >> 8); a.movrr0(0x15, 0x45); a.ld(0x42, RAM["LB"] & 0xFF); a.addrr(0x42, 0x15); a.movrr0(0x39, 0x42)
    a.ld(0x43, 24); a.subrr(0x43, 0x15)
    a.label("x_l1"); a.ldm(0x17, 0x17, ireg=0, bank1=False); a.an0(0x17, 0xFF); a.jmp("x_l2", cc="NZ", neg=True)
    a.sb(0x43, 0); a.jmp("x_l2", cc="NZ", neg=True)
    a.st_io(0x17, 1, 0); a.adw(1, 1); a.sb(0x45, 0xFF); a.sb(0x43, 1); a.jmp("x_l1")
    a.label("x_l2"); wv(a, 0x45, 0x11); a.movrr0(0x39, 0x46); a.movrr(0x79, 0x16); nxt(a)


def build_rom(name="rom-calchack"):
    MN = native_module()
    dst, labels, n, m = MN.build(name)
    return dst, labels, n, m


KEYNAME = {M.K_EXE: "EXE", M.K_AC: "AC"}


def native_screens(dst, keys, wait=3000, tag="check", extra_env=None, first=8000):
    from PIL import Image
    shot = os.path.join(ROOT, "out", "calchack.pgm")
    sc = f"wait {first}\nscale 1\nshot {shot}.0\n"
    for i, k in enumerate(keys, 1): sc += f"press {KEYNAME.get(k, k)}\nwait {wait}\nshot {shot}.{i}\n"
    p = os.path.join(ROOT, "out", f"calchack-{tag}.txt"); open(p, "w").write(sc)
    env = dict(os.environ, BENCH_A="0000", BENCH_B="0000", BENCH_RAM2K="1", **(extra_env or {}))
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, p], capture_output=True, text=True, env=env).stderr
    imgs = [(np.array(Image.open(f"{shot}.{i}")) < 128).astype(np.uint8)[:64, :96] for i in range(len(keys) + 1)]
    return imgs, err


def check_native(nkeys=200, wait=2500):
    keys, want = M.bot_keys(nkeys, games=99)
    dst, labels, n, m = build_rom()
    imgs, err = native_screens(dst, keys, wait, first=6000)
    for i, (g, w) in enumerate(zip(imgs, want)):
        d = int((g != M.image(w)).sum())
        if d:
            print(f"native screen {i} differs by {d} pixels; want:"); print("\n".join(w)); return False
    print(f"all {len(want)} native screens match the model (interpreter {n} bytes, program {m} bytes)")
    return True


def record(path, games=1, ms=150):
    """The bot's first game, as the calculator draws it."""
    from PIL import Image
    keys, want = M.bot_keys(100000, games=games)
    dst, *_ = build_rom()
    imgs, err = native_screens(dst, keys, 2500, first=6000, tag="gif")
    frames = [Image.fromarray(np.where(i, 35, 215).astype(np.uint8)).resize((96 * 4, 64 * 4), Image.NEAREST) for i in imgs]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[ms] * (len(frames) - 1) + [3000], loop=0)
    return len(keys)


if __name__ == "__main__":
    image, c, addr, n = build()
    print(f"program {n} bytes of VM code, {len(image)} with tables and strings; {c.nvars} of 128 variables; RAM to ${RAMTOP:04X}")
    check_vm(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    check_native(int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
    print(record(os.path.join(HERE, "calchack-native.gif")), "keys in calchack-native.gif")

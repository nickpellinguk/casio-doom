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
    lv, tt, spt, spd, lev = E.build_data(level, static_only=True)
    spt = bytearray(spt); spd = bytearray(spd); cache = {}
    def add_sprite(name, frame):        # quarter sprite (pieces) -> first table offset, count
        if (name, frame) in cache: return cache[(name, frame)]
        first = len(spt); ps = E.pieces(C.sprite(name, frame))
        for ink, mask, xo, yo in ps:
            w = len(ink[0]); p = E.SPD + len(spd)
            for i in range(w):
                iv = sum(ink[j][i] << j for j in range(len(ink))); mv = sum(mask[j][i] << j for j in range(len(ink)))
                spd.extend([iv & 0xFF, iv >> 8, mv & 0xFF, mv >> 8])
            spt.extend([w, xo & 0xFF, yo & 0xFF, 0, p & 0xFF, p >> 8, 0, 0])
        cache[(name, frame)] = (first, len(ps)); return cache[(name, frame)]
    tid = [add_sprite(n, f)[0] for n, f in TROGG]
    Lv = T.level(level)
    od = bytearray()                    # per object: pieces, then (sprite, qx, qy) each
    for o in Lv["objs"]:
        first, np_ = add_sprite(o["spr"], 0)
        od.append(np_)
        for k in range(np_): od += bytes([first + 8 * k, round(o["x"] / 4) & 0xFF, round(o["y"] / 4) & 0xFF])
    assert len(spt) <= 0x100, len(spt)
    LEV = E.SPD + len(spd)
    pt, lt = G.tables(Lv)
    OD = LEV + len(lev); TIDS = OD + len(od)
    IMGC = (TIDS + len(tid) + 0xFF) & ~0xFF
    imgc, objt = G.coll_tables(Lv, IMGC)
    OT = IMGC + len(imgc)
    PT = (OT + len(objt) + 0xFF) & ~0xFF; LT = PT + len(pt); KS = (LT + len(lt) + 0xFF) & ~0xFF
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if script is not None:                                    # (before "start": a restart keeps going)
        a.ldw(1, KS); a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x69, 0x1D)
        a.ld(0x6A, len(script) // ticks)
    a.label("start")
    # clear the bitmap ($47..$50)
    a.ldw(2, ((E.BM - 1) << 8) - 1); a.ld(0x56, 0); a.ld(0x5E, 10); a.ld(0x5F, 0)
    a.label("clr"); a.st_inc(0x56, 2); a.sb(0x5F, 1); a.jmp("clr", cc="NZ"); a.sb(0x5E, 1); a.jmp("clr", cc="NZ")
    a.ldw(1, LEV)
    a.label("obj")
    a.ldm(0x12, 0x12, ireg=1, bank1=False)
    a.movrr(0x57, 0x12); a.xr(0x57, 0xFF); a.jmp("objd", cc="NZ", neg=True)
    a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.movrr(0x5C, 0x39); a.movrr0(0x1C, 0x79)
    a.cal("draw")
    a.movrr0(0x39, 0x5C); a.movrr(0x79, 0x1C)
    a.jmp("obj")
    a.label("objd")
    # the object table into RAM, then each object drawn with its background saved for good
    nobj = len(Lv["objs"])
    if nobj:
        a.ldw(1, OT); a.ldw(2, G.OBJ_RAM - 1); a.ld(0x5E, len(objt))
        a.label("otc"); a.ldm(0x56, 0x56, ireg=1, bank1=True); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("otc", cc="NZ")
        a.ld(E.SP_LO, (G.OBJ_SAVE - 1) & 0xFF); a.ld(E.SP_HI, (G.OBJ_SAVE - 1) >> 8)
        a.ldw(1, OD); a.ld(0x6E, 0)                           # $6B: object index
        a.label("od_obj")
        a.ldm(0x56, 0x56, ireg=1, bank1=True); a.movrr0(0x1F, 0x56); a.movrr(0x6D, 0x1F)   # pieces
        a.label("od_pc")
        a.ldm(0x12, 0x12, ireg=1, bank1=False); a.ldm(0x10, 0x11, ireg=1, bank1=False)
        a.movrr(0x5C, 0x39); a.movrr0(0x1C, 0x79)
        a.cal("draws")
        a.movrr0(0x39, 0x5C); a.movrr(0x79, 0x1C)
        a.sb(0x6D, 1); a.jmp("od_pc", cc="NZ")
        # save info [sp lo, sp hi, pieces] at SAVE_TAB + 4 * index
        a.movrr0(0x1D, 0x6E); a.movrr(0x57, 0x1D); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.sb(0x57, 1)
        a.movrr0(0x3A, 0x57); a.ld(0x7A, G.SAVE_TAB >> 8)
        nb = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb, cc="NZ"); a.sb(0x7A, 1)
        a.label(nb)
        a.st_inc(E.SP_LO, 2); a.st_inc(E.SP_HI, 2)
        a.movrr(0x56, 0x1F); a.st_inc(0x56, 2)
        a.sb(0x6E, 0xFF); a.movrr0(0x1D, 0x6E); a.movrr(0x57, 0x1D); a.xr(0x57, nobj); a.jmp("od_obj", cc="NZ")
    a.label("restart")
    G.init_state(a, Lv); a.ld(0x6C, 0)                       # $6C: death pause
    a.label("frame"); a.label("A"); a.label("P_keys")
    E.reset_stack(a)
    for _ in range(ticks):
        tk = L("tk")
        if script is None:
            # keys: KO3 -> bit0 left, 1 right, 2 up, 3 down
            a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x1D, 0x45); a.ld(0x56, 0)
            for kb, bit in ((0x08, 1), (0x10, 2), (0x20, 4), (0x40, 8)):
                nk = L("nk"); a.movrr(0x57, 0x1D); a.an(0x57, kb); a.jmp(nk, cc="NZ", neg=True)
                a.xr(0x56, bit); a.label(nk)
            a.movrr0(0x1E, 0x56)
        else:
            a.movrr0(0x39, 0x68); a.movrr0(0x1D, 0x69); a.movrr(0x79, 0x1D)
            a.ldm(0x56, 0x56, ireg=1, bank1=True); a.movrr0(0x1E, 0x56)
            a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x69, 0x1D)
        a.cal("tick")
        # dead: count 50 ticks, then restart
        test8(a, 0x31); a.jmp(tk, cc="NZ", neg=True)
        a.sb(0x6C, 0xFF); a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.sb(0x57, 50); a.jmp("start", cc="C", neg=True)
        a.label(tk)
    E.reset_stack(a)                                          # (pickups used it for their restores)
    a.label("P_camera")
    # quarter position: qx = tx >> 2, qy = ty >> 2
    for dst, src in ((0x10, 0x26), (0x11, 0x36)):
        a.movrr(0x58, src); a.movrr(0x59, src + 1)
        for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    # camera: cx = clamp(qx - 48, 0, W - 96)
    cl0, cl1 = L("c0"), L("c1")
    a.movrr(0x57, 0x10); a.sb(0x57, 48); a.jmp(cl0, cc="C", neg=True); a.ld(0x57, 0)
    a.label(cl0); a.movrr0(0x14, 0x57)
    a.sb(0x57, (lv["w"] - 96 + 1) & 0xFF); a.jmp(cl1, cc="C"); a.ld(0x57, max(0, lv["w"] - 96)); a.movrr0(0x14, 0x57)
    a.label(cl1)
    if lv["w"] <= 96: a.ld0(0x14, 0)
    # Trogg's frame: climbing -> cn, else facing
    a.cal("timg")
    a.movrr0(0x1D, G.IMGI); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - (TIDS & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, TIDS >> 8); a.ldm(0x12, 0x12, ireg=0, bank1=False)
    a.cal("draws")                                            # Trogg, with the bytes under him saved
    # copy the window
    a.label("P_copy")
    a.ld(0x5C, 0)
    a.label("band")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x03); a.jmp("nb", cc="NZ")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x04); a.jmp("b1", cc="NZ")
    D.gfx_cmd(a, 0); a.jmp("nb")
    a.label("b1"); D.gfx_cmd(a, 1)
    a.label("nb")
    a.movrr(0x57, 0x14); a.movrr0(0x39, 0x57)
    a.movrr0(0x1E, 0x5C); a.ld(0x79, E.BM); a.addrr(0x79, 0x1E)
    a.ld(0x47, 4)                                             # 12 groups as 4 passes of 3
    a.label("grp")
    for _ in range(3):
        a.ldm(0x48, 0x4F, ireg=1, bank1=True)                # (LCD bit order: a plain blit)
        a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("grp", cc="NZ")
    a.sb(0x5C, 0xFF); a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("P_restore")
    a.cal("restore_all")
    a.label("B")
    if script is not None:                                    # test mode: stop after len(script)/ticks frames
        a.sb(0x6A, 1); a.jmp("frame", cc="NZ"); a.label("halt"); a.jmp("halt")
    a.jmp("frame")
    E.emit_draw(a); E.emit_draw(a, save=True); E.emit_restore(a)
    G.emit_logic(a, PT, LT, Lv, IMGC=IMGC)
    code = a.assemble()
    assert CODE + len(code) <= 0x3000, len(code)
    dst = os.path.join(ROOT, "out", "rom-frak"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    blobs = [(CODE, code), (E.TT, tt), (E.SPT, bytes(spt)), (E.SPD, bytes(spd)), (LEV, lev), (PT, pt), (LT, lt),
             (OD, bytes(od)), (TIDS, bytes(tid)), (IMGC, imgc), (OT, objt)]
    if script is not None: blobs.append((KS, bytes(script)))
    for adr, blob in blobs:
        assert all(b == 0xFF for b in rom1[adr:adr + len(blob)]), hex(adr)
        rom1[adr:adr + len(blob)] = blob
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, lv, Lv, len(code), tid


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
            t.tick(left=k & 1, right=(k >> 1) & 1, up=(k >> 2) & 1, down=(k >> 3) & 1)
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
    open("/tmp/claude-0/frak/g.txt", "w").write(f"wait 2500\npress AC\nwait {3000 + len(script) * 50}\nscale 1\nshot {shot}\n")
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
    cases = [("room_A_1", [4] * 120), ("room_A_1", [4] * 100 + [2] * 60), ("room_A_2", [2] * 80), ("room_E_2", [0] * 20)]
    for lvl in ("room_A_1", "room_A_2", "room_B_1", "room_E_2", "room_A_3"):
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

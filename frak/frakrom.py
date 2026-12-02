#!/usr/bin/env python3
"""Frak! (quarter scale) for the fx-7000G: several levels, a menu, play, AC to go back.

ROM (rom1, with the firmware blanked as in tools/extrom.py): tables and sprite data at
$0000-$17FF, main code $1800-$38FF, collisions at $3900, hazards and yoyo at $8000, data in
whatever is left (low and $8000-$BFFF).
RAM: level bitmap $47-$50 pages, object saves $4000, object table $4400, save info $4500,
level header $4580, side stack $4600, movers $5100, hazards $5200, yoyo $5300.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, HERE)
from asm import Asm, CMD, DAT
import drawkernel as D
import fconvert as C, fengine as E, logic as G, trogg as T, hazards as H, yoyo as Y
from mac import *
import extrom as X

ROOT = os.path.join(HERE, "..")
CODE, CODE2 = 0x1800, 0x3900
TICKS = 2
SEL, PREV = 0x75, 0x6A              # bank 1: menu selection, keys last frame ($6A: test frames, no menu then)
LEVELS = ["room_A_1", "room_A_2", "room_A_3", "room_A_4", "room_A_5", "room_A_6", "room_A_7", "room_A_8", "room_A_9", "room_D_1", "room_F_2"]
RAMC = 0x8000                                   # hazards, yoyo (once run from RAM; now ROM)
FREE = [(0x0300, 0x1800)]                       # + what the code areas leave


def level_names():
    import convert as BC                # (the BBC converter, imported by trogg)
    t = open(os.path.join(T.B8, "src", "gen", "names.asm")).read().split("\n")
    names = [l.split('"')[1] for l in t if "EQUS" in l]
    return dict(zip(BC.LEVELS, names))


def menu_screen(levels, title="FRAK!  Casio"):
    """96x64 menu, the calculator's own font (charset.bin, 8 column bytes per glyph)."""
    font = open(os.path.join(ROOT, "rom", "charset.bin"), "rb").read()
    names = level_names(); img = [[0] * 96 for _ in range(64)]
    def text(x, band, s):
        for ch in s:
            g = font[8 * (ord(ch) & 0xFF): 8 * (ord(ch) & 0xFF) + 8]
            for c in range(6):
                for r in range(8):
                    if g[c] >> (7 - r) & 1 and x + c < 96: img[8 * band + r][x + c] = 1
            x += 6
    text(2, 0, title)
    for i, lv in enumerate(levels[:7]):
        text(2, i + 1, lv[5:].replace("_", "") + " " + (names.get(lv) or ""))
    return img


def menu_bands(levels):
    """The title's band, then one band (96 bytes) per level's line."""
    out = pack_screen(menu_screen([]))[:96]
    for lv in levels: out += pack_screen(menu_screen([lv], title=""))[96:192]
    return out


def pack_screen(img):
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w][x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return bytes(out)


class Alloc:
    def __init__(self, regions): self.r = [list(x) for x in regions]
    def put(self, n, align=1):
        fits = [reg for reg in self.r if (reg[0] + align - 1) // align * align + n <= reg[1]]
        if fits:                                # best fit: the tightest region
            reg = min(fits, key=lambda r: r[1] - r[0])
            p = (reg[0] + align - 1) // align * align; reg[0] = p + n; return p
        raise SystemExit(f"out of ROM for {n} bytes (free: {[r[1]-r[0] for r in self.r]})")


def build(levels=LEVELS, script=None, ticks=TICKS, code_end=None):
    # ---------------- shared sprites
    spt = bytearray(512); spd = bytearray(); cache = {}; cnt = [0]; pcs = []
    need = {}                       # piece -> the row offsets (Y' & 7) it is drawn at
    def add(name, frame=0, y=None):
        """A sprite's pieces (first entry, count); y: drawn only at this y, else anywhere."""
        if (name, frame) not in cache:
            ps = E.pieces(C.sprite(name, frame)); first = 4 * cnt[0]
            for ink, mask, xo, yo in ps: cnt[0] = E.add_piece(spt, spd, cnt[0], ink, mask, xo, yo); pcs.append((ink, mask, yo))
            cache[(name, frame)] = (first, len(ps))
        first, np_ = cache[(name, frame)]
        for k in range(np_):
            n = first // 4 + k
            need.setdefault(n, set()).update(range(8) if y is None else {(y - pcs[n][2] + 8) & 7})
        return first, np_
    tid = bytes(add(n, f)[0] for n, f in G.TROGG_IMGS)
    sid_bal, sid_dag = add("sBalloon_Beeb")[0], add("sDaggerLR_Beeb")[0]
    sid_yoyo = add("sYoyo")[0]
    # ---------------- collision images (shared page)
    imgs = list(G.TROGG_IMGS) + [("sBalloon_Beeb", 0), ("sDaggerLR_Beeb", 0)]; per = []
    for lvl in levels:
        Lv = T.level(lvl); lv = C.levels()[lvl]
        for o in Lv["objs"]:
            k = (o["img"]["name"], o["img"]["frame"])
            if k not in imgs: imgs.append(k)
        per.append((lvl, Lv, lv))
    assert len(imgs) <= 24, len(imgs)
    # ---------------- per-level data
    lvdata = []
    for lvl, Lv, lv in per:
        st = sorted((t for t in lv["objs"] if t[0] != "oTrogg" and C.kind_of(t[0]) not in ("oPickup", "oMeanie")),
                    key=lambda t: E.ORDER[C.kind_of(t[0])])
        lev = bytearray()
        for o, x, y, _ in st:
            first, np_ = add(C.OBJS[o]["sprite"], y=y)
            for k in range(np_): lev += bytes([first + 4 * k, x & 0xFF, y & 0xFF])
        lev += b"\xff"
        od = bytearray()
        for o in Lv["objs"]:
            first, np_ = add(o["spr"], y=None if o["kind"] == T.MEANIE else round(o["y"] / 4)); od.append(np_)
            for k in range(np_): od += bytes([first + 4 * k, round(o["x"] / 4) & 0xFF, round(o["y"] / 4) & 0xFF])
        sv = 0                                   # their backgrounds' save area: bands + a header per piece
        for o in Lv["objs"]:
            first, np_ = add(o["spr"]); y = round(o["y"] / 4)
            for k in range(np_):
                ink, _, yo = pcs[first // 4 + k]; s_ = (y - yo + 8) & 7
                sv += (len(ink) + s_ + 7) // 8 * len(ink[0]) + 4
        assert sv <= G.OBJ_SAVE_END - G.OBJ_SAVE and len(Lv["objs"]) <= 63 and 8 * (len(Lv["objs"]) + 12) <= G.SAVE_TAB - G.OBJ_RAM, (lvl, sv, len(Lv["objs"]))
        print(lvl, "objects", len(Lv["objs"]), "save area", sv)
        objt = bytearray()
        for o in Lv["objs"]:
            i = imgs.index((o["img"]["name"], o["img"]["frame"]))
            objt += bytes([o["l"] & 0xFF, (o["l"] >> 8) & 0xFF, o["t"] & 0xFF, (o["t"] >> 8) & 0xFF, 8 * i, o["kind"], 1,
                           add(o["spr"])[0]])
        pt, lt = G.tables(Lv)
        lvdata.append(dict(Lv=Lv, lv=lv, lev=bytes(lev), od=bytes(od), objt=bytes(objt), pt=pt, lt=lt))
    # ---------------- code (two passes: the blocks call each other)
    bi, di = imgs.index(("sBalloon_Beeb", 0)), imgs.index(("sDaggerLR_Beeb", 0))
    bim, dim = T.image("sBalloon_Beeb", 0), T.image("sDaggerLR_Beeb", 0)
    tail_bal = (8 * bi, bim["xo"], bim["yo"], sid_bal); tail_dag = (8 * di, dim["xo"], dim["yo"], sid_dag)
    VT = [0x0300]
    def blocks(ext, IMGC, **kw):
        a, _ = emit_main(levels, script, ticks, ext, sid_yoyo=sid_yoyo, vt=VT[0], **kw)
        b = Asm(CODE2); G.emit_timg(b); G.emit_collide(b, IMGC, restore_one=a.labels["restore_one"])
        H.emit_spawn(b, rx=ext["hz_rx"], tail_bal=tail_bal, tail_dag=tail_dag)
        d = Asm(RAMC); H.emit_rand(d); H.emit_hazards(d, spawn=ext["hz_spawn"]); H.emit_draw_movers(d, draws=a.labels["draws"])
        Y.emit_yoyo(d, IMGC, a.labels["restore_one"])
        Y.emit_glue(d, a.labels["standing"])
        return a, b, d
    RL = ("hazards", "draw_movers", "yo_keys", "yo_disp", "start_yoyo", "yo_init")
    ext = {"collide_all": CODE2, "timg": CODE2, "restore_one": CODE, "hz_spawn": CODE2, "hz_rx": RAMC,
           **{k: RAMC for k in RL}}
    for _pass in range(3):
        a, b, d = blocks(ext, 0x0300, tid_addr=0x0300, menu_addr=0x0300, hdrt=0x0300, ks=0x0300)
        main, code2, ramc = a.assemble(), b.assemble(), d.assemble()
        ext = {"collide_all": b.labels["collide_all"], "timg": b.labels["timg"], "restore_one": a.labels["restore_one"],
               "hz_spawn": b.labels["hz_spawn"], "hz_rx": d.labels["hz_rx"], **{k: d.labels[k] for k in RL}}
    print(f"main code {len(main)} bytes (to ${CODE + len(main):04X}), block 2 {len(code2)} (to ${CODE2 + len(code2):04X}), "
          f"hazards/yoyo code {len(ramc)} (to ${RAMC + len(ramc):04X}), sprite data {len(spd)}")
    scr = (bytes(script) + bytes(64)) if script is not None else b""   # (a restart re-runs a frame: zeros after)
    assert CODE + len(main) <= CODE2, f"main code {len(main)} bytes"
    assert CODE2 + len(code2) <= 0x4000, f"collision code {len(code2)} bytes"
    # ---------------- data placement
    hi = X.high_free(); assert hi[0][0] == RAMC and RAMC + len(ramc) <= hi[0][1]
    al = Alloc(FREE + [(CODE + len(main), CODE2), (CODE2 + len(code2), 0x4000),
                       (E.SPT + 4 * cnt[0], E.SPT + 0x200)]   # (the per-column data and its pointer page: unused now)
               + [(RAMC + len(ramc), hi[0][1])] + hi[1:])
    SPD0 = E.SPD
    al.r[0][0] = SPD0
    # pre-shifted sprite variants: VT page + s holds [ptr lo, ptr hi, nb] at each piece's entry offset
    VT[0] = al.put(0x800, align=256); vt = [bytearray(4 * cnt[0]) for _ in range(8)]
    for s_ in range(8): al.r.append([VT[0] + 256 * s_ + 4 * cnt[0], VT[0] + 256 * s_ + 256])
    vblobs = []
    for n, (ink, mask, _) in enumerate(pcs):
        for s_, (nb, data) in enumerate(E.variants(ink, mask)):
            if s_ not in need.get(n, ()): continue              # (never drawn at this offset)
            p = al.put(len(data)); vblobs.append((p, data)); vt[s_][4 * n: 4 * n + 3] = bytes([p & 0xFF, p >> 8, nb])
    vblobs += [(VT[0] + 256 * s_, bytes(vt[s_])) for s_ in range(8)]
    print("sprite variants", sum(len(d) for _, d in vblobs), "bytes")
    page = bytearray(256); spans = bytearray()
    IMGC = al.put(256, align=256)
    al.r.append([IMGC + 8 * len(imgs), IMGC + 0xC0]); al.r.append([IMGC + 0xC0 + 2 * len(imgs), IMGC + 0x100])
    for i, (name, f) in enumerate(imgs):
        im = T.image(name, f); bx0, bx1, by0, by1 = im["bbox"]
        page[8 * i: 8 * i + 8] = bytes([im["h"], bx0, bx1, by0, by1, im["xo"], im["yo"], im["w"]])
        sb = bytes(v for l, r in im["spans"] for v in (l, r))
        # share: reuse it if it's already in the blob (at an even offset), else overlap the blob's end
        at = next((p for p in range(0, len(spans) - len(sb) + 1, 2) if spans[p:p + len(sb)] == sb), None)
        if at is None:
            ov = next((k for k in range(min(len(sb), len(spans)), 0, -2) if spans[-k:] == sb[:k]), 0)
            at = len(spans) - ov; spans += sb[ov:]
        im["_off"] = at
    print("spans", len(spans), "bytes (unshared", sum(2 * len(T.image(n, k)["spans"]) for n, k in imgs), ")")
    # everything else: biggest first (the free space comes in pieces)
    items = [("spans", bytes(spans)), ("tids", tid), ("script", scr or b"\0"), ("menu", menu_bands(levels))]
    for i, d in enumerate(lvdata):
        for k in ("lev", "od", "objt", "pt", "lt"): items.append(((i, k), d[k] or b"\0"))
    items.append(("hdrt", bytes(32 * len(lvdata))))
    at = {}
    for key, data in sorted(items, key=lambda t: -len(t[1])): at[key] = al.put(len(data))
    SPANS, TIDS, MENU, HDRT = at["spans"], at["tids"], at["menu"], at["hdrt"]
    for i, (name, f) in enumerate(imgs):
        p = SPANS + T.image(name, f)["_off"]; page[0xC0 + 2 * i: 0xC2 + 2 * i] = bytes([p & 0xFF, p >> 8])
    n4, ni = 4 * cnt[0], len(imgs)
    blobs = [(E.TT, bytes(E.lcd_bits(v) for v in range(256))), (E.SPT, bytes(spt[:n4])),
             (IMGC, bytes(page[:8 * ni])), (IMGC + 0xC0, bytes(page[0xC0:0xC0 + 2 * ni])), (SPANS, bytes(spans)), (TIDS, tid), (MENU, dict(items)["menu"])]
    hdrs = bytearray()
    for i, d in enumerate(lvdata):
        P = {k: at[(i, k)] for k in ("lev", "od", "objt", "pt", "lt")}
        for k in P: blobs.append((P[k], d[k] or b"\0"))
        hdrs += G.header(d["Lv"], P["pt"], P["lt"], P["lev"], P["od"], P["objt"], len(d["objt"]), d["lv"]["w"])
    blobs.append((HDRT, bytes(hdrs))); blobs += vblobs
    # ---------------- final assembly with the real addresses
    a, b, d = blocks(ext, IMGC, tid_addr=TIDS, menu_addr=MENU, hdrt=HDRT, ks=at["script"])
    main2, code2, ramc2 = a.assemble(), b.assemble(), d.assemble()
    assert len(main2) == len(main) and len(ramc2) == len(ramc)
    assert all(d.labels[k] == ext[k] for k in RL)
    if script is not None: blobs.append((at["script"], scr))
    assert b.labels["collide_all"] == ext["collide_all"] and b.labels["hz_spawn"] == ext["hz_spawn"]
    blobs += [(CODE, main2), (CODE2, code2), (RAMC, ramc2)]
    dst = os.path.join(ROOT, "out", "rom-frak"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1); X.place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    free = sum(r[1] - r[0] for r in al.r)
    labels = {**{k: v for k, v in d.labels.items() if not k.startswith("_")}, **b.labels, **a.labels}
    return labels, dst, dict(main=len(main2), code2=len(code2), hzcode=len(ramc2), sprites=cnt[0], imgs=len(imgs),
                               data=sum(len(b) for _, b in blobs) - len(main2) - len(code2) - len(ramc2), free=free)


def emit_main(levels, script, ticks, ext, tid_addr, menu_addr, hdrt, ks, sid_yoyo=0, vt=0x0300):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if script is not None:
        a.ldw(1, ks); a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x68 + 1, 0x1D)
        a.ld(0x6A, len(script) // ticks)
        a.ld(SEL, 0); a.jmp("go")
    # ---------------- menu
    a.ld(SEL, 0)
    a.label("menu")
    a.ld(PREV, 0xFF)                                          # (keys held on entry don't count)
    a.label("mn_frame")
    # the list scrolls: top line TOP = max(0, SEL - 6) ($10); D = SEL - TOP ($11); LIM = n - TOP ($12);
    # band 1 starts at MENU + 96 (1 + TOP) ($13/$14)
    a.movrr0(0x1D, SEL); a.movrr(0x57, 0x1D); a.sb(0x57, 6); tp = L("tp"); a.jmp(tp, cc="C", neg=True); a.ld(0x57, 0)
    a.label(tp); a.movrr0(0x10, 0x57)
    a.movrr0(0x1D, SEL); a.movrr(0x57, 0x1D); a.subrr(0x57, 0x10); a.movrr0(0x11, 0x57)
    a.ld(0x57, len(levels)); a.subrr(0x57, 0x10); a.movrr0(0x12, 0x57)
    ld16(a, 0x13, menu_addr + 96); a.movrr(0x56, 0x10)
    tl, td = L("tl"), L("td")
    a.label(tl); a.an(0x56, 0xFF); a.jmp(td, cc="NZ", neg=True); add16i(a, 0x13, 96, k=0x18); a.sb(0x56, 1); a.jmp(tl)
    a.label(td)
    a.ld0(0x1F, 0)                                            # band
    a.ldw(1, menu_addr)
    D.gfx_cmd(a, 0)
    a.label("mn_band")
    b4 = L("b4")
    a.movrr(0x57, 0x1F); a.xr(0x57, 4); a.jmp(b4, cc="NZ"); D.gfx_cmd(a, 1)
    a.label(b4)
    b1 = L("b1")
    a.movrr(0x57, 0x1F); a.xr(0x57, 1); a.jmp(b1, cc="NZ")
    a.movrr(0x57, 0x13); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x14)
    a.label(b1)
    a.ld(0x47, 12)
    a.movrr(0x57, 0x1F); a.sb(0x57, 1); a.movrr0(0x1E, 0x57)
    a.movrr(0x56, 0x1E); a.subrr(0x56, 0x11); a.movrr0(0x1E, 0x56)   # band - 1 - D: 0 on the selected line
    a.ld0(0x1C, 0); bk = L("bk")                                # blank: band > 0 and band - 1 >= LIM
    test8(a, 0x1F); a.jmp(bk, cc="NZ", neg=True)
    a.movrr(0x57, 0x1F); a.sb(0x57, 1); a.subrr(0x57, 0x12); a.jmp(bk, cc="C"); a.ld0(0x1C, 1)
    a.label(bk)
    a.label("mn_grp")
    a.ldm(0x48, 0x4F, ireg=1, bank1=True)
    lo = L("lo"); test8(a, 0x1C); a.jmp(lo, cc="NZ", neg=True)
    for k in range(8): a.ld(0x48 + k, 0)
    a.label(lo)
    nh = L("nh"); test8(a, 0x1E); a.jmp(nh, cc="NZ")
    for k in range(8): a.xr(0x48 + k, 0xFF)                   # the selected line, inverted
    a.label(nh)
    a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("mn_grp", cc="NZ")
    a.ad(0x1F, 1); a.movrr(0x57, 0x1F); a.xr(0x57, 8); a.jmp("mn_band", cc="NZ")
    # keys: up / down (KO3), EXE (KO2), on their press
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x1D, 0x45)
    a.pst("KO", 0x42); a.gst_ki(0x45); a.movrr0(0x1C, 0x45)
    a.movrr(0x56, 0x1D); a.an(0x56, 0x60); a.movrr0(0x1B, 0x56)
    a.movrr(0x56, 0x1C); a.an(0x56, 0x08); a.movrr0(0x1A, 0x56); a.orrr(0x56, 0x1B)   # now: $20 up $40 down $08 EXE
    a.movrr0(0x1E, PREV); a.movrr(0x57, 0x1E); a.inv(0x57); a.movrr0(0x1E, 0x57)
    a.movrr0(0x1B, 0x56); a.movrr(PREV, 0x1B)
    a.andrr(0x56, 0x1E); a.movrr0(0x1B, 0x56)                # pressed this frame
    nu, nd = L("nu"), L("nd")
    test8(a, 0x1B, 0x20); a.jmp(nu, cc="NZ", neg=True)
    a.movrr0(0x1D, SEL); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(nu, cc="NZ", neg=True); a.sb(SEL, 1)
    a.label(nu)
    test8(a, 0x1B, 0x40); a.jmp(nd, cc="NZ", neg=True)
    a.movrr0(0x1D, SEL); a.movrr(0x57, 0x1D); a.xr(0x57, len(levels) - 1); a.jmp(nd, cc="NZ", neg=True)
    a.sb(SEL, 0xFF)
    a.label(nd)
    test8(a, 0x1B, 0x08); a.jmp("mn_frame", cc="NZ", neg=True)
    # ---------------- a level: its header into RAM, then load and play
    a.label("go")
    a.movrr0(0x1D, SEL); a.movrr(0x57, 0x1D)
    a.ld(0x58, 0)
    for _ in range(5): a.clc(); a.rou(0x57); a.rou(0x58)      # * 32 (16-bit)
    a.movrr0(0x1D, 0x57); a.movrr0(0x1C, 0x58)
    a.ldw(1, hdrt); a.movrr(0x56, 0x39); a.addrr(0x56, 0x1D); a.movrr0(0x39, 0x56)
    nc = L("nc"); a.jmp(nc, cc="C", neg=True); a.sb(0x79, 0xFF)
    a.label(nc); a.addrr(0x79, 0x1C)
    a.ldw(2, G.HDR - 1); a.ld(0x5E, 32)
    a.label("hc"); a.ldm(0x56, 0x56, ireg=1, bank1=True); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("hc", cc="NZ")
    a.label("start")
    a.ldw(2, ((E.BM - 1) << 8) - 1); a.ld(0x56, 0); a.ld(0x5E, 10); a.ld(0x5F, 0)
    a.label("clr"); a.st_inc(0x56, 2); a.sb(0x5F, 1); a.jmp("clr", cc="NZ"); a.sb(0x5E, 1); a.jmp("clr", cc="NZ")
    G.hdr(a, G.H_LEV, 0x00, 0x01)
    a.movrr(0x57, 0x00); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x01)
    a.label("obj")
    a.ldm(0x12, 0x12, ireg=1, bank1=False)
    a.movrr(0x57, 0x12); a.xr(0x57, 0xFF); a.jmp("objd", cc="NZ", neg=True)
    a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.movrr(0x6F, 0x39); a.movrr0(0x2E, 0x79)
    a.cal("draw")
    a.movrr0(0x39, 0x6F); a.movrr(0x79, 0x2E)
    a.jmp("obj")
    a.label("objd")
    # objects: table into RAM, each drawn with its background saved
    G.hdr(a, G.H_NOBJ, 0x1F)
    test8(a, 0x1F); a.jmp("restart", cc="NZ", neg=True)
    G.hdr(a, G.H_OT, 0x00, 0x01); G.hdr(a, G.H_OTLEN, 0x02)
    a.movrr(0x57, 0x00); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x01); a.movrr(0x5E, 0x02)
    a.ldw(2, G.OBJ_RAM - 1)
    a.label("otc"); a.ld(0x5F, 8)                            # (entries of 8 bytes)
    a.label("otb"); a.ldm(0x56, 0x56, ireg=1, bank1=True); a.st_inc(0x56, 2); a.sb(0x5F, 1); a.jmp("otb", cc="NZ")
    a.sb(0x5E, 1); a.jmp("otc", cc="NZ")
    a.ld(E.SP_LO, (G.OBJ_SAVE - 1) & 0xFF); a.ld(E.SP_HI, (G.OBJ_SAVE - 1) >> 8)
    G.hdr(a, G.H_OD, 0x00, 0x01)
    a.movrr(0x57, 0x00); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x01); a.ld(0x6E, 0)
    a.movrr(0x6B, 0x1F)                                       # objects to go
    a.label("od_obj")
    a.ldm(0x56, 0x56, ireg=1, bank1=True); a.movrr0(0x1F, 0x56); a.movrr(0x6D, 0x1F)
    a.label("od_pc")
    a.ldm(0x12, 0x12, ireg=1, bank1=False); a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.movrr(0x6F, 0x39); a.movrr0(0x2E, 0x79)
    a.cal("draws")
    a.movrr0(0x39, 0x6F); a.movrr(0x79, 0x2E)
    a.sb(0x6D, 1); a.jmp("od_pc", cc="NZ")
    a.movrr0(0x1D, 0x6E); a.movrr(0x57, 0x1D); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.sb(0x57, 1)
    a.movrr0(0x3A, 0x57); a.ld(0x7A, G.SAVE_TAB >> 8)
    nb = L("nb"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb)
    a.st_inc(E.SP_LO, 2); a.st_inc(E.SP_HI, 2); a.movrr(0x56, 0x1F); a.st_inc(0x56, 2)
    a.sb(0x6E, 0xFF); a.sb(0x6B, 1); a.jmp("od_obj", cc="NZ")
    a.label("restart")
    G.init_state(a); a.ld(0x6C, 0); H.emit_init(a); a.cal(ext["yo_init"])
    # ---------------- the frame
    a.label("frame"); a.label("A"); a.label("P_keys")
    E.reset_stack(a)
    if script is None:                                        # AC: back to the menu
        a.pst("KO", 0x41); a.gst_ki(0x45); a.movrr0(0x1D, 0x45)
        test8(a, 0x1D, 0x01); a.jmp("menu", cc="NZ")
    if script is None:                                        # keys, once a frame (kept in PREV)
        a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x1D, 0x45); a.ld(0x56, 0)
        for kb, bit in ((0x08, 1), (0x10, 2), (0x20, 4), (0x40, 8)):
            nk = L("nk"); a.movrr(0x57, 0x1D); a.an(0x57, kb); a.jmp(nk, cc="NZ", neg=True)
            a.xr(0x56, bit); a.label(nk)
        a.pst("KO", 0x42); a.gst_ki(0x45); a.movrr0(0x1D, 0x45)    # EXE: the yoyo
        ny = L("ny"); a.movrr(0x57, 0x1D); a.an(0x57, 0x08); a.jmp(ny, cc="NZ", neg=True)
        a.xr(0x56, 16); a.label(ny)
        nj = L("nj")                                   # SHIFT: jump the way he faces
        a.movrr(0x57, 0x1D); a.an(0x57, 0x01); a.jmp(nj, cc="NZ", neg=True)
        a.an(0x56, 0xF8); a.xr(0x56, 4 | 2)
        test8(a, 0x30); a.jmp(nj, cc="NZ", neg=True); a.xr(0x56, 3)
        a.label(nj)
        a.movrr0(0x1D, 0x56); a.movrr(PREV, 0x1D)
    for _ in range(ticks):
        tk = L("tk")
        if script is None:
            a.movrr0(0x1E, PREV)
        else:
            a.movrr0(0x39, 0x68); a.movrr0(0x1D, 0x69); a.movrr(0x79, 0x1D)
            a.ldm(0x56, 0x56, ireg=1, bank1=True); a.movrr0(0x1E, 0x56)
            a.movrr(0x68, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x69, 0x1D)
        a.cal("tick")
        test8(a, 0x31); a.jmp(tk, cc="NZ", neg=True)
        a.sb(0x6C, 0xFF); a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.sb(0x57, 50); a.jmp("start", cc="C", neg=True)
        a.label(tk)
    if script is None:                                        # won: a pause, then the menu
        nw = L("nw")
        a.movrr0(0x1D, G.WON); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(nw, cc="NZ", neg=True)
        a.sb(0x6C, 0xFF); a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.sb(0x57, 60); a.jmp("menu", cc="C", neg=True)
        a.label(nw)
    E.reset_stack(a)
    a.cal(ext["draw_movers"]); a.cal("yo_draw")                 # balloons and daggers, the yoyo, then Trogg
    a.label("P_camera")
    for dst, src in ((0x10, 0x26), (0x11, 0x36)):
        a.movrr(0x58, src); a.movrr(0x59, src + 1)
        for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    c0, c1 = L("c0"), L("c1")
    a.movrr(0x57, 0x10); a.sb(0x57, 48); a.jmp(c0, cc="C", neg=True); a.ld(0x57, 0)
    a.label(c0); a.movrr0(0x14, 0x57)
    G.hdr(a, G.H_CAM, 0x1E)
    a.movrr(0x57, 0x1E); a.subrr(0x57, 0x14); a.jmp(c1, cc="C", neg=True); mov8(a, 0x14, 0x1E)
    a.label(c1)
    a.cal(ext["timg"])
    a.movrr0(0x1D, G.IMGI); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - (tid_addr & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, tid_addr >> 8); a.ldm(0x12, 0x12, ireg=0, bank1=False)
    a.cal("draws")
    a.label("P_copy")
    a.ld(0x5C, 0)
    a.label("band")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x03); a.jmp("nb_", cc="NZ")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x04); a.jmp("b1", cc="NZ")
    D.gfx_cmd(a, 0); a.jmp("nb_")
    a.label("b1"); D.gfx_cmd(a, 1)
    a.label("nb_")
    a.movrr(0x57, 0x14); a.movrr0(0x39, 0x57)
    a.movrr0(0x1E, 0x5C); a.ld(0x79, E.BM); a.addrr(0x79, 0x1E)
    a.ld(0x47, 4)
    a.label("grp")
    for _ in range(3):
        a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("grp", cc="NZ")
    a.sb(0x5C, 0xFF); a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("P_restore")
    a.cal("restore_all")
    a.label("B")
    if script is not None:
        a.sb(0x6A, 1); a.jmp("frame", cc="NZ"); a.label("halt"); a.jmp("halt")
    a.jmp("frame")
    E.emit_draw(a, vt=vt); E.emit_draw(a, save=True, vt=vt); E.emit_restore(a); Y.emit_yoyo_draw(a, "draws", sid_yoyo)
    G.emit_logic(a, IMGC=ext["collide_all"], hazards=ext["hazards"],
                 yo=dict(YO=Y.YO, start_yoyo=ext["start_yoyo"], yo_keys=ext["yo_keys"], yo_disp=ext["yo_disp"]))
    return a, None


if __name__ == "__main__":
    labels, dst, info = build()
    print(info)

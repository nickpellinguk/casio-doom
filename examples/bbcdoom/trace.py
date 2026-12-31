#!/usr/bin/env python3
"""The BSP walk spot check, Python side: run in a checkout of the BBC Micro DOOM engine (nickpellinguk/doom).

For each test pose this records:
  - the walk's events, from the engine's own Python mirror (packed_render_bsp) with the 6502 clipper answering
    the visibility queries (as its compare_traversal.py does): every node and its side, every far-child bbox
    result (column extent or none), every subsector visited, and the answer to every is_full / has_gap query;
  - the 6502's cycles for the same walk (render_frame, less render_subsector and the clipper's has_gap, which
    the NM-320 port doesn't do: it reads their answers instead);
and, once, the node, bbox and angle tables the port needs. Writes JSON:

    cd path/to/doom && python3 path/to/casio-doom/examples/bbcdoom/trace.py OUT.json
"""
import os, sys, json
sys.path.insert(0, os.getcwd())
os.environ['SDL_VIDEODRIVER'] = 'dummy'; os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import pygame; pygame.init(); pygame.display.set_mode((1, 1))
import doom_wireframe as dw, fp, compare_traversal as ct, angle_bbox as AB
from wad_packed import spans_init_full

POSES = [(1056, -3616, 65), (1500, -3700, 1), (1024, -3500, 65), (800, -3400, 96), (1200, -3000, 129),
         (1056, -3616, 129), (1056, -3616, 32), (2112, -2368, 35), (1984, -2496, 67), (3648, -4800, 131)]
NODE_ID = {id(n): i for i, n in enumerate(dw.nodes)}


def python_walk(px, py, ab):
    """The Python walk with 6502 visibility, logging events and query answers."""
    _ = dw.Instrumented6502Spans(); sc = dw._span_clip_6502
    ct.setup(sc, px, py, ab)
    ev, answers = [], []

    class Clips:
        def has_gap(self, lo, hi):
            r = bool(sc.has_gap(lo, hi)); answers.append(int(r)); return r
        def is_full(self):
            r = bool(sc.is_full()); answers.append(int(r)); return r

    def ss(idx, clips, ctx, vz, surface, ram):
        ev.append(('ss', idx & 0x7FFF))
        sc.mpu.memory[ct._sym('zp_node_ch_l')] = idx & 0xFF
        sc._run(ct.ENTRY_BR_RENDER_SUBSECTOR)

    pos0, bb0 = dw.point_on_side, dw.fp_bbox_visible_fixed
    def pos(x, y, node):
        s = pos0(x, y, node); ev.append(('node', NODE_ID[id(node)], s)); return s
    def bb(node, far, ctx):
        r = bb0(node, far, ctx); ev.append(('bbox', NODE_ID[id(node)], far, list(r) if r else None)); return r
    orig_ss = dw.packed_render_subsector
    dw.packed_render_subsector, dw.point_on_side, dw.fp_bbox_visible_fixed = ss, pos, bb
    ou, oa = dw._USE_ANGLE_BBOX, dw._VIEW_AB
    dw._USE_ANGLE_BBOX, dw._VIEW_AB = True, ab
    try:
        px88 = int((px - dw.MAP_CENTER_X) * 256 / dw.PRESCALE); py88 = int((py - dw.MAP_CENTER_Y) * 256 / dw.PRESCALE)
        ctx = fp.fp_view_context(px88, py88, fp.fp_sincos(ab))
        vz = dw._prescale_height(dw.player_floor(px, py) + 41)
        ram = bytearray(dw.packed_layout['ram_size'])
        spans_init_full(ram, dw.packed_layout['ram_spans'], dw.FP_RENDER_W, dw.FP_RENDER_H - 1)
        dw.packed_render_bsp(len(dw.nodes) - 1, Clips(), ctx, vz, px, py, 1.0, 0.0, pygame.Surface((256, 160)), ram)
    finally:
        dw.packed_render_subsector, dw.point_on_side, dw.fp_bbox_visible_fixed = orig_ss, pos0, bb0
        dw._USE_ANGLE_BBOX, dw._VIEW_AB = ou, oa
    return ev, answers, (ctx[0], ctx[1])


def walk_cycles_6502(px, py, ab):
    """render_frame's cycles, and the part outside render_subsector and has_gap (the walk + bbox), plus counts."""
    _ = dw.Instrumented6502Spans(); sc = dw._span_clip_6502
    ct.setup(sc, px, py, ab)
    mpu = sc.mpu; mem = mpu.memory
    hook = ct._sym('anim_ss_hook'); ss_real = mem[hook + 1] | mem[hook + 2] << 8
    gates = {ss_real: 'ss', ct._E_HAS_GAP: 'gap'}
    mpu.pc = ct.ENTRY_BR_RENDER_FRAME; mpu.sp = 0xDD; mpu.p = 0x30; mem[0x01DF] = 0xFE; mem[0x01DE] = 0xFF
    mpu.processorCycles = 0
    out = {'ss': 0, 'gap': 0, 'walk': 0}; n = {'ss': 0, 'gap': 0}; gw = []; prev = 0; nins = 0
    while mpu.pc != 0xFF00:
        pc = mpu.pc; sp = mpu.sp; op = mem[pc]
        while gw and sp > gw[-1][0]: gw.pop()
        if pc in gates and not gw:                       # entered (by JSR, JMP or fall-in): until its frame pops
            gw.append((sp, gates[pc])); n[gates[pc]] += 1
        sub = gw[-1][1] if gw else 'walk'
        mpu.step(); c = mpu.processorCycles
        out[sub] += c - prev; prev = c
        if sub == 'walk': nins += 1
    return out, n, nins


def tables():
    nodes = []
    for i, nd in enumerate(dw.nodes):
        nx, ny, ndx, ndy = nd[0], nd[1], nd[2], nd[3]
        boxes = []
        for far in (0, 1):
            b = 4 + far * 4
            rt, rb, rl, rr = nd[b], nd[b + 1], nd[b + 2], nd[b + 3]
            P = fp.PRESCALE; MX, MY = fp.MAP_CENTER_X, fp.MAP_CENTER_Y
            boxes.append([-((-(rt - MY)) // P) + 1, (rb - MY) // P - 1, (rl - MX) // P - 1, -((-(rr - MX)) // P) + 1])
        nodes.append(dict(nx=nx, ny=ny, ndx=ndx, ndy=ndy, ch=[nd[12], nd[13]], box=boxes,
                          adesc=[int((i, 0) in dw.ADESC), int((i, 1) in dw.ADESC)]))
    return dict(nodes=nodes, root=len(dw.nodes) - 1, L8=AB._L8, ATANEXP=AB._ATANEXP, TA0=AB._TA0, EPS=AB.EPSILON_F,
                VCOL=[AB._phi_col(p) for p in range(-AB.ANG90, AB.ANG90 + 1)])


if __name__ == '__main__':
    out = dict(tables=tables(), poses=[])
    for px, py, ab in POSES:
        ev, ans, pint = python_walk(px, py, ab)
        cyc, n, nins = walk_cycles_6502(px, py, ab)
        nb = sum(1 for e in ev if e[0] == 'bbox')
        print((px, py, ab), f"nodes {sum(1 for e in ev if e[0] == 'node')} bbox {nb} ss {sum(1 for e in ev if e[0] == 'ss')} "
              f"queries {len(ans)} | 6502 walk {cyc['walk']} cycles ({nins} instr), has_gap {cyc['gap']} ({n['gap']}), "
              f"subsectors {cyc['ss']} ({n['ss']})")
        out['poses'].append(dict(pose=[px, py, ab], pint=list(pint), events=ev, answers=ans, c6502=cyc, n6502=n, i6502=nins))
    json.dump(out, open(sys.argv[1], 'w'))

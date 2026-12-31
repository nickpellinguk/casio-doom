#!/usr/bin/env python3
"""A whole-program optimiser for NM-320 code built with tools/asm.py's Asm (several segments, labels shared).

The emitted bytes are decoded back into instructions (tools/nm320.py's table: the emulator's own decode), each
given the registers it reads and writes, whether it reads / writes the flags, and how control leaves it,
from the emulator's semantics (src/exec.pas). On that, whole-program liveness (interprocedural, context-
insensitive: a routine's returns are live with whatever is live after any call of it; a call adds its callee's
upward-exposed reads) and the index registers' known values (forward, within a routine; a call keeps those its
callee never writes). The passes rewrite the instruction list; the segments are then emitted again, labels and
fixups moved with their instructions.

  bounce-test: "copy x to t (via $1D), then AN / SB / XR / AD / OR t with an immediate or a $1C operand", t and
               $1D dead after: the flags-only test of x itself (TAN, TSB, ...), one instruction for three
  ldw:         an LDW whose index register already holds that value: dropped

A frozen prefix of the first segment (start-up code and the math library, page-aligned tables) is decoded, for
what its routines read and write, but neither changed nor moved.

    optimize(segs, frozen_end, passes=("bounce-test", "ldw"))  -> stats (the Asm objects are rewritten in place)
"""
import os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nm320 as M

# operand bytes per fetch type, as src/exec.pas's handlers fetch them (nm320.nbytes_of differs for a few)
NB_FIX = {"BlockCopy": 0, "BlockSearch": 1, "Cani": 0, "ExchAry": 2, "LdRegMemo": 1, "RotReg": 1, "StMemoIm8": 1,
          "StMemoReg": 1, "UnReg": 1}
def nbytes(e): return NB_FIX.get(e["fetch"], M.nbytes_of(e))

DIAG = collections.Counter()               # (why candidates fail: for tuning)
PROMOTED = {}                              # the last promotion: RAM address → its register
CPLIM, CPLOG = [10 ** 9], []               # (debugging: a cap on cprop's deletions, and what it deleted)
F = 128                                   # the flags, as a pseudo-register
ALL = frozenset(range(129))
SP = 7                                    # the stack pointer's index register number


def reg1(x): return ((x >> 1) & 0x38) | (x & 0x07)
def rl1(x, y): return ((x >> 1) & 0x38) | (y >> 5)
def reg3(x, y): assert not y & 0x10, "indirect array"; return (x & 0x07) | ((y << 3) & 0x38) | 0x40
def regbank(op0): return ((~op0 & 0xFF) << 3) & 0x40
def reg2(x):
    assert not x & 0x10, "indirect register"
    return (((x >> 5) | ((x << 3) & 0x38)) | 0x40)
def nextreg(x, step): return (x & 0xF8) | ((x + step) & 0x07)
def ireg_regs(i): return {0x38 | i, 0x78 | i}


def run(first, last, step=1):             # registers first .. last (in an 8-register group, stepping)
    out = [first]
    while first != last:
        first = nextreg(first, step); out.append(first)
        assert len(out) <= 8
    return out


def count_run(first, start, end, step=1):  # from first, as many as start .. end (low 3 bits) takes
    out = [first]
    while start != end:
        start = nextreg(start, step); first = nextreg(first, step); out.append(first)
        assert len(out) <= 8
    return out


class Ins:
    __slots__ = ("pos", "b", "fetch", "op", "mnem", "uses", "defs", "kind", "target", "cc", "ireg", "label")

    def __repr__(self):
        return f"<{self.pos:04X} {self.mnem} {self.b.hex()} {self.kind}{' ' + str(self.target) if self.target else ''}>"


DEC_OPS = {"PreDecw", "PostDecw", "MinusOffset"}


def semantics(ins):
    """uses, defs (registers 0..127, F), kind, cc. Unknown → a barrier: reads everything."""
    b, f, op = ins.b, ins.fetch, ins.op
    op0 = b[0]; x = b[1] if len(b) > 1 else 0; y = b[2] if len(b) > 2 else 0
    u, d = set(), set(); kind = "seq"
    ir = op0 & 3; ir = SP if ir == 3 else ir
    alu = op != "OpLd"
    if f == "Xreg":
        s_, t = reg1(x), reg2(y); u.add(s_); d.add(t)
        if alu: u.add(t); d.add(F)
    elif f == "Yreg":
        t, s_ = reg1(x), reg2(y); u.add(s_); d.add(t)
        if alu: u.add(t); d.add(F)
    elif f in ("TXreg", "TYreg"):
        u.update((reg1(x), reg2(y))); d.add(F)
    elif f == "RegIm8":
        r = regbank(op0) | reg1(x); d.add(r)
        if alu: u.add(r); d.add(F)
    elif f == "TRegIm8":
        u.add(regbank(op0) | reg1(x)); d.add(F)
    elif f == "UnReg":
        r = regbank(op0) | reg1(x); u.add(r); d.add(r)
        if op != "OpSwp1": d.add(F)
    elif f == "RotReg":
        r = regbank(op0) | reg1(x); u.update((r, F)); d.update((r, F))
    elif f in ("UnAry", "RotAry"):
        first = reg3(x, y) if regbank(op0) else reg1(x)
        step = -1 if op in ("OpRod", "OpDid", "OpByd") else 1
        rs = count_run(first, x & 7, y >> 5, step); u.update(rs); d.update(rs); d.add(F)
        if f == "RotAry": u.add(F)
    elif f == "Mtbm":
        rs = run(regbank(op0) | reg1(x), regbank(op0) | rl1(x, y)); u.update(rs); d.update(rs); d.add(F)
    elif f in ("Xary", "TXary"):
        src = run(reg1(x), rl1(x, y)); dst = count_run(reg3(x, y), reg1(x) & 7, rl1(x, y) & 7)
        u.update(src)
        if f == "TXary": u.update(dst); d.add(F)
        else:
            d.update(dst)
            if alu: u.update(dst); d.add(F)
    elif f in ("Yary", "TYary"):
        dst = run(reg1(x), rl1(x, y)); src = count_run(reg3(x, y), reg1(x) & 7, rl1(x, y) & 7)
        u.update(src)
        if f == "TYary": u.update(dst); d.add(F)
        else:
            d.update(dst)
            if alu: u.update(dst); d.add(F)
    elif f in ("AryIm6", "TAryIm6"):
        rs = run(regbank(op0) | reg1(x), regbank(op0) | rl1(x, y))
        if f == "TAryIm6": u.update(rs); d.add(F)
        else:
            d.update(rs)
            if alu: u.update(rs); d.add(F)
    elif f == "Ldw":
        d.update(ireg_regs(op0 & 7))
    elif f == "AdwSbw":
        u.update(ireg_regs(ir)); d.update(ireg_regs(ir))
    elif f in ("StMemoReg", "StMemoIm8", "StmMemoAry", "LdRegMemo", "LdmAryMemo"):
        u.update(ireg_regs(ir)); d.update(ireg_regs(ir))
        step = -1 if op in DEC_OPS else 1
        if f == "StMemoReg": u.add(regbank(op0) | reg1(x))
        elif f == "StmMemoAry": u.update(run(regbank(op0) | reg1(x), regbank(op0) | rl1(x, y), step))
        elif f == "LdRegMemo": d.add(regbank(op0) | reg1(x))
        elif f == "LdmAryMemo": d.update(run(regbank(op0) | reg1(x), regbank(op0) | rl1(x, y), step))
    elif f in ("StImOffsReg", "StRegOffsReg", "StmImOffsAry", "StmRegOffsAry",
               "LdRegImOffs", "LdRegRegOffs", "LdmAryImOffs", "LdmAryRegOffs"):
        u.update(ireg_regs(ir))
        step = -1 if op in DEC_OPS else 1
        if f == "StImOffsReg": u.add(reg1(x))
        elif f == "StRegOffsReg": u.update((reg1(x), reg2(y)))
        elif f == "StmImOffsAry": u.update(run(reg1(x), rl1(x, y), step))
        elif f == "StmRegOffsAry": u.add(reg1(x)); u.update(count_run(reg3(x, y), reg1(x) & 7, rl1(x, y) & 7, step))
        elif f == "LdRegImOffs": d.add(reg1(x))
        elif f == "LdRegRegOffs": u.add(reg1(x)); d.add(reg2(y))
        elif f == "LdmAryImOffs": d.update(run(reg1(x), rl1(x, y), step))
        elif f == "LdmAryRegOffs": u.add(reg1(x)); d.update(count_run(reg3(x, y), reg1(x) & 7, rl1(x, y) & 7, step))
    elif f in ("Cond", "NotCond"):
        cc = op0 & 7
        always = f == "NotCond" and cc in (0, 1); never = f == "Cond" and cc in (0, 1)
        if not (always or never): u.add(F)
        if op == "Jump": kind = "seq" if never else "jmp" if always else "cjmp"
        elif op == "Call": kind = "seq" if never else "call" if always else "ccall"
        elif op == "Ijmp": u.update((reg1(x), reg2(y))); kind = "seq" if never else "ijmp" if always else "cijmp"
        else: kind = "barrier"
        if kind in ("call", "ccall"): u.update(ireg_regs(SP)); d.update(ireg_regs(SP))
    elif f in ("Rtn", "Rti"):
        kind = "rtn"; u.update(ireg_regs(SP)); d.update(ireg_regs(SP))
    elif f == "Nop":
        pass
    elif f == "PstIm8":
        pass
    elif f == "PstReg":
        u.add(regbank(op0) | reg1(x))
    elif f == "Gst":
        d.add(regbank(op0) | reg1(x))
    elif f in ("Stlem", "Stlom", "Ldlem", "Ldlom"):    # LCD transfers of a register run (a side effect: kept)
        rs = run(regbank(op0) | reg1(x), regbank(op0) | rl1(x, y))
        (u if f.startswith("St") else d).update(rs)
    elif f == "Off":
        kind = "halt"
    else:
        kind = "barrier"; u = set(ALL)
    ins.uses, ins.defs, ins.kind = frozenset(u), frozenset(d), kind


BYTE1_REG = {"RegIm8", "TRegIm8", "UnReg", "RotReg", "LdRegMemo", "StMemoReg", "PstReg", "Gst"}
BYTE2_REG = {"Xreg", "Yreg", "TXreg", "TYreg"}
RUN1 = {"LdmAryMemo", "StmMemoAry", "AryIm6", "TAryIm6"}


def rename(ins, t, x):
    """ins's bytes with register t (bank 1) renamed x, or None if its encoding can't (checked by decoding)."""
    b = bytearray(ins.b); f = ins.fetch; r = x & 0x3F
    enc1 = lambda o: ((r & 0x38) << 1) | (r & 0x07) | (o & 0x88)
    if f in BYTE1_REG and regbank(b[0]) and (regbank(b[0]) | reg1(b[1])) == t:
        b[1] = enc1(b[1])
    elif f in BYTE2_REG and not b[2] & 0x10 and reg2(b[2]) == t and (f in ("Xreg", "TXreg") or reg1(b[1]) != t):
        b[2] = ((r & 0x07) << 5) | ((r >> 3) & 0x07) | (b[2] & 0x08)
    elif f in RUN1 and regbank(b[0]) and (regbank(b[0]) | reg1(b[1])) == t and (regbank(b[0]) | rl1(b[1], b[2])) == t:
        b[1] = enc1(b[1]); b[2] = (b[2] & 0x1F) | ((r & 0x07) << 5)
    else:
        return None
    chk = Ins(); chk.pos, chk.b, chk.fetch, chk.op, chk.mnem, chk.target, chk.label = ins.pos, bytes(b), f, ins.op, ins.mnem, None, []
    e = M.TABLE[b[0] | ((b[1] >> 7) << 8)]
    if e["fetch"] != f or e["op"] != ins.op: return None
    semantics(chk)
    sub = lambda S: frozenset(x if v == t else v for v in S)
    if chk.uses != sub(ins.uses) or chk.defs != sub(ins.defs): return None
    return bytes(b)


class Seg:
    def __init__(self, a, k):
        self.a, self.k, self.items = a, k, []   # items: Ins, or ("raw", bytes), with labels attached


def decode(a, k, frozen_upto=None):
    """a's (unassembled) buffer → list of items; a.labels and a.fixups mapped onto them."""
    buf, org = a.buf, a.org
    raws = dict(a.rawspans); fix = dict(a.fixups)
    lab_at = collections.defaultdict(list)
    for n, v in a.labels.items(): lab_at[v - org].append(n)
    items, pos = [], 0
    while pos < len(buf):
        if pos in raws:
            n = raws[pos]; items.append(["raw", bytes(buf[pos:pos + n]), pos, lab_at.get(pos, [])]); pos += n; continue
        b0 = buf[pos]; b1 = buf[pos + 1] if pos + 1 < len(buf) else 0
        e = M.TABLE[b0 | ((b1 >> 7) << 8)]
        n = 1 + nbytes(e)
        ins = Ins(); ins.pos, ins.b, ins.fetch, ins.op, ins.mnem = pos, bytes(buf[pos:pos + n]), e["fetch"], e["op"], e["mnem"]
        ins.target = fix.get(pos); ins.label = lab_at.get(pos, [])
        semantics(ins)
        items.append(ins); pos += n
    assert pos == len(buf), "decoding ran past the segment's end"
    ends = set(lab_at)
    return items


PASSES = ("bounce-test", "copyprop", "coalesce", "memfwd", "dce", "ldw", "cprop", "peephole")


HOMES_B0 = (0x15, 0x2A, 0x2B, 0x3B, 0x3C, 0x3D)     # (registers nothing else touches: checked when used)
HOMES_B1 = (0x71, 0x76, 0x77, 0x7B, 0x7C, 0x7D)
SCR_B0, SCR_B1 = 0x3E, 0x7E                          # scratch for a move within one bank


def optimize(asms, frozen_end, passes=PASSES, rounds=8, promote=()):
    """asms: the segments (Asm, labels shared once merged); frozen_end: an address in asms[0] up to which nothing
    changes. Rewrites each Asm's buf / labels / fixups / rawspans, the passes again until nothing changes. Returns
    a Counter of what each pass did. promote: RAM bytes (addresses, hottest first) the program accesses only at
    constant addresses (its promise: no computed pointer reaches them), to keep in registers nothing else uses."""
    # a pass that deletes what an earlier definition makes redundant (ldw, cprop) must not share a round with one
    # that deletes definitions nothing reads (dce): each could take one of a pair, leaving neither
    groups = [tuple(p for p in passes if p not in ("ldw", "cprop", "dce")), tuple(p for p in passes if p in ("ldw", "cprop")),
              tuple(p for p in passes if p == "dce")]
    groups = [g for g in groups if g]
    total = collections.Counter(); first = True
    for r_ in range(rounds * len(groups)):
        quiet = True
        for g in groups:
            st = _optimize_once(asms, frozen_end, g, promote if first else ())
            first = False; total += st; quiet = quiet and not st
        if quiet: break
    return total


STORES = {"StMemoReg", "StMemoIm8", "StmMemoAry", "StImOffsReg", "StRegOffsReg", "StmImOffsAry", "StmRegOffsAry"}
LOADS = {"LdRegMemo", "LdmAryMemo", "LdRegImOffs", "LdRegRegOffs", "LdmAryImOffs", "LdmAryRegOffs"}


def _optimize_once(asms, frozen_end, passes, promote=()):
    labels = {}
    for a in asms: labels.update(a.labels)
    segs = [decode(a, k) for k, a in enumerate(asms)]
    frozen = lambda k, ins: k == 0 and asms[0].org + ins.pos < frozen_end
    # --- the program as one list of instructions (k, i), with label → index
    flat = [(k, i) for k, items in enumerate(segs) for i, it in enumerate(items) if isinstance(it, Ins)]
    idx = {ki: n for n, ki in enumerate(flat)}
    insl = [segs[k][i] for k, i in flat]
    at_label = {}
    for n, ins in enumerate(insl):
        for l in ins.label: at_label[l] = n
    addr_to = {asms[k].org + segs[k][i].pos: n for n, (k, i) in enumerate(flat)}
    def tgt(ins):
        if isinstance(ins.target, str): return at_label.get(ins.target)
        if ins.kind in ("jmp", "cjmp", "call", "ccall"): return addr_to.get(ins.b[1] << 8 | ins.b[2])
        return None
    nexti = [n + 1 if n + 1 < len(insl) and flat[n + 1][0] == flat[n][0] else None for n in range(len(insl))]
    # a raw span between two instructions breaks fall-through
    for n in range(len(insl) - 1):
        k, i = flat[n]
        if nexti[n] is not None and flat[n + 1][1] != i + 1: nexti[n] = None
    # --- routines: entries are call targets (and the frozen prefix's IJMP regions, every instruction a target)
    entries = sorted({tgt(ins) for ins in insl if ins.kind in ("call", "ccall")} - {None})
    ijmp_succ = {}
    ent_sorted = sorted(set(entries) | {0})
    for n, ins in enumerate(insl):
        if ins.kind in ("ijmp", "cijmp"):           # (the math library's computed jumps: anywhere in its routine)
            lo_ = max(e for e in ent_sorted if e <= n); hi_ = min([e for e in ent_sorted if e > n] + [len(insl)])
            ijmp_succ[n] = list(range(lo_, hi_))
    def succ(n):
        ins = insl[n]; t = tgt(ins); out = []
        if ins.kind in ("seq", "cjmp", "ccall", "call", "cijmp"):
            if nexti[n] is not None: out.append(nexti[n])
        if ins.kind in ("jmp", "cjmp") and t is not None: out.append(t)
        if ins.kind in ("ijmp", "cijmp"): out += ijmp_succ[n]
        return out
    # rtns reachable from each entry without following calls
    def reach(e):
        seen, st = {e}, [e]
        while st:
            n = st.pop()
            for s_ in succ(n):
                if s_ not in seen: seen.add(s_); st.append(s_)
        return seen
    rtns_of = {e: [n for n in reach(e) if insl[n].kind == "rtn"] for e in entries}
    callers = collections.defaultdict(list)          # entry → call sites
    for n, ins in enumerate(insl):
        if ins.kind in ("call", "ccall") and tgt(ins) is not None: callers[tgt(ins)].append(n)
    # --- liveness: live_in[n]; U[e] = live_in at entry e; RL[rtn] = live after the calls that reach it
    live_in = [frozenset() for _ in insl]
    rl = collections.defaultdict(frozenset)
    for it_ in range(100):
        changed = False
        for n in range(len(insl) - 1, -1, -1):
            ins = insl[n]
            if ins.kind == "barrier": out = ALL
            elif ins.kind == "rtn": out = rl[n]
            elif ins.kind == "halt": out = frozenset()
            else:
                out = frozenset().union(*[live_in[s_] for s_ in succ(n)]) if succ(n) else frozenset()
                if ins.kind in ("call", "ccall"):
                    t = tgt(ins)
                    out = out | (live_in[t] if t is not None else ALL)
            new = ins.uses | (out - ins.defs) if ins.kind not in ("call", "ccall") else ins.uses | out
            if new != live_in[n]: live_in[n] = new; changed = True
        for e in entries:
            after = frozenset().union(*[live_in[nexti[s_]] for s_ in callers[e] if nexti[s_] is not None]) if callers[e] else ALL
            for r in rtns_of[e]:
                if not after <= rl[r]: rl[r] = rl[r] | after; changed = True
        for r in [n for n, ins in enumerate(insl) if ins.kind == "rtn"]:
            if not any(r in rtns_of[e] for e in entries) and rl[r] != ALL: rl[r] = ALL; changed = True
        if not changed: break
    else:
        raise RuntimeError("liveness did not converge")
    def live_out(n):
        ins = insl[n]
        if ins.kind == "rtn": return rl[n]
        out = frozenset().union(*[live_in[s_] for s_ in succ(n)]) if succ(n) else frozenset()
        if ins.kind in ("call", "ccall"): out |= live_in[tgt(ins)] if tgt(ins) is not None else ALL
        if ins.kind == "barrier": out = ALL
        return out
    # callees' may-writes (transitively), for the index-register pass
    mdefs = {}
    def maydefs(e, stack=()):
        if e in mdefs: return mdefs[e]
        if e in stack: return ALL
        ds = set()
        for n in reach(e):
            ins = insl[n]; ds |= ins.defs
            if ins.kind == "barrier": ds |= ALL
            if ins.kind in ("call", "ccall"):
                t = tgt(ins); ds |= maydefs(t, stack + (e,)) if t is not None else ALL
        mdefs[e] = frozenset(ds); return mdefs[e]
    stats = collections.Counter()
    dead = set(); repl = {}                          # n → None (delete) / new bytes
    JINV = {}; JTAIL = set(); JCALL = {}             # jumps inverted to a new target; calls made tail jumps; jumps
                                                     # made conditional calls
    def free(n): return not frozen(*flat[n], insl[n]) if False else not (flat[n][0] == 0 and asms[0].org + insl[n].pos < frozen_end)
    # --- bounce-test
    if "bounce-test" in passes:
        TEST = {"OpAn": 0x20, "OpSb": 0x20, "OpXr": 0x20, "OpAd": 0x20, "OpOr": 0x20}
        for n in range(len(insl) - 2):
            if not all(free(m) for m in (n, n + 1, n + 2)) or nexti[n] != n + 1 or nexti[n + 1] != n + 2: continue
            a1, a2 = insl[n], insl[n + 1]
            if any(insl[m].label for m in (n + 1, n + 2)): continue
            if not (a1.fetch == "Yreg" and a1.op == "OpLd" and reg1(a1.b[1]) == 0x1D): continue
            x = reg2(a1.b[2])
            if not (a2.fetch == "Xreg" and a2.op == "OpLd" and reg1(a2.b[1]) == 0x1D): continue
            t = reg2(a2.b[2])
            m = n + 2; a3 = insl[m]
            stage = None
            if a3.fetch == "Yreg" and a3.op == "OpLd" and reg1(a3.b[1]) == 0x1C and reg2(a3.b[2]) not in (t, x) \
                    and nexti[m] == m + 1 and free(m + 1) and not insl[m + 1].label:
                stage = m; m += 1; a3 = insl[m]            # (a $1C operand staged in between)
            if a3.op not in TEST: continue
            if a3.fetch == "RegIm8" and regbank(a3.b[0]) and (regbank(a3.b[0]) | reg1(a3.b[1])) == t:
                op0 = a3.b[0] | 0x20                       # RegIm8 $1xx → TRegIm8 $12x (bank 1)
                import asm as A
                nb = bytes([op0, A._byte1_for_reg(op0, x) | 0x80, a3.b[2]])
            elif a3.fetch == "Xreg" and reg2(a3.b[2]) == t and reg1(a3.b[1]) != 0x1D:
                op0 = a3.b[0] | 0x20                       # Xreg $0xx → TXreg $02x
                import asm as A
                nb = bytes([op0, a3.b[1], A._byte2_reg2(x)])
            else: continue
            lo = live_out(m)
            if t in lo or 0x1D in lo: continue
            e = M.TABLE[nb[0] | ((nb[1] >> 7) << 8)]
            assert e["fetch"] in ("TRegIm8", "TXreg") and e["op"] == a3.op, (e, a3)
            dead.update((n, n + 1)); repl[m] = nb; stats["bounce-test"] += 1
    # --- the index registers' known values (forward; None: unknown)
    if True:
        preds = collections.defaultdict(list)
        for n in range(len(insl)):
            for s_ in succ(n): preds[s_].append(n)
        for n in range(len(insl)):                   # (after a call: from the call)
            if insl[n].kind in ("call", "ccall") and nexti[n] is not None: preds[nexti[n]].append(("c", n))
        UNK = (None, None, None, None, None, None, None, None)
        state_in = {}
        def transfer(n, st):
            ins = insl[n]; st = list(st)
            if ins.kind == "barrier": return UNK
            if ins.fetch == "Ldw":
                i = ins.b[0] & 7; st[i] = ins.target if isinstance(ins.target, str) else ins.b[1] << 8 | ins.b[2]
                return tuple(st)
            stepn = None
            if ins.fetch in ("LdmAryMemo", "StmMemoAry"):
                cnt = len(run(regbank(ins.b[0]) | reg1(ins.b[1]), regbank(ins.b[0]) | rl1(ins.b[1], ins.b[2]),
                              -1 if ins.op in DEC_OPS else 1))
                stepn = cnt if ins.op in ("PostIncw", "PreIncw") else -cnt
            elif ins.fetch in ("LdRegMemo", "StMemoReg", "StMemoIm8"):
                stepn = 1 if ins.op in ("PostIncw", "PreIncw") else -1
            elif ins.fetch == "AdwSbw":
                stepn = ins.b[1] if ins.op == "PreIncw" else -ins.b[1]
            for i in range(8):
                if ireg_regs(i) & ins.defs:
                    if stepn is not None and (ins.b[0] & 3 if (ins.b[0] & 3) != 3 else SP) == i and isinstance(st[i], int):
                        st[i] = (st[i] + stepn) & 0xFFFF
                    elif stepn is not None and (ins.b[0] & 3 if (ins.b[0] & 3) != 3 else SP) == i and isinstance(st[i], str):
                        st[i] = None
                    else: st[i] = None
            return tuple(st)
        def meet(sts):
            sts = list(sts)
            if not sts: return UNK
            return tuple(v if all(s_[i] == v for s_ in sts) else None for i, v in enumerate(sts[0]))
        out_st = {}
        order = list(range(len(insl)))
        for it_ in range(50):
            changed = False
            for n in order:
                ps = preds[n]
                ins_ = []
                for p in ps:
                    if isinstance(p, tuple):              # after a call: what the callee never writes stays
                        c = p[1]; t = tgt(insl[c]); md = maydefs(t) if t is not None else ALL
                        st = out_st.get(c, UNK)
                        ins_.append(tuple(v if not (ireg_regs(i) & md) else None for i, v in enumerate(st)))
                    elif insl[p].kind in ("call", "ccall"): continue
                    else: ins_.append(out_st.get(p, UNK))
                sin = meet(ins_) if (ins_ and n not in entries) else UNK
                if insl[n].label and n in entries: sin = UNK
                o = transfer(n, sin)
                if state_in.get(n) != sin or out_st.get(n) != o: state_in[n] = sin; out_st[n] = o; changed = True
            if not changed: break
    # callees that may store to RAM (transitively)
    mstore = {}
    def maystore(e, stack=()):
        if e in mstore: return mstore[e]
        if e in stack: return True
        r = False
        for n in reach(e):
            ins = insl[n]
            if ins.fetch in STORES or ins.kind == "barrier" or ins.fetch.startswith("Stl"): r = True
            if ins.kind in ("call", "ccall"):
                t = tgt(ins); r = r or (maystore(t, stack + (e,)) if t is not None else True)
        mstore[e] = r; return r
    import asm as A
    def touched(m): return m in dead or m in repl
    def straight(n, m):                              # n .. m one straight run: no labels inside, no branches out
        return all(nexti[j] == j + 1 and not insl[j + 1].label and insl[j].kind == "seq" for j in range(n, m))
    def ireg_of(ins): i = ins.b[0] & 3; return SP if i == 3 else i
    # --- copyprop: t <- x through $1D, then t's reads (as a bank-1 second operand) read x instead; the copy goes
    if "copyprop" in passes:
        for n in range(len(insl) - 2):
            a1, a2 = insl[n], insl[n + 1]
            if not (free(n) and free(n + 1) and not touched(n) and not touched(n + 1) and straight(n, n + 1)): continue
            if not (a1.fetch == "Yreg" and a1.op == "OpLd" and reg1(a1.b[1]) == 0x1D): continue
            if not (a2.fetch == "Xreg" and a2.op == "OpLd" and reg1(a2.b[1]) == 0x1D): continue
            x, t = reg2(a1.b[2]), reg2(a2.b[2])
            DIAG["cp pairs"] += 1
            if x == t or 0x1D in live_out(n + 1): DIAG["cp $1D live"] += 1; continue
            uses, m = [], n + 2
            while m < len(insl):
                ins = insl[m]
                if not free(m) or touched(m) or not straight(m - 1, m): break
                if t in ins.uses:
                    if ins.fetch in ("Yreg", "TXreg", "TYreg", "LdRegRegOffs") and reg2(ins.b[2]) == t and t not in ins.defs \
                            and (ins.fetch != "LdRegRegOffs"):
                        uses.append(m)
                    else: DIAG["cp stop: t read by " + ins.fetch + "/" + str(ins.op)] += 1; break
                if t in ins.defs or x in ins.defs or ins.kind != "seq":
                    DIAG["cp stop: " + ("t written" if t in ins.defs else "x written" if x in ins.defs else ins.kind)] += 1; break
                m += 1
            if not uses:
                DIAG["cp no uses"] += 1
                if x not in live_out(n + 1): DIAG["cp no uses, x dead after (coalescible)"] += 1
                continue
            if t in live_out(uses[-1]): DIAG["cp t live after"] += 1; continue
            if any(x in insl[j].defs for j in range(n + 2, uses[-1] + 1)): continue
            for j in uses:
                b = insl[j].b; repl[j] = bytes([b[0], b[1], A._byte2_reg2(x)])
            dead.update((n, n + 1)); stats["copyprop"] += 1
    # --- coalesce: t <- x through $1D with x dead after: t renamed x until t dies (straight-line), the copy goes
    if "coalesce" in passes:
        for n in range(len(insl) - 2):
            a1, a2 = insl[n], insl[n + 1]
            if not (free(n) and free(n + 1) and not touched(n) and not touched(n + 1) and straight(n, n + 1)): continue
            if not (a1.fetch == "Yreg" and a1.op == "OpLd" and reg1(a1.b[1]) == 0x1D): continue
            if not (a2.fetch == "Xreg" and a2.op == "OpLd" and reg1(a2.b[1]) == 0x1D): continue
            x, t = reg2(a1.b[2]), reg2(a2.b[2])
            if x == t or 0x1D in live_out(n + 1) or x in live_out(n + 1): continue
            m, new, ok = n + 2, {}, False
            while m < len(insl) and free(m) and not touched(m) and straight(m - 1, m):
                ins = insl[m]
                if x in ins.uses or x in ins.defs: break
                if t in ins.uses or t in ins.defs:
                    nb = rename(ins, t, x)
                    if nb is None: break
                    new[m] = nb
                if t not in live_out(m): ok = bool(new); break
                if ins.kind != "seq": break
                m += 1
            if not ok: continue
            repl.update(new); dead.update((n, n + 1)); stats["coalesce"] += 1
    def addrs(n, ins):                           # the RAM addresses an access touches (None: unknown)
            st = state_in.get(n, UNK); i = ireg_of(ins); v = st[i]
            if not isinstance(v, int): return None
            f, op = ins.fetch, ins.op
            if f in ("LdmAryMemo", "StmMemoAry"):
                cnt = len(run(regbank(ins.b[0]) | reg1(ins.b[1]), regbank(ins.b[0]) | rl1(ins.b[1], ins.b[2]),
                              -1 if op in DEC_OPS else 1))
            elif f in ("LdRegMemo", "StMemoReg", "StMemoIm8"): cnt = 1
            elif f in ("StImOffsReg", "LdRegImOffs"):
                return [(v + ins.b[2] if op == "PlusOffset" else v - ins.b[2]) & 0xFFFF]
            else: return None
            if op == "PostIncw": return [(v + k) & 0xFFFF for k in range(cnt)]
            if op == "PreIncw": return [(v + 1 + k) & 0xFFFF for k in range(cnt)]
            if op == "PostDecw": return [(v - k) & 0xFFFF for k in range(cnt)]
            if op == "PreDecw": return [(v - 1 - k) & 0xFFFF for k in range(cnt)]
            return None
    def regs_of(ins):                                # the registers a transfer moves, in address order
            f, op = ins.fetch, ins.op
            if f in ("LdmAryMemo", "StmMemoAry"):
                return run(regbank(ins.b[0]) | reg1(ins.b[1]), regbank(ins.b[0]) | rl1(ins.b[1], ins.b[2]),
                           -1 if op in DEC_OPS else 1)
            if f in ("LdRegMemo", "StMemoReg"): return [regbank(ins.b[0]) | reg1(ins.b[1])]
            if f in ("StImOffsReg", "LdRegImOffs"): return [reg1(ins.b[1])]
            return None
    # --- promote: RAM scalars into registers no instruction uses (each access a move; the program's promise: no
    #     computed pointer reaches them)
    if promote:
        used = set()
        for ins in insl: used |= ins.uses | ins.defs
        homes = [h for h in HOMES_B0 + HOMES_B1 if h not in used]
        assert SCR_B0 not in used and SCR_B1 not in used, "promotion's scratch registers in use"
        cand = [a_ for a_ in promote]
        sites = collections.defaultdict(list)
        for n, ins in enumerate(insl):
            mem = ins.fetch in STORES or ins.fetch in LOADS
            st = state_in.get(n, UNK)
            if not mem:                              # an index register read as data, pointing near one: escaped
                for i in range(8):
                    if ireg_regs(i) & ins.uses and ins.fetch not in ("AdwSbw",) and ins.kind not in ("call", "ccall", "rtn") \
                            and isinstance(st[i], int):
                        cand = [a_ for a_ in cand if not (a_ - 16 <= st[i] <= a_ + 16)]
                continue
            ad = addrs(n, ins)
            if ad is None: continue                  # (computed: the promise)
            hit = [a_ for a_ in ad if a_ in cand]
            if not hit: continue
            ok = free(n) and len(hit) == len(ad) and (regs_of(ins) is not None or ins.fetch == "StMemoIm8") \
                and ins.op in ("PostIncw", "PreIncw") \
                and ins.fetch in ("LdmAryMemo", "StmMemoAry", "LdRegMemo", "StMemoReg", "StMemoIm8")
            for a_ in hit: sites[a_].append((n, ok))
        bad = {a_ for a_, ss in sites.items() if not all(ok for _, ok in ss)}
        # an instruction touching a bad one and a good one makes both bad
        changed = True
        while changed:
            changed = False
            for a_, ss in sites.items():
                if a_ in bad: continue
                for n, _ in ss:
                    if any(b_ in bad for b_ in (addrs(n, insl[n]) or [])): bad.add(a_); changed = True; break
        chosen = [a_ for a_ in cand if a_ in sites and a_ not in bad][:len(homes)]
        home = dict(zip(chosen, homes))
        def mv(dst, src):                            # dst <- src, any banks (scratch for a same-bank move)
            if src < 0x40 and dst >= 0x40: return bytes([0x54, A._byte1_reg1(src, True), A._byte2_reg2(dst)])
            if src >= 0x40 and dst < 0x40: return bytes([0x5C, A._byte1_reg1(dst, True), A._byte2_reg2(src)])
            if src < 0x40: return mv(SCR_B1, src) + mv(dst, SCR_B1)
            return mv(SCR_B0, src) + mv(dst, SCR_B0)
        for a_ in chosen:
            for n, _ in sites[a_]:
                if n in repl or n in dead: continue
                ins = insl[n]; ad = addrs(n, ins); rs = regs_of(ins); nb = b""
                if any(x_ not in home for x_ in ad): continue
                if ins.fetch == "StMemoIm8":
                    h = home[ad[0]]
                    nb = bytes([0x56 if h >= 0x40 else 0x5E, A._byte1_for_reg(0x56 if h >= 0x40 else 0x5E, h) | 0x80, ins.b[1]])
                else:
                    for x_, r in zip(ad, rs):
                        nb += mv(r, home[x_]) if ins.fetch in LOADS else mv(home[x_], r)
                i = ireg_of(ins)
                if ireg_regs(i) & live_out(n):        # its pointer step still wanted: ADW I, n
                    nb += bytes([0x48 | (i & 3), len(ad)])
                repl[n] = nb; stats["promote"] += 1
        stats["promoted bytes"] += len(chosen)
        PROMOTED.clear(); PROMOTED.update({a_: h for a_, h in home.items()})
    # --- memfwd: which registers hold which RAM bytes (forward); a one-byte load of one held becomes a move
    if "memfwd" in passes:
        def mtransfer(n, facts):
            ins = insl[n]; facts = dict(facts)
            if ins.kind == "barrier": return {}
            if ins.kind in ("call", "ccall", "rtn"):
                t = tgt(ins) if ins.kind != "rtn" else None
                if ins.kind == "rtn" or t is None or maystore(t): return {}
                md = maydefs(t)                      # (the call's own push: the stack page)
                return {a_: r for a_, r in facts.items() if r not in md and a_ < 0x5F00}
            ad = addrs(n, ins) if (ins.fetch in STORES or ins.fetch in LOADS) else None
            if ins.fetch in STORES:
                if ad is None: return {}
                for a_ in ad: facts.pop(a_, None)
            facts = {a_: r for a_, r in facts.items() if r not in ins.defs}
            rs = regs_of(ins) if ad is not None else None
            if rs is not None and ins.fetch != "StMemoIm8":
                for a_, r in zip(ad, rs):
                    if ins.fetch in LOADS or r not in ins.defs: facts[a_] = r
            return facts
        min_ = {}; mout = {}
        for it_ in range(50):
            changed = False
            for n in range(len(insl)):
                ps = []
                for p in preds[n]:
                    if isinstance(p, tuple):
                        c = p[1]; t = tgt(insl[c])
                        if t is None or maystore(t): ps.append({}); continue
                        md = maydefs(t); ps.append({a_: r for a_, r in mout.get(c, {}).items() if r not in md})
                    elif insl[p].kind in ("call", "ccall"): continue
                    else: ps.append(mout.get(p))
                if n in entries or not ps or any(q is None for q in ps):
                    fin = {} if (n in entries or not ps) else None
                    if fin is None:                     # (a predecessor not yet visited: optimistic start)
                        known = [q for q in ps if q is not None]
                        fin = {a_: r for a_, r in known[0].items() if all(q.get(a_) == r for q in known)} if known else {}
                else:
                    fin = {a_: r for a_, r in ps[0].items() if all(q.get(a_) == r for q in ps)}
                o = mtransfer(n, fin)
                if min_.get(n) != fin or mout.get(n) != o: min_[n] = fin; mout[n] = o; changed = True
            if not changed: break
        for n, ins in enumerate(insl):
            if not free(n) or touched(n) or ins.fetch not in ("LdmAryMemo", "LdRegMemo"): continue
            rs = regs_of(ins); ad = addrs(n, ins)
            DIAG["mf loads"] += 1
            if rs is None or ad is None or len(rs) != 1: DIAG["mf unknown/multi"] += 1; continue
            r = min_.get(n, {}).get(ad[0])
            if r is None: DIAG["mf no fact"] += 1; continue
            if ireg_regs(ireg_of(ins)) & live_out(n): DIAG["mf pointer live"] += 1; continue        # (its pointer step is needed)
            d_ = rs[0]
            if r == d_: nb = b""
            elif r < 0x40 and d_ >= 0x40: nb = bytes([0x54, A._byte1_reg1(r, True), A._byte2_reg2(d_)])
            elif r >= 0x40 and d_ < 0x40: nb = bytes([0x5C, A._byte1_reg1(d_, True), A._byte2_reg2(r)])
            elif r >= 0x40 and d_ >= 0x40 and 0x1D not in live_out(n):
                nb = bytes([0x5C, A._byte1_reg1(0x1D, True), A._byte2_reg2(r), 0x54, A._byte1_reg1(0x1D, True), A._byte2_reg2(d_)])
            else: continue
            if nb: repl[n] = nb
            else: dead.add(n)
            stats["memfwd"] += 1
    # --- dce: an instruction whose only effects are register / flag writes no one reads
    if "dce" in passes:
        for n, ins in enumerate(insl):
            if not free(n) or touched(n) or ins.kind != "seq" or not ins.defs: continue
            if ins.fetch in STORES or ins.fetch.startswith(("Pst", "Stl", "Block", "Gst", "Ldl")) or ins.fetch in ("Off", "Nop"): continue
            if ins.defs & live_out(n): continue
            dead.add(n); stats["dce"] += 1
    # --- cprop: registers' known constants and the carry (forward, per edge: a branch on C knows C each way); a load
    #     of a constant a register holds, a carry clear (AN r, $FF / BYU scratch before a rotate) with C known 0: gone
    if "cprop" in passes:
        C_CLEAR = {"OpAn", "OpXr", "OpBit", "OpByu", "OpByd", "OpDiu", "OpDid"}
        C_SET = {"OpOr", "OpNa", "OpInv"}
        def ctransfer(n, st):
            ins = insl[n]
            if ins.kind == "barrier" or st is None: return {}
            if ins.kind in ("call", "ccall"):
                t = tgt(ins); md = maydefs(t) if t is not None else ALL
                return {r: v for r, v in st.items() if r not in md and r != F}
            o = {r: v for r, v in st.items() if r not in ins.defs}
            if ins.fetch == "RegIm8" and ins.op == "OpLd": o[regbank(ins.b[0]) | reg1(ins.b[1])] = ins.b[2]
            elif ins.fetch == "AryIm6" and ins.op == "OpLd":
                for r in run(regbank(ins.b[0]) | reg1(ins.b[1]), regbank(ins.b[0]) | rl1(ins.b[1], ins.b[2])): o[r] = (ins.b[2] & 0x1F) | ((~ins.b[1] << 2) & 0x20)
            elif ins.fetch == "UnReg" and ins.op in ("OpByu", "OpByd"): o[regbank(ins.b[0]) | reg1(ins.b[1])] = 0
            if F in ins.defs:
                if ins.op in C_CLEAR and ins.fetch in ("RegIm8", "TRegIm8", "Xreg", "Yreg", "TXreg", "TYreg", "UnReg", "UnAry"): o[F] = 0
                elif ins.op in C_SET and ins.fetch in ("RegIm8", "TRegIm8", "Xreg", "Yreg", "TXreg", "TYreg", "UnReg"): o[F] = 1
            return o
        def edge(n, s_, o):                          # the state along n → s_ (a branch on C: C known)
            ins = insl[n]
            if ins.kind == "cjmp" and (ins.b[0] & 7) == 7 and o is not None:
                taken = s_ == tgt(ins) and s_ != nexti[n]
                if s_ == tgt(ins) or s_ == nexti[n]:
                    c = (1 if ins.fetch == "Cond" else 0) if taken else (0 if ins.fetch == "Cond" else 1)
                    o = dict(o); o[F] = c
            return o
        cin, cout = {}, {}
        for it_ in range(60):
            changed = False
            for n in range(len(insl)):
                ps = []
                for p in preds[n]:
                    if isinstance(p, tuple):
                        c_ = p[1]; t = tgt(insl[c_]); md = maydefs(t) if t is not None else ALL
                        o = cout.get(c_); ps.append(None if o is None else {r: v for r, v in o.items() if r not in md and r != F})
                    elif insl[p].kind in ("call", "ccall"): continue
                    else: ps.append(edge(p, n, cout.get(p)))
                if n in entries or not ps: sin = {}
                else:
                    known = [q for q in ps if q is not None]
                    sin = {r: v for r, v in known[0].items() if all(q.get(r) == v for q in known)} if known else None
                o = ctransfer(n, sin) if sin is not None else None
                if cin.get(n, "x") != sin or cout.get(n, "x") != o: cin[n] = sin; cout[n] = o; changed = True
            if not changed: break
        for n, ins in enumerate(insl):
            if not free(n) or n in dead or n in repl: continue
            st = cin.get(n) or {}
            if ins.fetch == "RegIm8" and ins.op == "OpLd" and st.get(regbank(ins.b[0]) | reg1(ins.b[1])) == ins.b[2]:
                if CPLIM[0] <= 0: continue
                CPLIM[0] -= 1; CPLOG.append((flat[n][0], asms[flat[n][0]].org + ins.pos, ins.b.hex()))
                dead.add(n); stats["cprop ld"] += 1; continue
            nx = nexti[n]
            if st.get(F) == 0 and nx is not None and insl[nx].fetch in ("RotReg", "RotAry") and not insl[nx].label:
                if (ins.fetch == "RegIm8" and ins.op == "OpAn" and ins.b[2] == 0xFF) or \
                        (ins.fetch == "UnReg" and ins.op == "OpByu" and not ((ins.defs - {F}) & live_out(n))):
                    dead.add(n); stats["cprop clc"] += 1
    # --- peephole: cheaper forms (an external-ROM instruction costs 2 cycles a byte to fetch, then its own)
    if "peephole" in passes:
        def enc(f_):
            tmp = A.Asm(0); f_(tmp); return bytes(tmp.buf)
        def dec(bb):
            i_ = Ins(); e = M.TABLE[bb[0] | ((bb[1] >> 7) << 8)]
            i_.pos, i_.b, i_.fetch, i_.op, i_.mnem, i_.target, i_.label = 0, bb, e["fetch"], e["op"], e["mnem"], None, []
            semantics(i_); return i_
        def ok(m): return free(m) and not touched(m)
        def r1b(ins): return regbank(ins.b[0]) | reg1(ins.b[1])
        def is_jump(ins, uncond=None):
            if ins.op != "Jump": return False
            u_ = ins.fetch == "NotCond" and (ins.b[0] & 7) in (0, 1)
            return u_ if uncond is True else (not u_ and ins.kind == "cjmp") if uncond is False else ins.kind in ("jmp", "cjmp")
        for n in range(len(insl)):
            ins = insl[n]
            if not ok(n): continue
            nx = nexti[n]
            # ld r, k; ld r + 1, k (k < 64, one bank, one group) → LDM fill
            if ins.fetch == "RegIm8" and ins.op == "OpLd" and nx is not None and ok(nx) and not insl[nx].label:
                i2 = insl[nx]
                if i2.fetch == "RegIm8" and i2.op == "OpLd" and i2.b[2] == ins.b[2] < 64 and regbank(i2.b[0]) == regbank(ins.b[0]):
                    r_, r2 = r1b(ins), r1b(i2)
                    if r2 == nextreg(r_, 1) and r_ & 7 != 7:
                        nb = enc(lambda t_: t_.ldm_fill(r_, r2, ins.b[2])); d_ = dec(nb)
                        if d_.fetch == "AryIm6" and d_.op == "OpLd" and d_.defs == {r_, r2}:
                            repl[n] = nb; dead.add(nx); stats["peep fill"] += 1; continue
            # a run of moves (one direction) between consecutive, aligned registers → one array move (LDM: 6 + 4 n
            # cycles, not 10 n)
            if ins.fetch in ("Xreg", "Yreg") and ins.op == "OpLd":
                def mvpair(i_):
                    if i_.fetch == "Xreg": return reg2(i_.b[2]), reg1(i_.b[1])      # dst (bank 1), src (bank 0)
                    return reg1(i_.b[1]), reg2(i_.b[2])                              # dst (bank 0), src (bank 1)
                d0_, s0_ = mvpair(ins)
                if (d0_ & 7) == (s0_ & 7) and 0x1D not in (d0_, s0_):
                    runm = [n]; m = n
                    while len(runm) < 8:
                        m2 = nexti[m]
                        if m2 is None or not ok(m2) or insl[m2].label or insl[m2].fetch != ins.fetch or insl[m2].op != "OpLd": break
                        d2_, s2_ = mvpair(insl[m2])
                        if d2_ != d0_ + len(runm) or s2_ != s0_ + len(runm) or (d2_ & 7) == 0: break
                        runm.append(m2); m = m2
                    if len(runm) >= 2:
                        k_ = len(runm)
                        if ins.fetch == "Xreg": x1, x2 = A._xy_for_aluarr(d0_, s0_, k_); nb = bytes([0x55, x1 | 0x80, x2])
                        else: x1, x2 = A._xy_for_aluarr(s0_, d0_, k_); nb = bytes([0x5D, x1 | 0x80, x2])
                        d_ = dec(nb)
                        want_u = frozenset().union(*[insl[j].uses for j in runm]); want_d = frozenset().union(*[insl[j].defs for j in runm])
                        if d_.fetch == ("Xary" if ins.fetch == "Xreg" else "Yary") and d_.op == "OpLd" and d_.uses == want_u and d_.defs == want_d:
                            repl[n] = nb; dead.update(runm[1:]); stats["peep movm"] += 1; continue
            # ld r, 0 → BYU r (2 bytes), the flags dead
            if ins.fetch == "RegIm8" and ins.op == "OpLd" and ins.b[2] == 0 and F not in live_out(n):
                r_ = r1b(ins); nb = enc(lambda t_: t_.byu(r_)); d_ = dec(nb)
                if d_.fetch == "UnReg" and d_.op == "OpByu" and d_.defs == {r_, F}:
                    repl[n] = nb; stats["peep zero"] += 1; continue
            # clc (AN r, $FF) right before a rotate (which reads only C) → BYU on a dead scratch
            if ins.fetch == "RegIm8" and ins.op == "OpAn" and ins.b[2] == 0xFF and nx is not None \
                    and insl[nx].fetch in ("RotReg", "RotAry") and not insl[nx].label:
                for sc in (SCR_B1, SCR_B0):
                    if sc not in live_out(n) and sc not in insl[nx].uses:
                        nb = enc(lambda t_: t_.byu(sc)); repl[n] = nb; stats["peep clc"] += 1; break
                if n in repl: continue
            # op lo, m; jump past on (no) carry; op hi, +-1 → a 16-bit add / sub of D (|D| < 64): ADM / SBM imm
            if ins.fetch == "RegIm8" and ins.op in ("OpAd", "OpSb") and nx is not None and ok(nx) and is_jump(insl[nx], False) \
                    and nexti[nx] is not None and ok(nexti[nx]) and not insl[nx].label and not insl[nexti[nx]].label:
                j_, h_ = insl[nx], insl[nexti[nx]]; lo = r1b(ins)
                after = nexti[nexti[nx]]
                if h_.fetch == "RegIm8" and h_.op in ("OpAd", "OpSb") and r1b(h_) == nextreg(lo, 1) and lo & 7 != 7 \
                        and regbank(h_.b[0]) == regbank(ins.b[0]) and after is not None and tgt(j_) == after and (j_.b[0] & 7) == 7:
                    m_ = ins.b[2]; hd = (1 if h_.b[2] == 1 else -1 if h_.b[2] == 0xFF else 0) * (1 if h_.op == "OpAd" else -1)
                    skip_c = j_.fetch == "Cond"           # jump on C set, else on C clear
                    D = None
                    if ins.op == "OpAd" and not skip_c and hd == 1: D = m_
                    if ins.op == "OpSb" and skip_c and hd == 1: D = 256 - m_
                    if ins.op == "OpSb" and not skip_c and hd == -1: D = -m_
                    if ins.op == "OpAd" and skip_c and hd == -1: D = m_ - 256
                    if D is not None and 0 < abs(D) < 64 and F not in live_in[after]:
                        nb = enc(lambda t_: (t_.adm_i if D > 0 else t_.sbm_i)(lo, nextreg(lo, 1), abs(D))); d_ = dec(nb)
                        if d_.fetch == "AryIm6" and d_.op == ("OpAd" if D > 0 else "OpSb") and d_.defs == {lo, nextreg(lo, 1), F}:
                            repl[n] = nb; dead.update((nx, nexti[nx])); stats["peep add16"] += 1; continue
            # ld r, k; LDW i, X; STM (+I) r → LDW i, X; ST (+I) #k, r dead after
            if ins.fetch == "RegIm8" and ins.op == "OpLd" and nx is not None and ok(nx) and insl[nx].fetch == "Ldw" \
                    and nexti[nx] is not None and ok(nexti[nx]) and not insl[nx].label and not insl[nexti[nx]].label:
                s_ = insl[nexti[nx]]; r_ = r1b(ins)
                if s_.fetch == "StmMemoAry" and s_.op == "PreIncw" and r1b(s_) == r_ == regbank(s_.b[0]) | rl1(s_.b[1], s_.b[2]) \
                        and (s_.b[0] & 3) == (insl[nx].b[0] & 7) and r_ not in live_out(nexti[nx]):
                    nb = enc(lambda t_: t_.st_imm(s_.b[0] & 3, ins.b[2], "inc")); d_ = dec(nb)
                    if d_.fetch == "StMemoIm8":
                        dead.add(n); repl[nexti[nx]] = nb; stats["peep st-imm"] += 1; continue
            # two adjacent one-register LDM / STM, consecutive registers → one two-register transfer
            if ins.fetch in ("LdmAryMemo", "StmMemoAry") and ins.op in ("PostIncw", "PreIncw") and nx is not None and ok(nx) \
                    and not insl[nx].label and insl[nx].b[0] == ins.b[0] and insl[nx].fetch == ins.fetch:
                i2 = insl[nx]; a_, b_ = r1b(ins), r1b(i2)
                if a_ == regbank(ins.b[0]) | rl1(ins.b[1], ins.b[2]) and b_ == regbank(i2.b[0]) | rl1(i2.b[1], i2.b[2]) \
                        and b_ == nextreg(a_, 1) and a_ & 7 != 7:
                    bk = regbank(ins.b[0]) != 0; ir_ = ins.b[0] & 3
                    nb = enc(lambda t_: (t_.ldm if ins.fetch == "LdmAryMemo" else t_.stm)(a_, b_, ireg=ir_, bank1=bk)); d_ = dec(nb)
                    if d_.fetch == ins.fetch and d_.op == ins.op and d_.uses == ins.uses | i2.uses and d_.defs == ins.defs | i2.defs:
                        repl[n] = nb; dead.add(nx); stats["peep ldm2"] += 1; continue
            # cal X; rtn → jmp X (X returns to our caller); the rtn stays if something jumps to it
            if ins.kind == "call" and nx is not None and insl[nx].kind == "rtn" and isinstance(ins.target, str):
                pass                                     # (handled at emission: needs the fixup kept)
            # jcc L1; jmp L2; L1: → j(not cc) L2
            if is_jump(ins, False) and nx is not None and ok(nx) and is_jump(insl[nx], True) and not insl[nx].label \
                    and nexti[nx] is not None and tgt(ins) == nexti[nx] and isinstance(insl[nx].target, str):
                JINV[n] = insl[nx].target; dead.add(nx); stats["peep jinv"] += 1; continue
            # jmp to the next instruction
            if is_jump(ins, True) and nx is not None and tgt(ins) == nx:
                dead.add(n); stats["peep jnext"] += 1; continue
            # jcc L; cal X; L: → cal(not cc) X
            if is_jump(ins, False) and nx is not None and ok(nx) and not insl[nx].label and insl[nx].kind == "call" \
                    and (insl[nx].b[0] & 7) in (0, 1) and isinstance(insl[nx].target, str) and nexti[nx] is not None \
                    and tgt(ins) == nexti[nx]:
                op0 = (ins.b[0] ^ 0x08) - 0x10; e = M.TABLE[op0]
                if e["op"] == "Call" and e["fetch"] in ("Cond", "NotCond") and (op0 & 7) == (ins.b[0] & 7):
                    JCALL[n] = (op0, insl[nx].target); dead.add(nx); stats["peep ccall"] += 1; continue
        for n in range(len(insl) - 1):                   # cal X; rtn → jmp X
            ins = insl[n]
            if ok(n) and ins.kind == "call" and (ins.b[0] & 7) in (0, 1) and nexti[n] is not None \
                    and insl[nexti[n]].kind == "rtn" and isinstance(ins.target, str):
                JTAIL.add(n); stats["peep tail"] += 1
    if "ldw" in passes:
        for n, ins in enumerate(insl):
            if ins.fetch == "Ldw" and free(n) and n not in dead and n not in repl:
                i = ins.b[0] & 7
                v = ins.target if isinstance(ins.target, str) else ins.b[1] << 8 | ins.b[2]
                if state_in.get(n, UNK)[i] == v and v is not None:
                    dead.add(n); stats["ldw"] += 1
    # --- re-emit every segment (the frozen prefix unchanged in place)
    for k, (a, items) in enumerate(zip(asms, segs)):
        buf = bytearray(); labs = {}; fixups = []; raws = []
        for i, it in enumerate(items):
            here = len(buf)
            if isinstance(it, Ins):
                n = idx[(k, i)]
                for l in it.label:
                    labs[l] = a.org + here
                if n in dead:
                    continue
                b = repl.get(n, it.b)
                if n in repl and isinstance(it.target, str): raise AssertionError("rewrote a fixup's instruction")
                if n in JCALL:                           # (jcc → cal(not cc), to the call's target)
                    b = bytes([JCALL[n][0], 0, 0]); fixups.append((here, JCALL[n][1]))
                elif n in JINV:                          # (jcc → j(not cc), to the jump's target)
                    b = bytes([it.b[0] ^ 0x08, 0, 0]); fixups.append((here, JINV[n]))
                elif n in JTAIL:                         # (CAL → JMP: $70, NotCond condition 0)
                    b = bytes([0x70, 0, 0]); fixups.append((here, it.target))
                elif isinstance(it.target, str) and n not in repl: fixups.append((here, it.target))
                buf += b
            else:
                for l in it[3]: labs[l] = a.org + here
                raws.append((here, len(it[1]))); buf += it[1]
        for l, v in a.labels.items():                # (labels at the very end of a segment)
            if l not in labs: labs[l] = a.org + len(buf) if v - a.org >= len(a.buf) else None
        assert all(v is not None for v in labs.values())
        if k == 0:                                   # the frozen prefix stays where it was
            for l, v in a.labels.items():
                if v < frozen_end: assert labs[l] == v, (l, hex(v), hex(labs[l]))
        a.buf, a.labels, a.fixups, a.rawspans = buf, labs, fixups, raws
    return stats

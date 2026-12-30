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
    elif f == "Off":
        kind = "halt"
    else:
        kind = "barrier"; u = set(ALL)
    ins.uses, ins.defs, ins.kind = frozenset(u), frozenset(d), kind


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


def optimize(asms, frozen_end, passes=("bounce-test", "ldw"), verbose=False):
    """asms: the segments (Asm, labels shared once merged); frozen_end: an address in asms[0] up to which nothing
    changes. Rewrites each Asm's buf / labels / fixups / rawspans. Returns a Counter of what each pass did."""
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
    # --- ldw: forward, the index registers' known values (None: unknown)
    if "ldw" in passes:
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
                if isinstance(it.target, str) and n not in repl: fixups.append((here, it.target))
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

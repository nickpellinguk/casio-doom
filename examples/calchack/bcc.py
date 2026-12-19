"""A small compiler from a byte-sized subset of Python to minibox's VM (examples/minibox/vm.py).

The subset: module-level functions (parameters and locals are static; locals of functions that are
never active together share storage), global byte and word variables, RAM arrays and ROM tables
indexed by a byte, the 2D MAP[y][x] (through row tables), if / while / for i in range(a, b[, -1]),
break, continue, return [expr], and calls as statements, as `x = f(...)` or as an `if` condition.
Expressions: constants, names, subscripts, + and -, & 127, | 128 and // 2, all on bytes (mod 256).
Comparisons are unsigned; a word variable can be compared with a constant, and += / -= a byte.
Builtins: putc(c), cls(), key() (as `k = key()`).
"""
import ast
from vm import Prog


class Compiler:
    def __init__(self, src, base, consts, arrays, words=(), globals_=(), rom=None, map2d=None, ntemps=6, natives=None, mapops=None):
        self.mapops = mapops or {}         # 2D name -> (get op, set op): native MAP access
        self.natives = natives or {}       # name -> (opcode name, returns a value): VM instructions taking variables
        self.tree = ast.parse(src)
        self.p = Prog(base); self.consts = dict(consts); self.arrays = dict(arrays)
        self.words = set(words); self.rom = rom or {}; self.map2d = map2d
        self.n = 0; self.loops = []
        self.vars = {}
        for w in words:
            self.vars[w] = self.p.var(w, 2); self.vars[w + "_lo"] = self.vars[w]; self.vars[w + "_hi"] = self.vars[w] + 1
        for g in globals_: self.vars[g] = self.p.var(g)
        self.RV = self.p.var("@rv"); self.PTR = self.p.var("@ptr", 2); self.MP = self.p.var("@mp", 2)
        self.temps = [self.p.var(f"@t{i}") for i in range(ntemps)]
        self.funcs = {f.name: f for f in self.tree.body if isinstance(f, ast.FunctionDef)}
        self.layout()

    # ------------------------------------------------------------ storage
    def names_in(self, f):
        out = [a.arg for a in f.args.args]
        for node in ast.walk(f):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id not in out:
                out.append(node.id)
        return [n for n in out if n not in self.vars and n not in self.consts and n not in self.arrays]

    def calls_of(self, f):
        return {n.func.id for n in ast.walk(f) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in self.funcs}

    def layout(self):
        """Locals overlay: a function's frame starts after the deepest frame of any function calling it."""
        locs = {k: self.names_in(f) for k, f in self.funcs.items()}
        start = {k: 0 for k in self.funcs}
        for _ in range(len(self.funcs) + 1):
            for k, f in self.funcs.items():
                for c in self.calls_of(f): start[c] = max(start[c], start[k] + len(locs[k]))
        size = max([start[k] + len(locs[k]) for k in self.funcs] + [0])
        base = self.p._next if hasattr(self.p, "_next") else 0
        assert base + size <= 128, f"out of variables: {base} globals + {size} locals"
        self.p._next = base + size
        self.local = {k: {n: base + start[k] + i for i, n in enumerate(locs[k])} for k in self.funcs}
        self.nvars = base + size

    def var(self, name):
        if self.fn and name in self.local[self.fn]: return self.local[self.fn][name]
        if name in self.vars: return self.vars[name]
        raise NameError(f"{self.fn}: unknown variable {name}")

    def L(self, tag="L"):
        self.n += 1; return f"{tag}{self.n}"

    def temp(self, used):
        for t in self.temps:
            if t not in used: return t
        raise RuntimeError("out of temps")

    # ------------------------------------------------------------ expressions
    def is_const(self, e):
        return isinstance(e, ast.Constant) or (isinstance(e, ast.Name) and e.id in self.consts) or \
            (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and self.is_const(e.operand)) or \
            (isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)) and self.is_const(e.left) and self.is_const(e.right))

    def cval(self, e):
        if isinstance(e, ast.Constant): v = e.value if not isinstance(e.value, str) else ord(e.value)
        elif isinstance(e, ast.Name): v = self.consts[e.id]
        elif isinstance(e, ast.UnaryOp): v = -self.cval(e.operand)
        else: v = self.cval(e.left) + self.cval(e.right) if isinstance(e.op, ast.Add) else self.cval(e.left) - self.cval(e.right)
        return v

    def mentions(self, e, v):
        return any(isinstance(n, ast.Name) and n.id not in self.consts and n.id not in self.arrays
                   and self.var_or_none(n.id) == v for n in ast.walk(e))

    def var_or_none(self, name):
        try: return self.var(name)
        except NameError: return None

    def simple(self, e, used):
        """A var holding e's value (the variable itself for a plain name), and the used set grown."""
        if isinstance(e, ast.Name) and e.id not in self.consts:
            return self.var(e.id), used
        t = self.temp(used); self.eval(e, t, used | {t}); return t, used | {t}

    def eval(self, e, dst, used=frozenset()):
        p = self.p; used = set(used) | {dst}
        if self.is_const(e): p.LDI(dst, self.cval(e) & 0xFF); return
        if isinstance(e, ast.Name):
            v = self.var(e.id)
            if v != dst: p.MOV(dst, v)
            return
        if isinstance(e, ast.Subscript):
            if isinstance(e.value, ast.Subscript):                   # MAP[y][x]
                ty, used = self.simple(e.value.slice, used); tx, used = self.simple(e.slice, used)
                if e.value.value.id in self.mapops: p.op(self.mapops[e.value.value.id][0], dst, ty, tx); return
                lo, hi = self.map2d[e.value.value.id]
                p.LDP(self.PTR, lo); p.LDB(self.MP, self.PTR, ty); p.LDP(self.PTR, hi); p.LDB(self.MP + 1, self.PTR, ty)
                p.LDB(dst, self.MP, tx); return
            ti, used = self.simple(e.slice, used)
            p.LDP(self.PTR, self.base(e.value.id)); p.LDB(dst, self.PTR, ti); return
        if isinstance(e, ast.BinOp):
            if isinstance(e.op, (ast.Add, ast.Sub)):
                if self.mentions(e.right, dst) and not self.is_const(e.right):
                    t = self.temp(used); self.eval(e, t, used); p.MOV(dst, t); return
                self.eval(e.left, dst, used)
                if self.is_const(e.right):
                    c = self.cval(e.right); c = c if isinstance(e.op, ast.Add) else -c
                    if c & 0xFF: p.ADDI(dst, c & 0xFF)
                else:
                    tr, _ = self.simple(e.right, used)
                    (p.ADD if isinstance(e.op, ast.Add) else p.SUB)(dst, tr)
                return
            if isinstance(e.op, ast.BitAnd) and self.cval(e.right) == 127:
                self.eval(e.left, dst, used); k = self.L(); p.CMPI(dst, 128); p.JC(k); p.ADDI(dst, 128); p.label(k); return
            if isinstance(e.op, ast.BitOr) and self.cval(e.right) == 128:
                self.eval(e.left, dst, used); k = self.L(); p.CMPI(dst, 128); p.JNC(k); p.ADDI(dst, 128); p.label(k); return
            if isinstance(e.op, ast.FloorDiv) and self.cval(e.right) == 2:
                t = self.temp(used); self.eval(e.left, t, used | {t}); p.LDI(dst, 0)
                top, end = self.L(), self.L()
                p.label(top); p.CMPI(t, 2); p.JC(end); p.ADDI(t, 254); p.ADDI(dst, 1); p.JMP(top); p.label(end); return
        raise SyntaxError(f"{self.fn}: can't compile {ast.dump(e)}")

    def base(self, name):
        return self.arrays[name] if name in self.arrays else self.rom[name]

    # ------------------------------------------------------------ conditions
    def cond(self, e, label, when):
        """Jump to label if e's truth == when; otherwise fall through."""
        p = self.p
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not): return self.cond(e.operand, label, not when)
        if isinstance(e, ast.BoolOp):
            isand = isinstance(e.op, ast.And)
            if isand != when:                  # and/False or or/True: any part decides
                for v in e.values: self.cond(v, label, when)
            else:
                skip = self.L()
                for v in e.values[:-1]: self.cond(v, skip, not when)
                self.cond(e.values[-1], label, when); p.label(skip)
            return
        if isinstance(e, ast.Compare):
            assert len(e.ops) == 1, "one comparison at a time"
            a, op, b = e.left, e.ops[0], e.comparators[0]
            if isinstance(a, ast.Name) and a.id in self.words:
                return self.cond_word(self.var(a.id), op, self.cval(b), label, when)
            if isinstance(op, (ast.Gt, ast.LtE)):
                if self.is_const(b):
                    c = self.cval(b)
                    if c >= 255:
                        if isinstance(op, ast.LtE) == when: p.JMP(label)
                        return
                    b = ast.Constant(c + 1); op = ast.GtE() if isinstance(op, ast.Gt) else ast.Lt()
                else:
                    a, b = b, a; op = ast.Lt() if isinstance(op, ast.Gt) else ast.GtE()
            ta, used = self.simple(a, set())
            if self.is_const(b): p.CMPI(ta, self.cval(b) & 0xFF)
            else: tb, _ = self.simple(b, used); p.CMP(ta, tb)
            jt = {ast.Eq: p.JZ, ast.NotEq: p.JNZ, ast.Lt: p.JC, ast.GtE: p.JNC}
            jf = {ast.Eq: p.JNZ, ast.NotEq: p.JZ, ast.Lt: p.JNC, ast.GtE: p.JC}
            (jt if when else jf)[type(op)](label); return
        if isinstance(e, ast.Call):
            self.call(e); t = self.RV
        else: t, _ = self.simple(e, set())
        p.CMPI(t, 0); (p.JNZ if when else p.JZ)(label)

    def cond_word(self, v, op, c, label, when):
        p = self.p; hi, lo = c >> 8 & 0xFF, c & 0xFF
        if isinstance(op, (ast.Eq, ast.NotEq)):
            eq = isinstance(op, ast.Eq) == when            # jump when equal?
            if eq:
                skip = self.L(); p.CMPI(v + 1, hi); p.JNZ(skip); p.CMPI(v, lo); p.JZ(label); p.label(skip)
            else:
                p.CMPI(v + 1, hi); p.JNZ(label); p.CMPI(v, lo); p.JNZ(label)
            return
        assert isinstance(op, (ast.Lt, ast.GtE))
        less = isinstance(op, ast.Lt) == when              # jump when v < c?
        skip = self.L()
        p.CMPI(v + 1, hi)
        if less: p.JC(label); p.JNZ(skip); p.CMPI(v, lo); p.JC(label)
        else: p.JC(skip); p.JNZ(label); p.CMPI(v, lo); p.JNC(label)
        p.label(skip)

    # ------------------------------------------------------------ statements
    def call(self, e):
        p = self.p; name = e.func.id
        if name == "putc": t, _ = self.simple(e.args[0], set()); p.PUTC(t); return
        if name == "cls": p.CLS(); return
        if name in self.natives:
            op, _ = self.natives[name]; vs, used = [], set()
            for a in e.args: v, used = self.simple(a, used); vs.append(v)
            p.op(op, *vs); return
        f = self.funcs[name]
        assert len(e.args) == len(f.args.args), name
        for a, prm in zip(e.args, f.args.args):
            self.eval(a, self.local[name][prm.arg])
        p.CALL("f_" + name)

    def store(self, target, e):
        p = self.p
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "key":
            assert isinstance(target, ast.Name); p.KEY(self.var(target.id)); return
        if isinstance(e, ast.Call) and e.func.id in self.natives:
            op, _ = self.natives[e.func.id]; vs, used = [], set()
            for a in e.args: v, used = self.simple(a, used); vs.append(v)
            p.op(op, self.var(target.id), *vs); return
        if isinstance(e, ast.Call):
            self.call(e); src = ast.Name("@rv")
            self.vars["@rv"] = self.RV; e = src
        if isinstance(target, ast.Name):
            if target.id in self.words:
                v = self.var(target.id); c = self.cval(e); p.LDI(v, c & 0xFF); p.LDI(v + 1, c >> 8 & 0xFF); return
            self.eval(e, self.var(target.id)); return
        if isinstance(target.value, ast.Subscript):          # MAP[y][x] = e
            tv, used = self.simple(e, set())
            ty, used = self.simple(target.value.slice, used); tx, used = self.simple(target.slice, used)
            if target.value.value.id in self.mapops: p.op(self.mapops[target.value.value.id][1], ty, tx, tv); return
            lo, hi = self.map2d[target.value.value.id]
            p.LDP(self.PTR, lo); p.LDB(self.MP, self.PTR, ty); p.LDP(self.PTR, hi); p.LDB(self.MP + 1, self.PTR, ty)
            p.STB(tv, self.MP, tx); return
        tv, used = self.simple(e, set()); ti, used = self.simple(target.slice, used)
        p.LDP(self.PTR, self.base(target.value.id)); p.STB(tv, self.PTR, ti)

    def stmt(self, s):
        p = self.p
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant): return             # docstrings
            self.call(s.value); return
        if isinstance(s, ast.Assign):
            assert len(s.targets) == 1; self.store(s.targets[0], s.value); return
        if isinstance(s, ast.AugAssign):
            t = s.target; add = isinstance(s.op, ast.Add); assert isinstance(s.op, (ast.Add, ast.Sub))
            if isinstance(t, ast.Name) and t.id in self.words:
                v = self.var(t.id); k = self.L()
                if self.is_const(s.value):
                    c = self.cval(s.value) & 0xFFFF
                    if not add: c = (-c) & 0xFFFF
                    p.ADDI(v, c & 0xFF); p.JNC(k); p.ADDI(v + 1, 1); p.label(k)
                    if c >> 8: p.ADDI(v + 1, c >> 8)
                    return
                if isinstance(s.value, ast.Name) and s.value.id in self.words:     # word += word
                    assert add; w = self.var(s.value.id)
                    p.ADD(v + 1, w + 1); p.ADD(v, w); p.JNC(k); p.ADDI(v + 1, 1); p.label(k); return
                tr, _ = self.simple(s.value, set())
                if add: p.ADD(v, tr); p.JNC(k); p.ADDI(v + 1, 1)
                else: p.SUB(v, tr); p.JNC(k); p.ADDI(v + 1, 0xFF)
                p.label(k); return
            self.store(t, ast.BinOp(t if isinstance(t, ast.Name) else ast.Subscript(t.value, t.slice, ast.Load()),
                                    s.op, s.value) if not isinstance(t, ast.Name) else ast.BinOp(ast.Name(t.id, ast.Load()), s.op, s.value))
            return
        if isinstance(s, ast.If):
            els, end = self.L(), self.L()
            self.cond(s.test, els, False)
            for b in s.body: self.stmt(b)
            if s.orelse: p.JMP(end)
            p.label(els)
            for b in s.orelse: self.stmt(b)
            p.label(end); return
        if isinstance(s, ast.While):
            top, end = self.L(), self.L()
            p.label(top)
            if not (isinstance(s.test, ast.Constant) and s.test.value): self.cond(s.test, end, False)
            self.loops.append((top, end))
            for b in s.body: self.stmt(b)
            self.loops.pop(); p.JMP(top); p.label(end); return
        if isinstance(s, ast.For):
            args = s.iter.args; v = self.var(s.target.id)
            down = len(args) == 3
            self.eval(args[0], v)
            top, nxt, end = self.L(), self.L(), self.L()
            p.label(top)
            self.cond(ast.Compare(ast.Name(s.target.id, ast.Load()), [ast.Gt() if down else ast.Lt()], [args[1]]), end, False)
            self.loops.append((nxt, end))
            for b in s.body: self.stmt(b)
            self.loops.pop()
            p.label(nxt); p.ADDI(v, 0xFF if down else 1); p.JMP(top); p.label(end); return
        if isinstance(s, ast.Break): p.JMP(self.loops[-1][1]); return
        if isinstance(s, ast.Continue): p.JMP(self.loops[-1][0]); return
        if isinstance(s, ast.Return):
            if s.value is not None: self.eval(s.value, self.RV)
            p.RET(); return
        if isinstance(s, ast.Pass): return
        raise SyntaxError(f"{self.fn}: can't compile {ast.dump(s)}")

    def compile(self, entry):
        p = self.p
        self.fn = None
        p.CALL("f_" + entry)
        p.label("@halt"); p.JMP("@halt")
        for name, f in self.funcs.items():
            self.fn = name; p.label("f_" + name)
            for s in f.body: self.stmt(s)
            p.RET()
        return p

"""minibox's bytecode VM: the assembler, and a Python VM that is the reference for the native one.

Memory is the CPU's 64 KB. Variables v0..v127 are bytes at VARS; a pointer is a pair of them (lo, hi).
Flags Z and C (C = carry from ADD, borrow from SUB/CMP).

    LDI v,i    v = i                 MOV v,w   v = w
    ADD v,w    v += w                SUB v,w   v -= w        ADDI v,i  v += i
    CMP v,w    flags of v - w        CMPI v,i  flags of v - i
    JMP a  JZ a  JNZ a  JC a  JNC a  CALL a  RET            (a: 16 bits, lo first)
    LDB v,p,w  v = (p + w)           STB v,p,w (p + w) = v   (p: pointer pair, w: var)
    LDP p,a    p = a                 ADDP p,w  p += w
    PUTC v     the terminal          KEY v     wait for a key: a character, or K_DEL / K_AC / K_EXE
    CLS        clear the terminal    BS        back over one character
    SAVE       keep the screen       LOAD      put the kept screen back
"""
OPS = ["LDI", "MOV", "ADD", "SUB", "ADDI", "CMP", "CMPI", "JMP", "JZ", "JNZ", "JC", "JNC", "CALL", "RET",
       "LDB", "STB", "LDP", "ADDP", "PUTC", "KEY", "CLS", "BS", "SAVE", "LOAD"]
SHAPE = {"LDI": "vi", "MOV": "vv", "ADD": "vv", "SUB": "vv", "ADDI": "vi", "CMP": "vv", "CMPI": "vi",
         "JMP": "a", "JZ": "a", "JNZ": "a", "JC": "a", "JNC": "a", "CALL": "a", "RET": "",
         "LDB": "vvv", "STB": "vvv", "LDP": "va", "ADDP": "vv", "PUTC": "v", "KEY": "v", "CLS": "", "BS": "", "SAVE": "", "LOAD": ""}
OPC = {o: k + 1 for k, o in enumerate(OPS)}
K_DEL, K_AC, K_EXE, K_UP, K_DOWN = 8, 12, 13, 17, 18


class Prog:
    """An assembler: emit with p.op(args); labels by name; data blobs with p.data(name, bytes)."""
    def __init__(self, base):
        self.base, self.code, self.labels, self.fix, self.vars = base, bytearray(), {}, [], {}

    def var(self, name, n=1):
        if name not in self.vars: self.vars[name] = self._nv(n)
        return self.vars[name]

    def _nv(self, n):
        k = getattr(self, "_next", 0); self._next = k + n; assert self._next <= 128, "out of variables"
        return k

    def label(self, name):
        assert name not in self.labels, name
        self.labels[name] = self.base + len(self.code)

    def op(self, o, *args):
        self.code.append(OPC[o])
        for s, x in zip(SHAPE[o], args):
            if s == "a":
                if isinstance(x, str): self.fix.append((len(self.code), x)); x = 0
                self.code += bytes([x & 0xFF, x >> 8])
            else: self.code.append(x)
        assert len(args) == len(SHAPE[o]), o

    def __getattr__(self, o):
        if o in OPC: return lambda *a: self.op(o, *a)
        raise AttributeError(o)

    def data(self, name, b):
        self.label(name); self.code += b

    def assemble(self, extra=None):
        lab = dict(self.labels, **(extra or {}))
        for at, name in self.fix:
            a = lab[name]; self.code[at:at + 2] = bytes([a & 0xFF, a >> 8])
        return bytes(self.code)


class VM:
    """The reference VM. term: an object with put(ch) / clear() / bs(); keys: an iterator of key codes."""
    def __init__(self, mem, pc, vars_, stack, term, keys):
        self.m, self.pc, self.V, self.S, self.t, self.keys = mem, pc, vars_, stack, term, keys
        self.z = self.c = False; self.sp = 0; self.steps = 0

    def v(self, k): return self.m[self.V + k]
    def setv(self, k, x): self.m[self.V + k] = x & 0xFF
    def ptr(self, k): return self.v(k) | self.v(k + 1) << 8

    def run(self, max_steps=10 ** 8):
        m = self.m
        while self.steps < max_steps:
            self.steps += 1
            o = OPS[m[self.pc] - 1]; pc = self.pc + 1; sh = SHAPE[o]; args = []
            for s in sh:
                if s == "a": args.append(m[pc] | m[pc + 1] << 8); pc += 2
                else: args.append(m[pc]); pc += 1
            self.pc = pc
            if o == "LDI": self.setv(args[0], args[1])
            elif o == "MOV": self.setv(args[0], self.v(args[1]))
            elif o in ("ADD", "ADDI"):
                x = self.v(args[0]) + (self.v(args[1]) if o == "ADD" else args[1])
                self.c = x > 255; self.setv(args[0], x); self.z = self.v(args[0]) == 0
            elif o in ("SUB", "CMP", "CMPI"):
                y = args[1] if o == "CMPI" else self.v(args[1]); x = self.v(args[0]) - y
                self.c = x < 0; self.z = (x & 0xFF) == 0
                if o == "SUB": self.setv(args[0], x)
            elif o == "JMP": self.pc = args[0]
            elif o == "JZ": self.pc = args[0] if self.z else self.pc
            elif o == "JNZ": self.pc = args[0] if not self.z else self.pc
            elif o == "JC": self.pc = args[0] if self.c else self.pc
            elif o == "JNC": self.pc = args[0] if not self.c else self.pc
            elif o == "CALL":
                m[self.S + self.sp] = self.pc & 0xFF; m[self.S + self.sp + 1] = self.pc >> 8; self.sp += 2
                self.pc = args[0]
            elif o == "RET":
                self.sp -= 2; self.pc = m[self.S + self.sp] | m[self.S + self.sp + 1] << 8
            elif o == "LDB": self.setv(args[0], m[(self.ptr(args[1]) + self.v(args[2])) & 0xFFFF])
            elif o == "STB": m[(self.ptr(args[1]) + self.v(args[2])) & 0xFFFF] = self.v(args[0])
            elif o == "LDP": self.setv(args[0], args[1]); self.setv(args[0] + 1, args[1] >> 8)
            elif o == "ADDP":
                p = self.ptr(args[0]) + self.v(args[1]); self.setv(args[0], p); self.setv(args[0] + 1, p >> 8)
            elif o == "PUTC": self.t.put(chr(self.v(args[0])))
            elif o == "KEY":
                k = next(self.keys, None)
                if k is None: return "keys"
                self.setv(args[0], k)
            elif o == "CLS": self.t.clear()
            elif o == "BS": self.t.bs()
            elif o == "SAVE": self.t.save()
            elif o == "LOAD": self.t.restore()
        return "steps"

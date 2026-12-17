#!/usr/bin/env python3
"""ELIZA's DOCTOR script compiled to ROM tables, and a byte-level model that runs on them.

The model (Machine) does what the native code does, step for step, on a 64K memory image: the
same tables, the same RAM arrays, the same order of operations. eliza.py is the reference it is
checked against.

ROM tables (data at $0000-$3FFF):
  word entry      rule lo, rule hi, length, chars (ASCII)  -- RAM words for input use the same form
  BUCKLO/BUCKHI   per 8-bit hash: pointer to a bucket: n, then n word pointers (lo, hi)
  rule            subst (2), precedence, has-transformation, link (2), n, n transform pointers
  transform       decomposition (2), n, counter index, n reassembly pointers
  decomposition   items, $FF: $00 = '0', $01-$7F = exactly n words, $80 w = word w,
                  $81 g = one of group g (n, n word pointers; DLIST tags are resolved to groups)
  reassembly      type, ...: 0 items $FF | 1 (NEWKEY) | 2 w (=KEY) | 3 w items $FF (PRE ... (=w))
                  items: $01-$7F = the component at decomposition offset k - 1, $80 w = word w
  MEMTAB          4 x (decomposition, reassembly) for the MEMORY keyword
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eliza as E

DATA = 0x0000                       # ROM data start
BUCKLO, BUCKHI = 0x0000, 0x0100     # 256 + 256 bytes
NOMSG = 0x0200                      # the four no-match messages: n chars each, 32 bytes a slot
MEMTAB = 0x0280                     # 4 x (dec lo, dec hi, re lo, re hi)
CONST = 0x0290                      # MY, NONE rule, '.', ',', BUT word pointers; greeting pointer
GREET = 0x02A0                      # greeting text: n, chars
HEAP = 0x0300                       # everything else

# RAM
WRD = 0x4401                        # input words: pointers (lo, hi) at + 2i, i < 127
OUTW = 0x4501                       # reassembly output, the same way
KS = 0x4601                         # keystack deque, the same way (head starts at i = 64)
CS, CE = 0x4701, 0x4741             # components: start, end (2i), by decomposition item offset
PPI, PST, PK = 0x4781, 0x47A1, 0x47C1   # choice points for '0': item, start (2i), length (2k)
LINE = 0x4800                       # the typed line: chars
RESP = 0x4880                       # response text: n, chars
WBUF = 0x4900                       # RAM word entries for input words, up to $4AFF
CTR = 0x4B01                        # next-reassembly counters, one per transform
MEMQ = 0x4C00                       # memory queue: 8 slots of 128 bytes (n, chars)
NMEM = 8
FB = 0x5000                         # 768-byte LCD image
GRID = 0x5300                       # 24 x 10 characters
VARS = 0x5400                       # LIMIT, memory head, memory count, line length


def hash8(s):
    h = 0
    for c in s.encode(): h = (2 * h + c) & 0xFF
    return h


class Rom:
    def __init__(self, path=None):
        g, rules, memory, tags = E.load(path) if path else E.load()
        self.mem = bytearray(0x10000)
        self.heap = HEAP
        self.words = {}
        words = set(rules) | {".", ",", "BUT"}

        def walk(x):
            if isinstance(x, tuple):
                if x[0] == "*": words.update(x[1])
            elif isinstance(x, list): [walk(y) for y in x]
            elif not x.isdigit() and x not in ("=", "PRE"): words.add(x)
        for r in rules.values():
            if r.subst: words.add(r.subst)
            if r.link: words.add(r.link)
            for d, res, _ in r.trans: walk(d); walk(res)
        for d, re_ in memory[1]: walk(d); walk(re_)
        words.add(memory[0])
        for w in sorted(words):                             # word entries (rule filled in later)
            self.words[w] = self.put(bytes([0, 0, len(w)]) + w.encode())
        buckets = {}
        for w in sorted(words): buckets.setdefault(hash8(w), []).append(self.words[w])
        for h in range(256):
            b = buckets.get(h, [])
            p = self.put(bytes([len(b)]) + b"".join(bytes([q & 0xFF, q >> 8]) for q in b))
            self.mem[BUCKLO + h], self.mem[BUCKHI + h] = p & 0xFF, p >> 8
        self.ctrs = 0
        groups = {}

        def grp(kind, ws):
            if kind == "/": ws = [k for t in ws for k in tags.get(t, ())]
            key = tuple(ws)
            if key not in groups:
                groups[key] = self.put(bytes([len(ws)]) + b"".join(self.w2(w) for w in ws))
            return groups[key]

        def dec(d):
            out = b""
            for p in d:
                if isinstance(p, tuple): q = grp(*p); out += bytes([0x81, q & 0xFF, q >> 8])
                elif p.isdigit(): out += bytes([int(p)])
                else: out += b"\x80" + self.w2(p)
            return self.put(out + b"\xff")

        def offsets(d):
            out, o = [], 0
            for p in d: out.append(o); o += 3 if isinstance(p, tuple) or not p.isdigit() else 1
            return out

        def items(re_, d):
            out, offs = b"", offsets(d)
            for t in re_:
                out += bytes([offs[int(t) - 1] + 1]) if t.isdigit() else b"\x80" + self.w2(t)
            return out + b"\xff"

        def reasm(re_, d):
            if re_ == ["NEWKEY"]: return self.put(b"\x01")
            if re_[0] == "=": return self.put(b"\x02" + self.w2(re_[1]))
            if re_[0] == "PRE": return self.put(b"\x03" + self.w2(re_[2][1]) + items(re_[1], d))
            return self.put(b"\x00" + items(re_, d))

        self.rules = {}
        for k, r in rules.items():
            tp = []
            for d, res, _ in r.trans:
                rp = [reasm(x, d) for x in res]
                dp = dec(d)
                tp.append(self.put(bytes([dp & 0xFF, dp >> 8, len(rp), self.ctrs]) + b"".join(bytes([q & 0xFF, q >> 8]) for q in rp)))
                self.ctrs += 1
            body = (self.w2(r.subst) if r.subst else b"\0\0") + bytes([r.prec, int(r.has_transformation())]) + \
                   (self.w2(r.link) if r.link else b"\0\0") + bytes([len(tp)]) + b"".join(bytes([q & 0xFF, q >> 8]) for q in tp)
            rp_ = self.put(body); self.rules[k] = rp_
            wp = self.words[k]; self.mem[wp], self.mem[wp + 1] = rp_ & 0xFF, rp_ >> 8
        assert self.ctrs <= 256
        for i, (d, re_) in enumerate(memory[1]):
            dp, rp = dec(d), self.put(b"\x00" + items(re_, d))
            self.mem[MEMTAB + 4 * i: MEMTAB + 4 * i + 4] = bytes([dp & 0xFF, dp >> 8, rp & 0xFF, rp >> 8])
        for i, m in enumerate(E.NOMATCH):
            self.mem[NOMSG + 32 * i: NOMSG + 32 * i + 1 + len(m)] = bytes([len(m)]) + m.encode()
        c = [self.words[memory[0]], self.rules["NONE"], self.words["."], self.words[","], self.words["BUT"]]
        self.mem[CONST: CONST + 10] = b"".join(bytes([q & 0xFF, q >> 8]) for q in c)
        self.mem[GREET: GREET + 1 + len(g)] = bytes([len(g)]) + g.encode()
        self.greeting = g
        self.data = bytes(self.mem[DATA: self.heap])
        assert self.heap <= 0x4000

    def w2(self, w):
        p = self.words[w]; return bytes([p & 0xFF, p >> 8])

    def put(self, b):
        p = self.heap; self.mem[p: p + len(b)] = b; self.heap += len(b); return p


# ---------------------------------------------------------------- the byte-level model

class Machine:
    """ELIZA over a memory image, as the native code does it."""

    def __init__(self, rom):
        self.m = bytearray(rom.mem)
        self.limit = 1
        self.mhead = self.mcount = 0                    # memory queue: ring of NMEM slots

    def rd16(self, a): return self.m[a] | self.m[a + 1] << 8
    def c16(self, k): return self.rd16(CONST + 2 * k)
    def wget(self, base, i): return self.rd16(base + 2 * i)
    def wset(self, base, i, v): self.m[base + 2 * i], self.m[base + 2 * i + 1] = v & 0xFF, v >> 8

    def text(self, p):
        n = self.m[p + 2]; return bytes(self.m[p + 3: p + 3 + n]).decode()

    def lookup(self, start, n):
        """A dictionary word for LINE[start:start+n], or 0."""
        h = 0
        for i in range(n):
            h = (2 * h + self.m[LINE + start + i]) & 0xFF
        b = self.m[BUCKLO + h] | self.m[BUCKHI + h] << 8
        for k in range(self.m[b]):
            p = self.rd16(b + 1 + 2 * k)
            if self.m[p + 2] == n and self.m[p + 3: p + 3 + n] == self.m[LINE + start: LINE + start + n]: return p
        return 0

    def tokenize(self, n):
        """LINE (n chars, upper case) -> WRD[0..count). Unknown words become RAM entries."""
        cnt, i, wb = 0, 0, WBUF
        while i < n:
            c = self.m[LINE + i]
            if c == 32: i += 1; continue
            if c in (44, 46): j = i + 1
            else:
                j = i
                while j < n and self.m[LINE + j] not in (32, 44, 46): j += 1
            p = self.lookup(i, j - i)
            if not p:
                p = wb; self.m[wb: wb + 3] = bytes([0, 0, j - i]); self.m[wb + 3: wb + 3 + j - i] = self.m[LINE + i: LINE + j]
                wb += 3 + j - i
            self.wset(WRD, cnt, p); cnt += 1; i = j
        return cnt

    # -- matching: items at d against words [ws, we); components by item index
    def match(self, d, ws, we):
        pi, wi, ncp = 0, ws, 0
        while True:
            it = self.m[d + pi] if True else 0
            ok = True
            if it == 0xFF:
                if wi == we: return True
                ok = False
            elif it == 0:
                self.m[PPI + ncp], self.m[PST + ncp], self.m[PK + ncp] = pi, wi, 0; ncp += 1
                self.m[CS + pi] = self.m[CE + pi] = wi
                pi += 1; continue
            elif it < 0x80:
                if wi + it > we: ok = False
                else: self.m[CS + pi], self.m[CE + pi] = wi, wi + it; wi += it; pi += 1; continue
            else:
                if wi >= we: ok = False
                else:
                    w = self.wget(WRD, wi); q = self.rd16(d + pi + 1)
                    if it == 0x80: ok = w == q
                    else: ok = any(self.rd16(q + 1 + 2 * k) == w for k in range(self.m[q]))
                    if ok:
                        self.m[CS + pi], self.m[CE + pi] = wi, wi + 1; wi += 1; pi += 3; continue
            # backtrack
            while True:
                if ncp == 0: return False
                c = ncp - 1
                k = self.m[PK + c] + 1; st = self.m[PST + c]
                if st + k > we: ncp -= 1; continue
                self.m[PK + c] = k; pi = self.m[PPI + c]
                self.m[CS + pi], self.m[CE + pi] = st, st + k
                wi, pi = st + k, pi + 1
                break

    def comp_index(self, d, n):
        """Item offset in decomposition d of component n (1-based)."""
        pi = 0
        for _ in range(n - 1):
            it = self.m[d + pi]; pi += 3 if it >= 0x80 else 1
        return pi

    def reassemble(self, d, r):
        """Items at r -> OUTW; returns count."""
        cnt = 0
        while True:
            it = self.m[r]
            if it == 0xFF: return cnt
            if it == 0x80: self.wset(OUTW, cnt, self.rd16(r + 1)); cnt += 1; r += 3; continue
            pi = it - 1
            for i in range(self.m[CS + pi], self.m[CE + pi]): self.wset(OUTW, cnt, self.wget(WRD, i)); cnt += 1
            r += 1

    def out_text(self, cnt, dst):
        """OUTW[0..cnt) -> n, chars at dst, words joined by spaces."""
        n = 0
        for i in range(cnt):
            p = self.wget(OUTW, i); k = self.m[p + 2]
            if i: self.m[dst + 1 + n] = 32; n += 1
            self.m[dst + 1 + n: dst + 1 + n + k] = self.m[p + 3: p + 3 + k]; n += k
        self.m[dst] = n

    def bcd_hash(self, p):
        """The SLIP hash (2 bits) of the last 6-character chunk of word p."""
        n = self.m[p + 2]; s = (n - 1) // 6 * 6
        d = 0
        for i in range(6):
            c = self.m[p + 3 + s + i] if s + i < n else 32
            k = E.BCD.find(chr(c)); d = d << 6 | (k if k >= 0 else c & 0x3F)
        d &= 0x7FFFFFFFF
        return (d * d >> 34) & 3

    def response(self, line):
        line = line.upper()
        n = len(line); self.m[LINE: LINE + n] = line.encode()
        we = self.tokenize(n); ws = 0
        self.limit = self.limit % 4 + 1
        kh = kt = 64; top = 0
        dot, com, but = self.c16(2), self.c16(3), self.c16(4)
        i = ws
        while i < we:
            w = self.wget(WRD, i)
            if w in (dot, com, but):
                if kh == kt: ws = i + 1; i += 1; continue
                we = i; break
            r = self.rd16(w)
            if r:
                if self.m[r + 3]:
                    if self.m[r + 2] > top: kh -= 1; self.wset(KS, kh, w); top = self.m[r + 2]
                    else: self.wset(KS, kt, w); kt += 1
                s = self.rd16(r)
                if s: self.wset(WRD, i, s)
            i += 1
        if kh == kt and self.limit == 4 and self.mcount:
            return self.recall()
        while kh != kt:
            key = self.wget(KS, kh); kh += 1
            r = self.rd16(key)
            if not r: return self.nomatch()
            if key == self.c16(0) and we > ws:
                h = self.bcd_hash(self.wget(WRD, we - 1))
                d, re_ = self.rd16(MEMTAB + 4 * h), self.rd16(MEMTAB + 4 * h + 2)
                if self.match(d, ws, we): self.remember(self.reassemble(d, re_ + 1))
            res = self.transform(r, ws, we)
            if res is None:
                link = self.rd16(r + 4)
                if not link: return self.nomatch()
                kh -= 1; self.wset(KS, kh, link); continue
            d, rp = res
            typ = self.m[rp]
            if typ == 1:
                if kh == kt: break
                continue
            if typ == 2: kh -= 1; self.wset(KS, kh, self.rd16(rp + 1)); continue
            if typ == 3:
                cnt = self.reassemble(d, rp + 3)
                for j in range(cnt): self.wset(WRD, j, self.wget(OUTW, j))
                ws, we = 0, cnt
                kh -= 1; self.wset(KS, kh, self.rd16(rp + 1)); continue
            return self.say(self.reassemble(d, rp + 1))
        res = self.transform(self.c16(1), ws, we)
        if res is None: return self.nomatch()
        d, rp = res
        return self.say(self.reassemble(d, rp + 1))

    def transform(self, r, ws, we):
        """First matching decomposition of rule r: (dec, reassembly) with the counter advanced."""
        for t in range(self.m[r + 6]):
            tp = self.rd16(r + 7 + 2 * t)
            d = self.rd16(tp)
            if self.match(d, ws, we):
                c = self.m[tp + 3]; k = self.m[CTR + c]
                rp = self.rd16(tp + 4 + 2 * k)
                k += 1
                if k == self.m[tp + 2]: k = 0
                self.m[CTR + c] = k
                return d, rp
        return None

    def say(self, cnt):
        self.out_text(cnt, RESP); return self.resp()

    def resp(self):
        n = self.m[RESP]; return bytes(self.m[RESP + 1: RESP + 1 + n]).decode()

    def nomatch(self):
        p = NOMSG + 32 * (self.limit - 1); n = self.m[p]
        self.m[RESP: RESP + 1 + n] = self.m[p: p + 1 + n]; return self.resp()

    def remember(self, cnt):
        if self.mcount == NMEM: return
        slot = MEMQ + 128 * ((self.mhead + self.mcount) % NMEM)
        self.out_text(cnt, slot); self.mcount += 1

    def recall(self):
        slot = MEMQ + 128 * self.mhead
        n = self.m[slot]; self.m[RESP: RESP + 1 + n] = self.m[slot: slot + 1 + n]
        self.mhead = (self.mhead + 1) % NMEM; self.mcount -= 1
        return self.resp()


def to_upper_input(s):
    """What the keyboard can type: letters, space, apostrophe, comma, full stop."""
    return "".join(c for c in s.upper() if c.isalpha() or c in " ',.")


if __name__ == "__main__":
    rom = Rom()
    print(f"ROM data: {rom.heap - DATA} bytes; {len(rom.words)} words; {rom.ctrs} transforms")
    bad = E.check(lambda: type("M", (), {"response": lambda self, q, _m=Machine(rom): _m.response(to_upper_input(q))})())
    print("byte model, 1966 CACM conversation:", "all match" if not bad else f"{bad} wrong")

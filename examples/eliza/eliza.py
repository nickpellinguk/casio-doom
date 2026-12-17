#!/usr/bin/env python3
"""ELIZA (Weizenbaum, 1966) as a Python reference: the DOCTOR script and the algorithm.

The algorithm follows Weizenbaum's MAD-SLIP source (found in his MIT papers, released CC0 by his
estate; see github.com/rupertl/eliza-ctss) as reconstructed by Anthony Hay (github.com/anthay/ELIZA,
CC0): keyword scan with delimiters (. , BUT), keystack by precedence, word substitutions, lazy
'0' matching, cycling reassembly rules, NEWKEY, =KEY links, PRE, the MY memory with the SLIP
mid-square hash, and the four built-in no-match messages picked by LIMIT.

doctor.txt is the script from the appendix of the January 1966 CACM article, transcribed by Hay.

    python3 examples/eliza/eliza.py          checks the 1966 CACM conversation, then chats
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- script

def sexprs(text):
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(";"))
    toks = re.findall(r"\(|\)|=|[^\s()=]+", text)
    pos = 0

    def one():
        nonlocal pos
        t = toks[pos]; pos += 1
        if t != "(": return t
        out = []
        while toks[pos] != ")": out.append(one())
        pos += 1
        return out

    out = []
    while pos < len(toks): out.append(one())
    return out


def group(g):
    """A decomposition group: ('*', words) or ('/', tags)."""
    flat = " ".join(g)
    kind, rest = flat[0], flat[1:].split()
    assert kind in "*/", g
    return kind, rest


class Rule:
    def __init__(self, key):
        self.key, self.subst, self.prec, self.tags, self.link = key, None, 0, [], None
        self.trans = []                            # [decomposition, [reassemblies], next index]

    def has_transformation(self): return bool(self.trans) or self.link is not None


def load(path=os.path.join(HERE, "doctor.txt")):
    items = sexprs(open(path).read())
    greeting = " ".join(items[0]); assert items[1] == "START"
    rules, memory = {}, None
    for it in items[2:]:
        if not it: continue
        key = it[0]
        if key == "MEMORY":
            memory = (it[1], [])
            for t in it[2:]:
                k = t.index("="); memory[1].append((t[:k], t[k + 1:]))
            continue
        r = Rule(key); i = 1
        while i < len(it):
            x = it[i]
            if x == "=": r.subst = it[i + 1]; i += 2
            elif x == "DLIST":
                r.tags = [t.lstrip("/") for t in it[i + 1] if t != "/"]; i += 2
            elif isinstance(x, str) and x.isdigit(): r.prec = int(x); i += 1
            elif x[0] == "=": r.link = x[1]; i += 1            # (=KEY)
            else:                                              # ((decomposition) reassemblies...)
                dec = [group(p) if isinstance(p, list) else p for p in x[0]]
                r.trans.append([dec, x[1:], 0]); i += 1
        rules[key] = r
    tags = {}
    for r in rules.values():
        for t in r.tags: tags.setdefault(t, []).append(r.key)
    return greeting, rules, memory, tags


# ---------------------------------------------------------------- matching

def match(tags, pat, words):
    """Components of words matching pat ('0' lazy, n exactly n), or None."""
    if not pat: return [] if not words else None
    p, rest = pat[0], pat[1:]
    if isinstance(p, tuple) or not p.isdigit():
        if not words: return None
        w = words[0]
        if isinstance(p, tuple):
            ok = w in p[1] if p[0] == "*" else any(w in tags.get(t, ()) for t in p[1])
        else: ok = w == p
        if not ok: return None
        m = match(tags, rest, words[1:])
        return None if m is None else [w] + m
    n = int(p)
    if n == 0:
        for k in range(len(words) + 1):
            m = match(tags, rest, words[k:])
            if m is not None: return [" ".join(words[:k])] + m
        return None
    if len(words) < n: return None
    m = match(tags, rest, words[n:])
    return None if m is None else [" ".join(words[:n])] + m


def reassemble(rule, comps):
    out = []
    for r in rule:
        if r.isdigit():
            n = int(r)
            out += comps[n - 1].split() if 0 < n <= len(comps) else ["HMMM"]
        else: out.append(r)
    return out


# ---------------------------------------------------------------- the SLIP hash (MEMORY)

BCD = ("0123456789\0='\0\0\0+ABCDEFGHI\0.)\0\0\0-JKLMNOPQR\0$*\0\0\0 /STUVWXYZ\0,(\0\0\0")


def last_chunk_bcd(s):
    d = 0
    chunk = s[(len(s) - 1) // 6 * 6:] if s else ""
    for c in chunk.ljust(6):
        k = BCD.find(c)
        d = d << 6 | (k if k >= 0 else ord(c) & 0x3F)
    return d


def slip_hash(d, n):
    d &= 0x7FFFFFFFF
    d = d * d & 0xFFFFFFFFFFFFFFFF
    return d >> (35 - n // 2) & ((1 << n) - 1)


# ---------------------------------------------------------------- ELIZA

NOMATCH = ["PLEASE CONTINUE", "HMMM", "GO ON , PLEASE", "I SEE"]


def split_input(s):
    out, w = [], ""
    for ch in s.upper():
        if ch in " ,.":
            if w: out.append(w); w = ""
            if ch != " ": out.append(ch)
        else: w += ch
    if w: out.append(w)
    return out


class Eliza:
    def __init__(self, path=os.path.join(HERE, "doctor.txt")):
        self.greeting, self.rules, self.memory, self.tags = load(path)
        self.limit, self.memories = 1, []

    def response(self, text):
        words = split_input(text)
        self.limit = self.limit % 4 + 1
        keystack, top, i = [], 0, 0
        while i < len(words):
            w = words[i]
            if w in (",", ".", "BUT"):
                if not keystack: del words[:i + 1]; i = 0; continue
                del words[i:]; break
            r = self.rules.get(w)
            if r:
                if r.has_transformation():
                    if r.prec > top: keystack.insert(0, w); top = r.prec
                    else: keystack.append(w)
                if r.subst: words[i] = r.subst
            i += 1
        if not keystack and self.limit == 4 and self.memories:
            return self.memories.pop(0)
        while keystack:
            key = keystack.pop(0)
            r = self.rules.get(key)
            if r is None: return NOMATCH[self.limit - 1]
            if self.memory and key == self.memory[0] and words:
                dec, rea = self.memory[1][slip_hash(last_chunk_bcd(words[-1]), 2)]
                m = match(self.tags, dec, words)
                if m is not None: self.memories.append(" ".join(reassemble(rea, m)))
            for t in r.trans:
                m = match(self.tags, t[0], words)
                if m is not None: break
            else:
                if r.link is None: return NOMATCH[self.limit - 1]
                keystack.insert(0, r.link); continue
            rea = t[1][t[2]]; t[2] = (t[2] + 1) % len(t[1])
            if rea == ["NEWKEY"]:
                if not keystack: break
                continue
            if rea[0] == "=": keystack.insert(0, rea[1]); continue
            if rea[0] == "PRE":
                words = reassemble(rea[1], m); keystack.insert(0, rea[2][1]); continue
            return " ".join(reassemble(rea, m))
        r = self.rules["NONE"]
        for t in r.trans:
            m = match(self.tags, t[0], words)
            if m is not None:
                rea = t[1][t[2]]; t[2] = (t[2] + 1) % len(t[1])
                return " ".join(reassemble(rea, m))
        return NOMATCH[self.limit - 1]


CACM = [
    ("Men are all alike.", "IN WHAT WAY"),
    ("They're always bugging us about something or other.", "CAN YOU THINK OF A SPECIFIC EXAMPLE"),
    ("Well, my boyfriend made me come here.", "YOUR BOYFRIEND MADE YOU COME HERE"),
    ("He says I'm depressed much of the time.", "I AM SORRY TO HEAR YOU ARE DEPRESSED"),
    ("It's true. I am unhappy.", "DO YOU THINK COMING HERE WILL HELP YOU NOT TO BE UNHAPPY"),
    ("I need some help, that much seems certain.", "WHAT WOULD IT MEAN TO YOU IF YOU GOT SOME HELP"),
    ("Perhaps I could learn to get along with my mother.", "TELL ME MORE ABOUT YOUR FAMILY"),
    ("My mother takes care of me.", "WHO ELSE IN YOUR FAMILY TAKES CARE OF YOU"),
    ("My father.", "YOUR FATHER"),
    ("You are like my father in some ways.", "WHAT RESEMBLANCE DO YOU SEE"),
    ("You are not very aggressive but I think you don't want me to notice that.", "WHAT MAKES YOU THINK I AM NOT VERY AGGRESSIVE"),
    ("You don't argue with me.", "WHY DO YOU THINK I DON'T ARGUE WITH YOU"),
    ("You are afraid of me.", "DOES IT PLEASE YOU TO BELIEVE I AM AFRAID OF YOU"),
    ("My father is afraid of everybody.", "WHAT ELSE COMES TO MIND WHEN YOU THINK OF YOUR FATHER"),
    ("Bullies.", "DOES THAT HAVE ANYTHING TO DO WITH THE FACT THAT YOUR BOYFRIEND MADE YOU COME HERE"),
]


def check(make=Eliza):
    e, bad = make(), 0
    for q, want in CACM:
        got = e.response(q)
        if got != want: bad += 1; print(f"  {q!r}\n    got  {got}\n    want {want}")
    return bad


if __name__ == "__main__":
    bad = check()
    print("1966 CACM conversation:", "all", len(CACM), "responses match" if not bad else f"{bad} wrong")
    if sys.stdin.isatty():
        e = Eliza(); print(e.greeting)
        for line in sys.stdin: print(e.response(line))

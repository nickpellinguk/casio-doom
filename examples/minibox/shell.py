"""minibox: a tiny Busybox-like shell for the fx-7000G, as a Python reference model.

The screen is the ELIZA terminal's 24 x 10 grid of 3 x 5 glyphs, used as a plain scrolling terminal:
output wraps at 24 characters, and the line being typed sits after the "$ " prompt.

Commands: echo ls cat grep [-v] [-c] [-o] [-q] wc [-l] head tail tac nl tr cut -cA-B pwd cd uname clear help rev sort [-r]
uniq [-c] yes seq true false more less; "a | b" pipes, "a; b", "a && b", "a || b" run
in turn on the exit status (0, or 1: an error, false, or grep finding nothing; echo $? shows it), "> f" writes
a file (kept in RAM until power-off). Numbers are 8-bit; any command's output stops at 255 characters. The files in ROM are a small fixed tree.

    python3 examples/minibox/shell.py        # play the demo session: minibox.gif and minibox-demos.gif, and print it
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, os.pardir, "eliza")]
import ui as U

# ---------------------------------------------------------------- font: ELIZA's, plus lower case and symbols

FONT = dict(U.FONT_SRC)
FONT.update({
    "a": "... .## #.# #.# .##", "b": "#.. ##. #.# #.# ##.", "c": "... .## #.. #.. .##",
    "d": "..# .## #.# #.# .##", "e": "... .#. ### #.. .##", "f": ".## #.. ##. #.. #..",
    "g": "... .## #.# .## ##.", "h": "#.. ##. #.# #.# #.#", "i": ".#. ... .#. .#. .#.",
    "j": "..# ... ..# #.# .#.", "k": "#.. #.# ##. #.# #.#", "l": "##. .#. .#. .#. ###",
    "m": "... ##. ### #.# #.#", "n": "... ##. #.# #.# #.#", "o": "... .#. #.# #.# .#.",
    "p": "... ##. #.# ##. #..", "q": "... .## #.# .## ..#", "r": "... #.# ##. #.. #..",
    "s": "... .## ##. ..# ##.", "t": ".#. ### .#. .#. ..#", "u": "... #.# #.# #.# .##",
    "v": "... #.# #.# #.# .#.", "w": "... #.# #.# ### ###", "x": "... #.# .#. .#. #.#",
    "y": "... #.# #.# .## ##.", "z": "... ### .## #.. ###",
    "/": "..# ..# .#. #.. #..", "|": ".#. .#. .#. .#. .#.", "$": ".#. ### ##. .## ###",
    "~": "... ... .## ##. ...", "*": "... #.# .#. #.# ...", ":": "... .#. ... .#. ...",
    "=": "... ### ... ### ...", "(": "..# .#. .#. .#. ..#", ")": "#.. .#. .#. .#. #..",
    "#": "#.# ### #.# ### #.#", "+": "... .#. ### .#. ...", "<": "..# .#. #.. .#. ..#",
    "\"": "#.# #.# ... ... ...", "@": ".#. #.# ### #.. .##", "[": "##. #.. #.. #.. ##.",
    "]": ".## ..# ..# ..# .##", "%": "#.# ..# .#. #.. #.#", "&": ".#. #.# .#. #.# .##",
    ";": "... .#. ... .#. #..",
})
COLS, ROWS = 24, 10


def glyph_cols(c):
    rows = FONT.get(c, FONT["?"]).split()
    return [sum(1 << k for k in range(5) if rows[k][x] == "#") for x in range(3)]


# ---------------------------------------------------------------- the file system (ROM), and RAM files

ROMFS = {
    "/etc/motd": "welcome to minibox on\nthe casio fx-7000g.\ntype help for commands.\n",
    "/etc/hostname": "fx7000g\n",
    "/etc/passwd": "root:x:0:0:/root\ncasio:x:100:100:/home/casio\n",
    "/proc/cpuinfo": "cpu: nm-320\nclock: 910 khz\nbits: 8\nram: 8 kb\n",
    "/proc/version": "minibox 0.1 fx7000g\n",
    "/home/casio/readme": "this is a tiny shell.\nfiles in /tmp stay in\nram until power off.\n",
    "/home/casio/fruit": "pear\napple\nfig\napple\nplum\nkiwi\nfig\n",
    "/home/casio/todo": "fix the teapot\nfeed the cat\nport doom\n",
}
DIRS = {"/", "/etc", "/proc", "/home", "/home/casio", "/tmp", "/bin"}
BIN = sorted("cat cd clear cut echo false grep head help less ls more nl pwd rev rm seq sort tac tail tr true uname uniq wc yes".split())


def cut_list(arg):
    """cut's -c list: N, A-B, A- or -B (1-based) -> (A, B); else an error."""
    if not arg.startswith("-c") or len(arg) < 3: raise OSError("cut: bad list")
    s = arg[2:]
    num = lambda d: int(d) & 255
    if s[0] == "-":
        r = s[1:]
        if not r: return 1, 255
        if r.isdigit(): return 1, num(r)
        raise OSError("cut: bad list")
    d = s[:len(s) - len(s.lstrip("0123456789"))]
    if not d: raise OSError("cut: bad list")
    lo, r = num(d), s[len(d):]
    if lo == 0: raise OSError("cut: bad list")
    if not r: return lo, lo
    if r[0] != "-": raise OSError("cut: bad list")
    r = r[1:]
    if not r: return lo, 255
    if r.isdigit(): return lo, num(r)
    raise OSError("cut: bad list")


NTOK, NSLOT, HOME = 16, 6, "/home/casio"
SEPS = (";", "&&", "||")


class Shell:
    def __init__(self):
        self.ram = {}                       # path -> text
        self.cwd = "/home/casio"
        self.status = self.rc = 0           # the last pipeline's exit status ($?); the running command's

    # paths
    def path(self, p):
        if not p.startswith("/"): p = (self.cwd.rstrip("/") + "/" + p)
        out = []
        for part in p.split("/"):
            if part in ("", "."): continue
            if part == "..":
                if out: out.pop()
            else: out.append(part)
        return "/" + "/".join(out)

    def files(self):
        f = dict(ROMFS); f.update(self.ram)
        f.update({"/bin/" + b: "" for b in BIN})
        return f

    def read(self, p):
        a = self.path(p); f = self.files()
        if a in f: return f[a]
        raise OSError(f"{p}: no such file" if a not in DIRS else f"{p}: is a dir")

    def ls(self, d):
        a = self.path(d)
        if a not in DIRS:
            self.read(d); return [d]
        return self.names(a)

    # commands: (args, stdin text) -> stdout text
    def run(self, argv, inp):
        cmd, args = argv[0], argv[1:]
        lines = lambda t: t.splitlines()
        def src():
            return ("".join(self.read(a) for a in args) if args else inp)[:255]
        if cmd == "echo": return " ".join(args) + "\n"
        if cmd == "pwd": return self.cwd + "\n"
        if cmd == "cd":
            a = self.path(args[0] if args else "/home/casio")
            if a not in DIRS: raise OSError(f"cd: {args[0]}: no dir")
            self.cwd = a; return ""
        if cmd == "ls":
            return "".join(n + "\n" for d in (args or ["."]) for n in self.ls(d))
        if cmd in ("cat", "more", "less"): return src()
        if cmd == "grep":
            fv = fc = fo = fq = False
            while args[:1] in (["-v"], ["-c"], ["-o"], ["-q"]):
                if args[0] == "-v": fv = True
                elif args[0] == "-c": fc = True
                elif args[0] == "-o": fo = True
                else: fq = True
                args = args[1:]
            if not args: raise OSError("grep: no pattern")
            pat, args = args[0], args[1:]
            hits = [l for l in lines(src()) if (pat in l) != fv]
            self.rc = 0 if hits else 1
            if fq: return ""
            if fc: return f"{len(hits) & 255}\n"
            if fo: return "".join((pat + "\n") * l.count(pat) for l in hits if pat and not fv)
            return "".join(l + "\n" for l in hits)
        if cmd == "wc":
            fl = args[:1] == ["-l"]
            if fl: args = args[1:]
            t = src(); return f"{len(lines(t))}\n" if fl else f"{len(lines(t))} {len(t.split())} {len(t)}\n"
        if cmd in ("head", "tail"):
            n = 5
            if args[:1] and args[0].startswith("-") and args[0][1:].isdigit(): n = int(args[0][1:]) & 255; args = args[1:]
            ls = lines(src())
            ls = ls[:n] if cmd == "head" else ls[len(ls) - min(n, len(ls)):]
            return "".join(l + "\n" for l in ls)
        if cmd == "tac": return "".join(l + "\n" for l in reversed(lines(src())))
        if cmd == "nl": return "".join(f"{k} {l}\n" for k, l in enumerate(lines(src()), 1))
        if cmd == "tr":
            if len(args) < 2 or not args[1]: raise OSError("tr: missing operand")
            a, b = args[0], args[1]
            return "".join(b[min(a.index(ch), len(b) - 1)] if ch in a else ch for ch in inp)
        if cmd == "cut":
            lo, hi = cut_list(args[0] if args else "")
            args = args[1:]
            return "".join(l[lo - 1:hi] + "\n" for l in lines(src()))
        if cmd == "rev": return "".join(l[::-1] + "\n" for l in lines(src()))
        if cmd == "sort":
            r = args[:1] == ["-r"]
            if r: args = args[1:]
            return "".join(l + "\n" for l in sorted(lines(src()), reverse=r))
        if cmd == "uniq":
            c = args[:1] == ["-c"]
            if c: args = args[1:]
            out = []
            for l in lines(src()):
                if out and out[-1][1] == l: out[-1][0] += 1
                else: out.append([1, l])
            return "".join((f"{n} " if c else "") + l + "\n" for n, l in out)
        if cmd == "uname": return ("minibox 0.1 fx7000g\n" if args[:1] == ["-a"] else "minibox\n")
        if cmd == "help": return "".join(" ".join(BIN[i:i + 5]) + "\n" for i in range(0, len(BIN), 5))
        if cmd == "yes": return ((" ".join(args) if args else "y") + "\n") * 256
        if cmd == "seq":
            if len(args) not in (1, 2) or not all(a.isdigit() for a in args): raise OSError("seq: bad number")
            v = [int(a) & 255 for a in args]
            lo, hi = (1, v[0]) if len(v) == 1 else v
            return "".join(f"{k}\n" for k in range(lo, hi + 1))
        if cmd == "rm":
            if not args: raise OSError("rm: missing operand")
            for a_ in args:
                p_ = self.path(a_)
                if p_ in self.ram: del self.ram[p_]; continue
                if p_ in self.files(): raise OSError(f"{a_}: read-only")
                raise OSError(f"{a_}: is a dir" if p_ in DIRS else f"{a_}: no such file")
            return ""
        if cmd in ("true", "false"): self.rc = int(cmd == "false"); return ""
        raise OSError(f"{cmd}: not found")

    # a line: pipelines joined by ; && ||. A pipeline: commands joined by |, then maybe > or >> file.
    def tokens(self, text):
        """(kind, text, flag) tokens as the VM's parser makes them: kinds w | > ; && || &. Words are
        decoded into a 255-byte buffer (self.tb used): quotes removed, a leading ~ made the home dir;
        flag 1 marks a word with an unquoted * or ? and no quotes. A > token's flag is 2 for >>."""
        toks, i, n = [], 0, len(text)
        self.tb = 0
        while i < n and len(toks) < NTOK:
            ch = text[i]
            if ch == " ": i += 1
            elif ch in "|&":
                d = text[i + 1:i + 2] == ch
                toks.append((ch * (1 + d), "", 0)); i += 1 + d
            elif ch == ">":
                d = text[i + 1:i + 2] == ">"
                toks.append((">", "", 2 * d)); i += 1 + d
            elif ch == ";": toks.append((";", "", 0)); i += 1
            else:
                w, q, quoted, glob = [], None, False, False
                def put(c):
                    if self.tb < 255: w.append(c); self.tb += 1
                if ch == "~" and (i + 1 == n or text[i + 1] in " |>;&/"):
                    for c in HOME: put(c)
                    i += 1
                while i < n:
                    c = text[i]
                    if q:
                        if c == q: q = None
                        else: put(c)
                    elif c in " |>;&": break
                    elif c in "\"'": q = c; quoted = True
                    else:
                        if c in "*?": glob = True
                        put(c)
                    i += 1
                toks.append(("w", "".join(w), int(glob and not quoted)))
        return toks

    @staticmethod
    def syntax_ok(toks):
        st = 0                                  # 0 want a command, 1 in one, 2 want the > file, 3 after it
        for kd, _, _ in toks:
            if kd in SEPS:
                if st not in (1, 3): return False
                st = 0
            elif kd == "|":
                if st != 1: return False
                st = 0
            elif kd == ">":
                if st != 1: return False
                st = 2
            elif kd == "&": return False
            elif st == 3: return False
            else: st = 1 if st in (0, 1) else 3
        return st in (1, 3)

    def line(self, text):
        """Run one typed line: yields (output, clear the screen?, pager) for each pipeline as it runs."""
        self.toks = toks = self.tokens(text)
        if not toks: return
        if not self.syntax_ok(toks):
            self.status = 1; yield "syntax error\n", False, None; return
        sep, k = ";", 0
        while k < len(toks):
            if sep == ";" or (sep == "&&") == (self.status == 0): yield self.pipeline(k)
            j = k
            while j < len(toks) and toks[j][0] not in SEPS: j += 1
            if j < len(toks): sep = toks[j][0]
            k = j + 1

    def names(self, a):
        pre = a.rstrip("/") + "/"
        return sorted({k[len(pre):].split("/")[0] for k in list(self.files()) + list(DIRS) if k.startswith(pre) and k != a})

    def glob(self, w):
        d = w.rfind("/") + 1
        dirpart, pat = w[:d], w[d:]
        if any(c in "*?" for c in dirpart): return []
        a = self.path("." if d == 0 else "/" if d == 1 else dirpart[:-1])
        if a not in DIRS: return []
        return [dirpart + nm for nm in self.names(a) if gmatch(pat, nm)]

    def expand(self, k):
        """Wildcards in the pipeline at k, in place: the matches (sorted), while tokens and buffer last."""
        toks, p = self.toks, k
        while p < len(toks) and toks[p][0] not in SEPS:
            kd, w, fl = toks[p]
            if kd == "w" and fl == 1:
                new = []
                for m in self.glob(w):
                    if new and len(toks) + len(new) - 1 >= NTOK: break
                    if self.tb + len(m) > 255: break
                    new.append(m); self.tb += len(m)
                toks[p:p + 1] = [("w", m, 0) for m in new] or [("w", w, 0)]
                p += max(len(new), 1) - 1
            p += 1

    def pipeline(self, k):
        self.expand(k)
        j = k
        while j < len(self.toks) and self.toks[j][0] not in SEPS: j += 1
        pl = [(kd, str(self.status) if (kd, w) == ("w", "$?") else w, fl) for kd, w, fl in self.toks[k:j]]
        target = append = None
        kinds = [kd for kd, _, _ in pl]
        if ">" in kinds:
            r = kinds.index(">"); target, append = pl[r + 1][1], pl[r][2] == 2; pl = pl[:r]
        stages = [[]]
        for kd, w, _ in pl:
            if kd == "|": stages.append([])
            else: stages[-1].append(w)
        if stages == [["clear"]] and target is None:
            self.status = 0; return "", True, None
        data, page = "", None
        try:
            for argv in stages:
                self.rc = 0
                data = self.run(argv, data)[:255]
                page = argv[0] if argv[0] in ("more", "less") else None
            if target is not None:
                page = None
                a = self.path(target)
                if not a.startswith("/tmp/"):
                    raise OSError(f"{target}: read-only")
                if a not in self.ram and len(self.ram) >= NSLOT: raise OSError(f"{target}: no space")
                self.ram[a] = ((self.ram.get(a, "") if append else "") + data)[:255]; data = ""
            self.status = self.rc
        except OSError as e:
            self.status = 1; return f"{e}\n", False, None
        return data, False, page


def gmatch(pat, s):
    """* and ? wildcards (one-star backtracking, as the VM does it)."""
    p = i = 0; star, mk = -1, 0
    while i < len(s):
        if p < len(pat) and pat[p] == "*": star, mk = p, i; p += 1; continue
        if p < len(pat) and (pat[p] == "?" or pat[p] == s[i]): p += 1; i += 1; continue
        if star < 0: return False
        p = star + 1; mk += 1; i = mk
    while p < len(pat) and pat[p] == "*": p += 1
    return p == len(pat)


# ---------------------------------------------------------------- the terminal

class Term:
    def __init__(self):
        self.grid = [[" "] * COLS for _ in range(ROWS)]
        self.r = self.c = 0

    def newline(self):
        self.c = 0; self.r += 1
        if self.r == ROWS:
            self.grid = self.grid[1:] + [[" "] * COLS]; self.r = ROWS - 1

    def put(self, ch):
        if ch == "\n": self.newline(); return
        if self.c == COLS: self.newline()
        self.grid[self.r][self.c] = ch; self.c += 1

    def write(self, s):
        for ch in s: self.put(ch)

    def bs(self):
        if self.c == 0:
            if self.r == 0: return
            self.r -= 1; self.c = COLS
        self.c -= 1; self.grid[self.r][self.c] = " "

    def save(self):
        self.saved = ([row[:] for row in self.grid], self.r, self.c)

    def restore(self):
        g, self.r, self.c = self.saved; self.grid = [row[:] for row in g]

    def clear(self):
        self.grid = [[" "] * COLS for _ in range(ROWS)]; self.r = self.c = 0

    def image(self, cursor=True):
        g = [row[:] for row in self.grid]
        if cursor and self.c < COLS: g[self.r][self.c] = "_"          # the cursor: a "_" in its cell
        img = np.zeros((64, 96), np.uint8)
        for r in range(ROWS):
            for c in range(COLS):
                for x, col in enumerate(glyph_cols(g[r][c])):
                    for k in range(5):
                        if col >> k & 1: img[U.Y0[r] + k, 4 * c + x] = 1
        return img


# ---------------------------------------------------------------- the console: keys in, the shell and its pagers

K_DEL, K_AC, K_EXE, K_UP, K_DOWN = 8, 12, 13, 17, 18
INMAX, PAGE, HIST = 60, 9, 4


class Console:
    """The whole machine as the user sees it: run(keys) types into it until the keys run out."""
    def __init__(self):
        self.sh, self.t, self.hist = Shell(), Term(), []
        self.t.write(ROMFS["/etc/motd"])

    def run(self, keys):
        it, t, hist = iter(keys), self.t, self.hist
        key = lambda: next(it)
        try:
            while True:
                t.write("$ "); line = ""; hp = 0
                while True:
                    k = key()
                    if k == K_EXE: break
                    if k in (K_UP, K_DOWN):                  # history: the last HIST lines
                        if (hp < len(hist)) if k == K_UP else hp > 0:
                            hp += 1 if k == K_UP else -1
                            for _ in line: t.bs()
                            line = hist[-hp] if hp else ""; t.write(line)
                        continue
                    if k == K_DEL:
                        if line: line = line[:-1]; t.bs()
                    elif k == K_AC:
                        while line: line = line[:-1]; t.bs()
                    elif k >= 32 and len(line) < INMAX: line += chr(k); t.put(chr(k))
                t.write("\n")
                if line: hist.append(line); del hist[:-HIST]
                for out, clr, page in self.sh.line(line):
                    if clr: t.clear()
                    if page == "more": self.more(out, key)
                    elif page == "less": self.less(out, key)
                    else: t.write(out)
        except StopIteration:
            return self

    def more(self, out, key):
        """9 lines, then --more--: AC or q quits, EXE or down one more line, anything else a page."""
        t, n, lim = self.t, 0, PAGE
        for ch in out:
            if n == lim:
                t.write("--more--"); k = key()
                for _ in range(8): t.bs()
                if k in (K_AC, ord("q")): return
                n, lim = 0, 1 if k in (K_EXE, K_DOWN) else PAGE
            t.put(ch)
            if ch == "\n": n += 1

    def less(self, out, key):
        """A viewer over the screen: 9 lines (cut at 24) and : or (end). Up/down/EXE a line, space a page,
        AC or q quits and puts the screen back."""
        t, L, top = self.t, out.splitlines(), 0
        t.save()
        while True:
            t.clear()
            for u in range(PAGE):
                if top + u < len(L): t.write(L[top + u][:COLS])
                t.put("\n")
            t.write("(end)" if top + PAGE >= len(L) else ":")
            k = key()
            if k in (K_AC, ord("q")): t.restore(); return
            if k in (K_EXE, K_DOWN):
                if top + PAGE < len(L): top += 1
            elif k == K_UP:
                if top: top -= 1
            elif k == 32: top = min(top + PAGE, max(0, len(L) - PAGE))


SESSION = [
    "cat /etc/motd", "uname -a", "ls", "cat fruit | sort | uniq", "grep apple fruit | wc",
    "echo hello casio > /tmp/hi", "cat /tmp/hi | rev", "cd /proc", "head -2 cpuinfo", "pwd", "help",
]

DEMOS = [
    "echo strawberry | grep -o r | wc -l", "echo banana | tr a o", "seq 100 | grep -c 7", "seq 5 | tac",
    "echo kiwi > /tmp/f", "echo apple >> /tmp/f", "echo fig >> /tmp/f", "sort /tmp/f",
    "grep -q root /etc/passwd && echo yes || echo no", "cat /proc/*", "echo \"rm -rf /\"",
]


def play(session=SESSION):
    """The demo: each line typed a character a frame, run, then a pause. Yields (image, ms)."""
    sh, t = Shell(), Term()
    for cmd in session:
        t.write("$ ")
        yield t.image(), 400
        for ch in cmd:
            t.write(ch); yield t.image(), 90
        yield t.image(), 300
        t.write("\n")
        for out, clr, _ in sh.line(cmd):
            if clr: t.clear()
            t.write(out)
        yield t.image(), 1500
    t.write("$ "); yield t.image(), 2000


def save_gif(path, frames, scale=3):
    from PIL import Image
    ims, ds = [], []
    for img, ms in frames:
        a = np.where(img, 40, 200).astype(np.uint8)
        a = np.pad(a, 2, constant_values=200).repeat(scale, 0).repeat(scale, 1)
        ims.append(Image.fromarray(a)); ds.append(ms)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ds, loop=0)


if __name__ == "__main__":
    sh = Shell()
    for cmd in SESSION:
        print("$ " + cmd); print("".join(out for out, _, _ in sh.line(cmd)), end="")
    save_gif(os.path.join(HERE, "minibox.gif"), play())
    save_gif(os.path.join(HERE, "minibox-demos.gif"), play(DEMOS))

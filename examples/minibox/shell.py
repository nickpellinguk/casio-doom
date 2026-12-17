"""minibox: a tiny Busybox-like shell for the fx-7000G, as a Python reference model.

The screen is the ELIZA terminal's 24 x 10 grid of 3 x 5 glyphs, used as a plain scrolling terminal:
output wraps at 24 characters, and the line being typed sits after the "$ " prompt.

Commands: echo ls cat grep [-v] [-c] [-o] [-q] wc [-l] head tail tac nl tr cut -cA-B pwd cd uname clear help rev sort [-r]
uniq [-c] yes seq true false more less; "a | b" pipes, "a; b", "a && b", "a || b" run
in turn on the exit status (0, or 1: an error, false, or grep finding nothing; echo $? shows it), "> f" writes
a file (kept in RAM until power-off). Numbers are 8-bit; any command's output stops at 255 characters. The files in ROM are a small fixed tree.

    python3 examples/minibox/shell.py        # play the demo session: minibox.gif, and print it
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
BIN = sorted("cat cd clear cut echo false grep head help less ls more nl pwd rev seq sort tac tail tr true uname uniq wc yes".split())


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


NTOK = 16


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
        pre = a.rstrip("/") + "/"
        names = {k[len(pre):].split("/")[0] for k in list(self.files()) + list(DIRS) if k.startswith(pre) and k != a}
        return sorted(names)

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
            if len(args) < 2: raise OSError("tr: missing operand")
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
        if cmd in ("true", "false"): self.rc = int(cmd == "false"); return ""
        raise OSError(f"{cmd}: not found")

    # a line: pipelines joined by ; && ||. A pipeline: commands joined by |, then maybe > file.
    def tokens(self, text):
        """Words, and | || & && ; > (at most NTOK tokens, as the VM keeps)."""
        toks, i = [], 0
        while i < len(text) and len(toks) < NTOK:
            ch = text[i]
            if ch == " ": i += 1
            elif ch in "|&" and text[i + 1:i + 2] == ch: toks.append(ch * 2); i += 2
            elif ch in "|>;&": toks.append(ch); i += 1
            else:
                j = i
                while j < len(text) and text[j] not in " |>;&": j += 1
                toks.append(text[i:j]); i = j
        return toks

    @staticmethod
    def syntax_ok(toks):
        st = 0                                  # 0 want a command, 1 in one, 2 want the > file, 3 after it
        for t in toks:
            if t in (";", "&&", "||"):
                if st not in (1, 3): return False
                st = 0
            elif t == "|":
                if st != 1: return False
                st = 0
            elif t == ">":
                if st != 1: return False
                st = 2
            elif t == "&": return False
            elif st == 3: return False
            else: st = 1 if st in (0, 1) else 3
        return st in (1, 3)

    def line(self, text):
        """Run one typed line: yields (output, clear the screen?, pager) for each pipeline as it runs."""
        toks = self.tokens(text)
        if not toks: return
        if not self.syntax_ok(toks):
            self.status = 1; yield "syntax error\n", False, None; return
        sep, k = ";", 0
        while k < len(toks):
            j = k
            while j < len(toks) and toks[j] not in (";", "&&", "||"): j += 1
            if sep == ";" or (sep == "&&") == (self.status == 0): yield self.pipeline(toks[k:j])
            if j < len(toks): sep = toks[j]
            k = j + 1

    def pipeline(self, toks):
        toks = [str(self.status) if t == "$?" else t for t in toks]
        target = None
        if ">" in toks: target = toks[toks.index(">") + 1]; toks = toks[:toks.index(">")]
        stages = [[]]
        for t in toks:
            if t == "|": stages.append([])
            else: stages[-1].append(t)
        if stages == [["clear"]] and target is None:
            self.status = 0; return "", True, None
        data, page = "", None
        try:
            for argv in stages:
                self.rc = 0
                data = self.run(argv, data)[:255]
                page = argv[0] if argv[0] in ("more", "less") else None
            if target:
                page = None
                a = self.path(target)
                if not a.startswith("/tmp/"):
                    raise OSError(f"{target}: read-only")
                self.ram[a] = data; data = ""
            self.status = self.rc
        except OSError as e:
            self.status = 1; return f"{e}\n", False, None
        return data, False, page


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
INMAX, PAGE = 60, 9


class Console:
    """The whole machine as the user sees it: run(keys) types into it until the keys run out."""
    def __init__(self):
        self.sh, self.t = Shell(), Term()
        self.t.write(ROMFS["/etc/motd"])

    def run(self, keys):
        it, t = iter(keys), self.t
        key = lambda: next(it)
        try:
            while True:
                t.write("$ "); line = ""
                while True:
                    k = key()
                    if k == K_EXE: break
                    if k == K_DEL:
                        if line: line = line[:-1]; t.bs()
                    elif k == K_AC:
                        while line: line = line[:-1]; t.bs()
                    elif k >= 32 and len(line) < INMAX: line += chr(k); t.put(chr(k))
                t.write("\n")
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

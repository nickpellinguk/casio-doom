"""minibox: a tiny Busybox-like shell for the fx-7000G, as a Python reference model.

The screen is the ELIZA terminal's 24 x 10 grid of 3 x 5 glyphs, used as a plain scrolling terminal:
output wraps at 24 characters, and the line being typed sits after the "$ " prompt.

Commands: echo ls cat grep wc head pwd cd uname clear help rev sort uniq; "a | b" pipes, "> f" writes
a file (kept in RAM until power-off). The files in ROM are a small fixed tree.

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
BIN = "cat cd clear echo grep head help ls pwd rev sort uname uniq wc".split()


class Shell:
    def __init__(self):
        self.ram = {}                       # path -> text
        self.cwd = "/home/casio"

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
            return "".join(self.read(a) for a in args) if args else inp
        if cmd == "echo": return " ".join(args) + "\n"
        if cmd == "pwd": return self.cwd + "\n"
        if cmd == "cd":
            a = self.path(args[0] if args else "/home/casio")
            if a not in DIRS: raise OSError(f"cd: {args[0]}: no dir")
            self.cwd = a; return ""
        if cmd == "ls":
            return "".join(n + "\n" for d in (args or ["."]) for n in self.ls(d))
        if cmd == "cat": return src()
        if cmd == "grep":
            if not args: raise OSError("grep: no pattern")
            pat, args = args[0], args[1:]
            return "".join(l + "\n" for l in lines(src()) if pat in l)
        if cmd == "wc":
            t = src(); return f"{len(lines(t))} {len(t.split())} {len(t)}\n"
        if cmd == "head":
            n = 5
            if args[:1] and args[0].startswith("-") and args[0][1:].isdigit(): n = int(args[0][1:]); args = args[1:]
            return "".join(l + "\n" for l in lines(src())[:n])
        if cmd == "rev": return "".join(l[::-1] + "\n" for l in lines(src()))
        if cmd == "sort": return "".join(l + "\n" for l in sorted(lines(src())))
        if cmd == "uniq":
            out = []
            for l in lines(src()):
                if not out or out[-1] != l: out.append(l)
            return "".join(l + "\n" for l in out)
        if cmd == "uname": return ("minibox 0.1 fx7000g\n" if args[:1] == ["-a"] else "minibox\n")
        if cmd == "help": return "".join(" ".join(BIN[i:i + 5]) + "\n" for i in range(0, len(BIN), 5))
        raise OSError(f"{cmd}: not found")

    def line(self, text):
        """Run one typed line; returns (output text, clear screen?)."""
        text = text.strip()
        if not text: return "", False
        if text == "clear": return "", True
        target = None
        if ">" in text:
            text, target = text.split(">", 1); target = target.strip()
        data = ""
        try:
            for stage in text.split("|"):
                argv = stage.split()
                if not argv: raise OSError("syntax error")
                data = self.run(argv, data)
            if target:
                a = self.path(target)
                if not a.startswith("/tmp/"):
                    raise OSError(f"{target}: read-only")
                self.ram[a] = data; data = ""
        except OSError as e:
            data = f"{e}\n"
        return data, False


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
        out, clr = sh.line(cmd)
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
        out, _ = sh.line(cmd); print("$ " + cmd); print(out, end="")
    save_gif(os.path.join(HERE, "minibox.gif"), play())

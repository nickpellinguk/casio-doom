"""The minibox shell as VM code (vm.py), built from shell.py's file tree. Its output must match shell.py.

    python3 examples/minibox/prog.py       runs test lines in the Python VM against the model
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import shell as SH
from vm import Prog, VM, K_DEL, K_AC, K_EXE, K_UP, K_DOWN

# RAM
VARS, STACK, LINE, BUF0, BUF1, PATH, CWD, TOKS = 0x4000, 0x4080, 0x4100, 0x4200, 0x4300, 0x4400, 0x4500, 0x4600
SORTS, SORTL = 0x5200, 0x5300                           # sort: line starts, lengths
TMPN, TMPL, TMPD, NSLOT = 0x4700, 0x4800, 0x4900, 6         # /tmp: slot names [n, path], lengths, data pages
INMAX, NTOK, PAGE = 60, 16, 9
HISTB, TB = 0x5500, 0x5600                                  # 4 history lines (64 bytes each); token texts
QM = LINE + 200                                          # the "$?" text: the last status
CODE = 0x8010                                             # the program (in ROM)

CMDS = ["echo", "pwd", "cd", "ls", "cat", "grep", "wc", "head", "rev", "sort", "uniq", "uname", "help", "clear",
        "tail", "tac", "nl", "tr", "cut", "yes", "seq", "true", "false", "more", "less", "rm"]
MSG = {"nofile": ": no such file", "isdir": ": is a dir", "nodir": ": no dir", "notfound": ": not found",
       "syntax": "syntax error", "nopat": "grep: no pattern", "ro": ": read-only", "nospace": ": no space",
       "cd": "cd: ", "uname": "minibox", "unamea": "minibox 0.1 fx7000g", "home": "/home/casio",
       "tr": "tr: missing operand", "rm": "rm: missing operand", "cut": "cut: bad list", "seq": "seq: bad number",
       "help": "".join(" ".join(SH.BIN[i:i + 5]) + "\n" for i in range(0, len(SH.BIN), 5)), "tmp": "/tmp/"}


def files_blob():
    f = dict(SH.ROMFS); f.update({"/bin/" + b: "" for b in SH.BIN})
    out = bytearray()
    for p, t in f.items():
        assert len(t) < 256
        out += bytes([len(p)]) + p.encode() + bytes([len(t)]) + t.encode()
    return bytes(out + b"\0")


def dirs_blob():
    return b"".join(bytes([len(d)]) + d.encode() for d in sorted(SH.DIRS) if d != "/") + b"\0"


def build(base=CODE):
    p = Prog(base)
    V = p.var
    c, t, u, i, j, k, n, r = (V(x) for x in "c t u i j k n r".split())
    LN, TK, X, Y, F, G = (V(x, 2) for x in ["LN", "TK", "X", "Y", "F", "G"])
    XN, YN, FN, GN = V("XN"), V("YN"), V("FN"), V("GN")
    IN, OUT, INN, OUTN, PP, CW, PN, CWN = V("IN", 2), V("OUT", 2), V("INN"), V("OUTN"), V("PP", 2), V("CW", 2), V("PN"), V("CWN")
    NT, TI, A0, AC, ERR, Z0, ONE, NL, SP = V("NT"), V("TI"), V("A0"), V("AC"), V("ERR"), V("Z0"), V("ONE"), V("NL"), V("SP")
    W, WN, D, S1, S2, LCT, WCT = V("W", 2), V("WN"), V("D", 2), V("S1"), V("S2"), V("LCT"), V("WCT")
    TN, TL, TD, LS, Q = V("TN", 2), V("TL", 2), V("TD", 2), V("LS", 2), V("Q", 2)
    BQ, BN, BI, BF, S1X = V("BQ", 2), V("BN"), V("BI"), V("BF"), V("S1X")
    SA, SB, GV, GC = V("SA", 2), V("SB", 2), V("GV"), V("GC")
    MOD, TOP, GO = V("MOD"), V("TOP"), V("GO")
    ST, CST, SEP, PS, GQ = V("ST"), V("CST"), V("SEP"), V("PS"), V("GQ")
    TBN, TBP, QC, QD, GG, GF = V("TBN"), V("TBP", 2), V("QC"), V("QD"), V("GG"), V("GF")
    HH, HN, HP, H = V("HH"), V("HN"), V("HP"), V("H", 2)
    D0, DP, PT, PTN, GT, INS, MC, RK, AP = V("D0"), V("DP", 2), V("PT", 2), V("PTN"), V("GT"), V("INS"), V("MC"), V("RK"), V("AP")
    gp, gs, gst, gmk = V("gp"), V("gs"), V("gst"), V("gmk")
    lab = iter(range(10 ** 6))
    L = lambda: f"_{next(lab)}"

    def ldp(ptr, addr): p.LDP(ptr, addr)
    def call(x): p.CALL(x)

    # ------------------------------------------------ start
    p.LDI(Z0, 0); p.LDI(ONE, 1); p.LDI(NL, 10); p.LDI(SP, 32); p.LDI(ST, 0); ldp(TBP, TB); p.LDI(HH, 0); p.LDI(HN, 0)
    ldp(LN, LINE); ldp(TK, TOKS); ldp(TN, TMPN); ldp(TL, TMPL); ldp(CW, CWD); ldp(PP, PATH); ldp(SA, SORTS); ldp(SB, SORTL)
    p.LDI(i, 0); p.LDI(t, 0)
    p.label("clrs"); p.STB(t, TL, i); p.ADDI(i, 1); p.CMPI(i, NSLOT); p.JNZ("clrs")
    p.LDI(i, 0); p.label("clrn"); p.LDP(X, TMPN); p.STB(t, TN, i); p.ADDI(i, 32); p.CMPI(i, 32 * NSLOT); p.JNZ("clrn")
    ldp(F, "m_home"); p.LDI(i, 0); p.LDB(FN, F, i); p.ADDP(F, ONE)            # cwd = /home/casio
    p.LDI(i, 0); p.label("cwi"); p.LDB(t, F, i); p.STB(t, CW, i); p.ADDI(i, 1); p.CMP(i, FN); p.JNZ("cwi")
    p.MOV(CWN, FN)
    # motd
    ldp(F, "motd"); p.LDI(i, 0); p.LDB(FN, F, i); p.ADDP(F, ONE); call("puts")

    # ------------------------------------------------ the shell loop
    p.label("loop")
    p.LDI(c, ord("$")); p.PUTC(c); p.PUTC(SP)
    p.LDI(n, 0); p.LDI(HP, 0)
    p.label("rl")
    p.KEY(c)
    p.CMPI(c, K_EXE); p.JZ("rlx")
    p.CMPI(c, K_UP); p.JNZ("rlh1"); p.CMP(HP, HN); p.JZ("rl"); p.ADDI(HP, 1); p.JMP("rlh")
    p.label("rlh1"); p.CMPI(c, K_DOWN); p.JNZ("rlh9"); p.CMPI(HP, 0); p.JZ("rl"); p.ADDI(HP, 0xFF)
    p.label("rlh"); p.CMPI(n, 0); p.JZ("rlh2"); p.ADDI(n, 0xFF); p.BS(); p.JMP("rlh")        # erase the line,
    p.label("rlh2"); p.CMPI(HP, 0); p.JZ("rl")                                                # then history HP
    p.MOV(t, HH); p.ADDI(t, 4); p.SUB(t, HP); p.CMPI(t, 4); p.JC("rlh3"); p.ADDI(t, 0xFC)
    p.label("rlh3"); call("hptr"); p.LDI(i, 0); p.LDB(n, H, i); p.ADDP(H, ONE)
    p.label("rlh4"); p.CMP(i, n); p.JZ("rl"); p.LDB(c, H, i); p.STB(c, LN, i); p.PUTC(c); p.ADDI(i, 1); p.JMP("rlh4")
    p.label("rlh9")
    p.CMPI(c, K_DEL); p.JNZ("rl1")
    p.CMPI(n, 0); p.JZ("rl"); p.ADDI(n, 0xFF); p.BS(); p.JMP("rl")
    p.label("rl1"); p.CMPI(c, K_AC); p.JNZ("rl2")
    p.label("rlac"); p.CMPI(n, 0); p.JZ("rl"); p.ADDI(n, 0xFF); p.BS(); p.JMP("rlac")
    p.label("rl2"); p.CMPI(c, 32); p.JC("rl"); p.CMPI(n, INMAX); p.JNC("rl")
    p.STB(c, LN, n); p.ADDI(n, 1); p.PUTC(c); p.JMP("rl")
    p.label("rlx"); p.PUTC(NL)
    p.CMPI(n, 0); p.JZ("rlx2"); p.MOV(t, HH); call("hptr"); p.LDI(i, 0); p.STB(n, H, i); p.ADDP(H, ONE)   # keep it
    p.label("rlx1b"); p.CMP(i, n); p.JZ("rlx1c"); p.LDB(c, LN, i); p.STB(c, H, i); p.ADDI(i, 1); p.JMP("rlx1b")
    p.label("rlx1c"); p.ADDI(HH, 1); p.CMPI(HH, 4); p.JNZ("rlx1d"); p.LDI(HH, 0)
    p.label("rlx1d"); p.CMPI(HN, 4); p.JZ("rlx2"); p.ADDI(HN, 1)
    p.label("rlx2")
    call("parse")
    p.CMPI(NT, 0); p.JZ("loop")
    call("synck"); p.CMPI(r, 1); p.JZ("ml0")
    ldp(F, "m_syntax"); p.LDI(i, 0); p.LDB(FN, F, i); p.ADDP(F, ONE); call("puts"); p.PUTC(NL); p.LDI(ST, 1); p.JMP("loop")
    p.label("ml0"); p.LDI(TI, 0); p.LDI(SEP, 3)                       # pipelines, each after ; && or ||
    p.label("pl"); p.CMPI(SEP, 4); p.JNZ("pl1"); p.CMPI(ST, 0); p.JNZ("nextpl"); p.JMP("run")
    p.label("pl1"); p.CMPI(SEP, 5); p.JNZ("run"); p.CMPI(ST, 0); p.JZ("nextpl")
    p.label("run"); p.MOV(c, ST); p.ADDI(c, ord("0")); p.LDI(t, QM - LINE); p.STB(c, LN, t)   # $?
    call("exec")
    p.LDI(ST, 1); p.CMPI(ERR, 1); p.JZ("run2"); p.LDI(ST, 0); p.CMPI(ERR, 2); p.JZ("run2"); p.MOV(ST, CST)
    p.label("run2"); p.CMPI(ERR, 2); p.JNZ("lpr"); p.CLS(); p.JMP("nextpl")              # clear
    p.label("lpr"); p.MOV(F, OUT); p.MOV(F + 1, OUT + 1); p.MOV(FN, OUTN)
    p.CMPI(ERR, 0); p.JNZ("lpp"); p.CMPI(MOD, 1); p.JZ("more"); p.CMPI(MOD, 2); p.JZ("less")
    p.label("lpp"); call("puts")
    p.label("nextpl"); p.CMP(TI, NT); p.JZ("loop"); call("tok"); p.ADDI(TI, 1); p.CMPI(k, 3); p.JC("nextpl")
    p.MOV(SEP, k); p.JMP("pl")

    # synck: r = 1 if the tokens make a line: [cmd {| cmd} [> word]] joined by ; && ||, no lone &
    p.label("synck"); p.LDI(t, 0); p.LDI(TI, 0)              # t: 0 want a command, 1 in one, 2 want the file, 3 after
    p.label("sy1"); p.CMP(TI, NT); p.JZ("sy8"); p.MOV(u, TI); p.ADDI(u, 2 * NTOK); p.LDB(k, TK, u); p.ADDI(TI, 1)
    p.CMPI(k, 6); p.JZ("syb"); p.CMPI(k, 3); p.JC("sy2")
    p.CMPI(t, 1); p.JZ("sy0"); p.CMPI(t, 3); p.JNZ("syb")
    p.label("sy0"); p.LDI(t, 0); p.JMP("sy1")
    p.label("sy2"); p.CMPI(k, 0); p.JZ("sy4"); p.CMPI(t, 1); p.JNZ("syb"); p.LDI(t, 0)
    p.CMPI(k, 1); p.JZ("sy1"); p.LDI(t, 2); p.JMP("sy1")
    p.label("sy4"); p.CMPI(t, 3); p.JZ("syb"); p.CMPI(t, 2); p.JNZ("sy5"); p.LDI(t, 3); p.JMP("sy1")
    p.label("sy5"); p.LDI(t, 1); p.JMP("sy1")
    p.label("sy8"); p.LDI(r, 1); p.CMPI(t, 1); p.JZ("sy9"); p.CMPI(t, 3); p.JZ("sy9")
    p.label("syb"); p.LDI(r, 0)
    p.label("sy9"); p.RET()

    # more: OUT with a --more-- prompt after every LCT lines (BN: lines allowed)
    p.label("more"); p.LDI(LCT, 0); p.LDI(BN, PAGE); p.LDI(i, 0)
    p.label("mo1"); p.CMP(i, FN); p.JZ("nextpl"); p.CMP(LCT, BN); p.JNZ("mo3")
    ldp(G, "m_more"); p.LDI(j, 0)
    p.label("mo2"); p.LDB(c, G, j); p.PUTC(c); p.ADDI(j, 1); p.CMPI(j, 8); p.JNZ("mo2")
    p.KEY(c)
    p.label("mo2b"); p.BS(); p.ADDI(j, 0xFF); p.JNZ("mo2b")
    p.CMPI(c, K_AC); p.JZ("nextpl"); p.CMPI(c, ord("q")); p.JZ("nextpl")
    p.LDI(LCT, 0); p.LDI(BN, PAGE); p.CMPI(c, K_EXE); p.JZ("mo2c"); p.CMPI(c, K_DOWN); p.JNZ("mo3")
    p.label("mo2c"); p.LDI(BN, 1)
    p.label("mo3"); p.LDB(c, F, i); p.PUTC(c); p.ADDI(i, 1); p.CMPI(c, 10); p.JNZ("mo1"); p.ADDI(LCT, 1); p.JMP("mo1")

    # less: a viewer over a saved screen; the lines of OUT in SORTS / SORTL, TOP the first shown
    p.label("less"); p.MOV(IN, OUT); p.MOV(IN + 1, OUT + 1); p.MOV(INN, OUTN); call("lntab"); p.LDI(TOP, 0); p.SAVE()
    p.label("le1"); p.CLS(); p.LDI(BI, 0)
    p.label("le2"); p.MOV(k, TOP); p.ADD(k, BI); p.CMP(k, WCT); p.JNC("le4")
    p.LDB(u, SA, k); p.MOV(X, IN); p.MOV(X + 1, IN + 1); p.ADDP(X, u); p.LDB(XN, SB, k)
    p.CMPI(XN, 24); p.JC("le3"); p.LDI(XN, 24)
    p.label("le3"); p.LDI(j, 0)
    p.label("le3b"); p.CMP(j, XN); p.JZ("le4"); p.LDB(c, X, j); p.PUTC(c); p.ADDI(j, 1); p.JMP("le3b")
    p.label("le4"); p.PUTC(NL); p.ADDI(BI, 1); p.CMPI(BI, PAGE); p.JNZ("le2")
    ldp(G, "m_end"); p.LDI(GN, 5); p.MOV(k, TOP); p.ADDI(k, PAGE); p.CMP(k, WCT); p.JNC("le5")
    ldp(G, "m_colon"); p.LDI(GN, 1)
    p.label("le5"); p.LDI(j, 0)
    p.label("le5b"); p.LDB(c, G, j); p.PUTC(c); p.ADDI(j, 1); p.CMP(j, GN); p.JNZ("le5b")
    p.KEY(c)
    p.CMPI(c, K_AC); p.JZ("le9"); p.CMPI(c, ord("q")); p.JZ("le9")
    p.CMPI(c, K_UP); p.JNZ("le6"); p.CMPI(TOP, 0); p.JZ("le1"); p.ADDI(TOP, 0xFF); p.JMP("le1")
    p.label("le6"); p.CMPI(c, 32); p.JZ("le7"); p.CMPI(c, K_EXE); p.JZ("le6b"); p.CMPI(c, K_DOWN); p.JNZ("le1")
    p.label("le6b"); p.CMP(k, WCT); p.JNC("le1"); p.ADDI(TOP, 1); p.JMP("le1")        # k = TOP + 9
    p.label("le7"); p.MOV(u, WCT); p.ADDI(u, 256 - PAGE); p.JNC("le7z")                 # u = WCT - 9, or 0
    p.CMP(k, u); p.JC("le7b"); p.MOV(TOP, u); p.JMP("le1")
    p.label("le7b"); p.MOV(TOP, k); p.JMP("le1")
    p.label("le7z"); p.LDI(TOP, 0); p.JMP("le1")
    p.label("le9"); p.LOAD(); p.JMP("nextpl")

    # puts: F, FN to the terminal
    p.label("puts"); p.LDI(i, 0)
    p.label("pu1"); p.CMP(i, FN); p.JZ("pu2"); p.LDB(c, F, i); p.PUTC(c); p.ADDI(i, 1); p.JMP("pu1")
    p.label("pu2"); p.RET()

    # parse: LINE[0:n] -> tokens (start, len, kind 0 word / 1 '|' / 2 '>'), NT
    p.label("parse"); p.LDI(NT, 0); p.LDI(i, 0); p.LDI(TBN, 0)
    p.label("pa1"); p.CMP(i, n); p.JZ("pa9")
    p.LDB(c, LN, i)
    p.CMPI(c, 32); p.JNZ("pa2"); p.ADDI(i, 1); p.JMP("pa1")
    p.label("pa2"); p.CMPI(NT, NTOK); p.JZ("pa9")
    p.STB(TBN, TK, NT); p.LDI(k, 0); p.LDI(GF, 0)
    p.MOV(u, c)                                                       # kinds: 1 | 2 > (>> flag 2) 3 ; 4 && 5 || 6 &
    p.CMPI(c, ord("|")); p.JNZ("pa3"); p.LDI(k, 1); p.LDI(t, 5); p.JMP("pad")
    p.label("pa3"); p.CMPI(c, ord("&")); p.JNZ("pa3b"); p.LDI(k, 6); p.LDI(t, 4); p.JMP("pad")
    p.label("pa3b"); p.CMPI(c, ord(">")); p.JNZ("pa3c"); p.LDI(k, 2); p.LDI(j, 1); p.ADDI(i, 1)
    p.CMP(i, n); p.JZ("pa8"); p.LDB(c, LN, i); p.CMPI(c, ord(">")); p.JNZ("pa8"); p.LDI(GF, 2); p.ADDI(i, 1); p.JMP("pa8")
    p.label("pa3c"); p.CMPI(c, ord(";")); p.JNZ("pa5"); p.LDI(k, 3)
    p.label("pa4"); p.LDI(j, 1); p.ADDI(i, 1); p.JMP("pa8")
    p.label("pad"); p.LDI(j, 1); p.ADDI(i, 1); p.CMP(i, n); p.JZ("pa8"); p.LDB(c, LN, i); p.CMP(c, u); p.JNZ("pa8")
    p.MOV(k, t); p.LDI(j, 2); p.ADDI(i, 1); p.JMP("pa8")                # || or &&
    p.label("pa5"); p.LDI(j, 0); p.LDI(QC, 0); p.LDI(QD, 0); p.LDI(GG, 0)   # a word, decoded into TB
    p.CMPI(c, ord("~")); p.JNZ("pa6"); p.MOV(t, i); p.ADDI(t, 1); p.CMP(t, n); p.JZ("pat")
    p.LDB(c, LN, t)
    for ch in " |>;&/": p.CMPI(c, ord(ch)); p.JZ("pat")
    p.JMP("pa6")
    p.label("pat"); ldp(F, "m_home"); p.LDI(t, 0); p.LDB(FN, F, t); p.ADDP(F, ONE)            # ~: the home dir
    p.label("pat1"); p.LDB(c, F, t); call("tbput"); p.ADDI(t, 1); p.CMP(t, FN); p.JNZ("pat1"); p.ADDI(i, 1)
    p.label("pa6"); p.CMP(i, n); p.JZ("pa7"); p.LDB(c, LN, i)
    p.CMPI(QC, 0); p.JZ("pa6n")
    p.CMP(c, QC); p.JNZ("pa6p"); p.LDI(QC, 0); p.JMP("pa6x")               # in quotes: all but the quote
    p.label("pa6n")
    for ch in " |>;&": p.CMPI(c, ord(ch)); p.JZ("pa7")
    p.CMPI(c, ord('"')); p.JZ("pa6q"); p.CMPI(c, ord("'")); p.JNZ("pa6g")
    p.label("pa6q"); p.MOV(QC, c); p.LDI(QD, 1); p.JMP("pa6x")
    p.label("pa6g"); p.CMPI(c, ord("*")); p.JZ("pa6s"); p.CMPI(c, ord("?")); p.JNZ("pa6p")
    p.label("pa6s"); p.LDI(GG, 1)
    p.label("pa6p"); call("tbput")
    p.label("pa6x"); p.ADDI(i, 1); p.JMP("pa6")
    p.label("pa7"); p.CMPI(QD, 0); p.JNZ("pa8"); p.MOV(GF, GG)                # wildcards only without quotes
    p.label("pa8"); p.MOV(t, NT); p.ADDI(t, NTOK); p.STB(j, TK, t); p.ADDI(t, NTOK); p.STB(k, TK, t)
    p.ADDI(t, NTOK); p.STB(GF, TK, t)
    p.ADDI(NT, 1); p.JMP("pa1")
    p.label("pa9"); p.RET()

    # hptr: H = history slot t (64 bytes each)
    p.label("hptr"); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t)
    ldp(H, HISTB); p.ADDP(H, t); p.RET()
    # tbput: c to the token texts (TB, at most 255), j += 1
    p.label("tbput"); p.CMPI(TBN, 255); p.JZ("tbp9"); p.STB(c, TBP, TBN); p.ADDI(TBN, 1); p.ADDI(j, 1)
    p.label("tbp9"); p.RET()

    # tok: token TI -> X, XN; kind in k
    p.label("tok"); p.LDB(t, TK, TI); ldp(X, TB); p.ADDP(X, t)
    p.MOV(t, TI); p.ADDI(t, NTOK); p.LDB(XN, TK, t); p.ADDI(t, NTOK); p.LDB(k, TK, t)
    p.CMPI(XN, 2); p.JNZ("tk9"); p.LDI(t, 0); p.LDB(t, X, t); p.CMPI(t, ord("$")); p.JNZ("tk9")       # $?: the status
    p.LDI(t, 1); p.LDB(t, X, t); p.CMPI(t, ord("?")); p.JNZ("tk9"); ldp(X, QM); p.LDI(XN, 1)
    p.label("tk9"); p.RET()

    # out: c to OUT (at most 255 bytes); outx: X, XN; outm: the message at F (n, chars)
    p.label("out"); p.CMPI(OUTN, 255); p.JZ("out1"); p.STB(c, OUT, OUTN); p.ADDI(OUTN, 1)
    p.label("out1"); p.RET()
    p.label("outx"); p.LDI(j, 0)
    p.label("ox1"); p.CMP(j, XN); p.JZ("ox2"); p.LDB(c, X, j); call("out"); p.ADDI(j, 1); p.JMP("ox1")
    p.label("ox2"); p.RET()
    p.label("outm"); p.LDI(j, 0); p.LDB(GN, F, j); p.ADDP(F, ONE)
    p.label("om1"); p.CMP(j, GN); p.JZ("om2"); p.LDB(c, F, j); call("out"); p.ADDI(j, 1); p.JMP("om1")
    p.label("om2"); p.RET()
    # err: OUT = X + the message at F, newline; ERR = 1.  errm: just the message at F
    p.label("err"); p.LDI(OUTN, 0); call("outx"); call("outm"); p.MOV(c, NL); call("out"); p.LDI(ERR, 1); p.RET()
    p.label("errm"); p.LDI(OUTN, 0); call("outm"); p.MOV(c, NL); call("out"); p.LDI(ERR, 1); p.RET()

    # eq: X, XN == Y, YN -> r (1 equal); pre: Y, YN starts X, XN (r = 1)
    p.label("eq"); p.LDI(r, 0); p.CMP(XN, YN); p.JNZ("eq9")
    p.label("pre"); p.LDI(r, 0); p.CMP(YN, XN); p.JC("eq9"); p.LDI(j, 0)
    p.label("eq1"); p.CMP(j, XN); p.JZ("eq8"); p.LDB(c, X, j); p.LDB(t, Y, j); p.CMP(c, t); p.JNZ("eq9")
    p.ADDI(j, 1); p.JMP("eq1")
    p.label("eq8"); p.LDI(r, 1)
    p.label("eq9"); p.RET()

    # path: X, XN -> PATH, PN (absolute, normalized; root is empty)
    p.label("path"); p.LDI(PN, 0); p.LDI(i, 0)
    p.CMPI(XN, 0); p.JZ("pt0"); p.LDB(c, X, i); p.CMPI(c, ord("/")); p.JZ("pt1")
    p.label("pt0"); p.CMP(i, CWN); p.JZ("pt1"); p.LDB(c, CW, i); p.STB(c, PP, i); p.ADDI(i, 1); p.JMP("pt0")
    p.label("pt1"); p.MOV(PN, i); p.LDI(i, 0)                         # then each component of X
    p.label("pt2"); p.CMP(i, XN); p.JZ("pt9"); p.LDB(c, X, i); p.CMPI(c, ord("/")); p.JNZ("pt3"); p.ADDI(i, 1); p.JMP("pt2")
    p.label("pt3"); p.MOV(u, i)                                       # component X[u:i]
    p.label("pt4"); p.CMP(i, XN); p.JZ("pt5"); p.LDB(c, X, i); p.CMPI(c, ord("/")); p.JZ("pt5"); p.ADDI(i, 1); p.JMP("pt4")
    p.label("pt5"); p.MOV(t, i); p.SUB(t, u)
    p.CMPI(t, 1); p.JNZ("pt6"); p.LDB(c, X, u); p.CMPI(c, ord(".")); p.JZ("pt2")
    p.label("pt6"); p.CMPI(t, 2); p.JNZ("pt8"); p.LDB(c, X, u); p.CMPI(c, ord(".")); p.JNZ("pt8")
    p.MOV(c, u); p.ADDI(c, 1); p.LDB(c, X, c); p.CMPI(c, ord(".")); p.JNZ("pt8")
    p.label("pt7"); p.CMPI(PN, 0); p.JZ("pt2"); p.ADDI(PN, 0xFF); p.LDB(c, PP, PN); p.CMPI(c, ord("/")); p.JNZ("pt7")
    p.JMP("pt2")
    p.label("pt8"); p.LDI(c, ord("/")); p.STB(c, PP, PN); p.ADDI(PN, 1)
    p.label("pt8b"); p.CMP(u, i); p.JZ("pt2"); p.LDB(c, X, u); p.STB(c, PP, PN); p.ADDI(PN, 1); p.ADDI(u, 1); p.JMP("pt8b")
    p.label("pt9"); p.RET()

    # isdir: PATH -> r (root, or in DIRS)
    p.label("isdir"); p.LDI(r, 1); p.CMPI(PN, 0); p.JZ("id9")
    p.MOV(X, PP); p.MOV(X + 1, PP + 1); p.MOV(XN, PN); ldp(D, "dirs")
    p.label("id1"); p.LDI(i, 0); p.LDB(YN, D, i); p.LDI(r, 0); p.CMPI(YN, 0); p.JZ("id9")
    p.MOV(Y, D); p.MOV(Y + 1, D + 1); p.ADDP(Y, ONE); call("eq"); p.CMPI(r, 1); p.JZ("id9")
    p.ADDP(D, YN); p.ADDP(D, ONE); p.JMP("id1")
    p.label("id9"); p.RET()

    # find: PATH -> r = 1 and F, FN its text (ROM files, then /tmp slots)
    p.label("find"); p.MOV(X, PP); p.MOV(X + 1, PP + 1); p.MOV(XN, PN); ldp(D, "files")
    p.label("fi1"); p.LDI(i, 0); p.LDB(YN, D, i); p.LDI(r, 0); p.CMPI(YN, 0); p.JZ("fi5")
    p.MOV(Y, D); p.MOV(Y + 1, D + 1); p.ADDP(Y, ONE); call("eq")
    p.ADDP(D, YN); p.ADDP(D, ONE); p.LDI(i, 0); p.LDB(FN, D, i); p.ADDP(D, ONE)
    p.CMPI(r, 1); p.JNZ("fi2"); p.MOV(F, D); p.MOV(F + 1, D + 1); p.RET()
    p.label("fi2"); p.ADDP(D, FN); p.JMP("fi1")
    p.label("fi5"); call("slot"); p.CMPI(r, 1); p.JNZ("fi9")             # a /tmp file
    p.LDB(FN, TL, k); ldp(F, TMPD); p.ADDP(F, Z0); p.MOV(t, k); p.ADD(F + 1, t)
    p.label("fi9"); p.RET()

    # slot: PATH -> r = 1 and k its /tmp slot; else r = 0 and k a free slot (or NSLOT)
    p.label("slot"); p.LDI(k, NSLOT); p.LDI(u, 0); p.MOV(X, PP); p.MOV(X + 1, PP + 1); p.MOV(XN, PN)
    p.label("sl1"); p.CMPI(u, NSLOT); p.JZ("sl8")
    p.MOV(t, u); p.ADD(t, u); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t)    # 32 u
    p.MOV(Y, TN); p.MOV(Y + 1, TN + 1); p.ADDP(Y, t); p.LDI(i, 0); p.LDB(YN, Y, i)
    p.CMPI(YN, 0); p.JNZ("sl2"); p.CMPI(k, NSLOT); p.JNZ("sl3"); p.MOV(k, u); p.JMP("sl3")
    p.label("sl2"); p.ADDP(Y, ONE); call("eq"); p.CMPI(r, 1); p.JNZ("sl3"); p.MOV(k, u); p.RET()
    p.label("sl3"); p.ADDI(u, 1); p.JMP("sl1")
    p.label("sl8"); p.LDI(r, 0); p.RET()

    # ------------------------------------------------ exec: the tokens, as a pipeline
    p.label("exec"); p.LDI(ERR, 0); p.MOV(PS, TI); call("glob")         # the pipeline at TI
    ldp(IN, BUF0); ldp(OUT, BUF1); p.LDI(INN, 0)
    p.label("ex1"); p.MOV(A0, TI); p.LDI(MOD, 0); p.LDI(CST, 0)
    p.label("ex2"); p.CMP(TI, NT); p.JZ("ex3"); call("tok"); p.CMPI(k, 0); p.JNZ("ex3"); p.ADDI(TI, 1); p.JMP("ex2")
    p.label("ex3"); p.MOV(AC, TI); p.SUB(AC, A0); p.LDI(OUTN, 0)
    p.CMPI(AC, 0); p.JNZ("ex4"); ldp(F, "m_syntax"); call("errm"); p.RET()
    p.label("ex4"); call("cmd"); p.CMPI(ERR, 0); p.JNZ("ex9")
    p.CMP(TI, NT); p.JZ("ex9"); call("tok"); p.CMPI(k, 3); p.JNC("ex9"); p.ADDI(TI, 1)
    p.CMPI(k, 1); p.JNZ("ex5")
    p.MOV(t, IN); p.MOV(u, IN + 1); p.MOV(IN, OUT); p.MOV(IN + 1, OUT + 1); p.MOV(OUT, t); p.MOV(OUT + 1, u)
    p.MOV(INN, OUTN); p.JMP("ex1")
    p.label("ex5"); p.LDI(MOD, 0); p.MOV(u, TI); p.ADDI(u, 3 * NTOK - 1); p.LDB(RK, TK, u)    # 2: >>
    p.CMP(TI, NT); p.JZ("ex9"); call("tok")                # > target
    p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN)
    call("path"); ldp(Y, "m_tmp"); p.ADDP(Y, ONE); p.LDI(YN, 5)
    p.MOV(X, PP); p.MOV(X + 1, PP + 1); p.MOV(XN, YN)
    p.CMP(PN, YN); p.JC("ex6"); p.JZ("ex6")
    call("eq"); p.CMPI(r, 1); p.JNZ("ex6")
    call("slot"); p.MOV(AP, r); p.CMPI(k, NSLOT); p.JNZ("ex7")
    p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); ldp(F, "m_nospace"); call("err"); p.RET()
    p.label("ex6"); p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); ldp(F, "m_ro"); call("err"); p.RET()
    p.label("ex7")                                                      # slot k = PATH, OUT
    p.MOV(t, k); p.ADD(t, k); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t)
    p.MOV(Y, TN); p.MOV(Y + 1, TN + 1); p.ADDP(Y, t); p.LDI(i, 0); p.STB(PN, Y, i); p.ADDP(Y, ONE)
    p.label("ex8"); p.CMP(i, PN); p.JZ("ex8b"); p.LDB(c, PP, i); p.STB(c, Y, i); p.ADDI(i, 1); p.JMP("ex8")
    p.label("ex8b"); p.LDI(u, 0); p.CMPI(RK, 2); p.JNZ("ex8x"); p.CMPI(AP, 1); p.JNZ("ex8x"); p.LDB(u, TL, k)   # >>
    p.label("ex8x"); ldp(F, TMPD); p.MOV(t, k); p.ADD(F + 1, t); p.LDI(i, 0)
    p.label("ex8c"); p.CMP(i, OUTN); p.JZ("ex8d"); p.CMPI(u, 255); p.JZ("ex8d")
    p.LDB(c, OUT, i); p.STB(c, F, u); p.ADDI(i, 1); p.ADDI(u, 1); p.JMP("ex8c")
    p.label("ex8d"); p.STB(u, TL, k); p.LDI(OUTN, 0)
    p.label("ex9"); p.RET()

    # glob: expand the words flagged for wildcards in the pipeline at PS
    p.label("glob"); p.MOV(GT, PS)
    p.label("gl1"); p.CMP(GT, NT); p.JZ("gl9"); p.MOV(TI, GT); call("tok"); p.CMPI(k, 3); p.JNC("gl9")
    p.MOV(u, GT); p.ADDI(u, 3 * NTOK); p.LDB(t, TK, u); p.CMPI(t, 1); p.JNZ("gl8")
    p.LDI(t, 0); p.STB(t, TK, u); call("gexp")
    p.label("gl8"); p.ADDI(GT, 1); p.JMP("gl1")
    p.label("gl9"); p.MOV(TI, PS); p.RET()
    # gexp: token GT (X, XN): dir part D0 chars (DP), pattern PT; the matching names, sorted, replace it
    p.label("gexp"); p.LDI(i, 0); p.LDI(D0, 0)
    p.label("gx1"); p.CMP(i, XN); p.JZ("gx2"); p.LDB(c, X, i); p.ADDI(i, 1); p.CMPI(c, ord("/")); p.JNZ("gx1"); p.MOV(D0, i); p.JMP("gx1")
    p.label("gx2"); p.LDI(i, 0)
    p.label("gx3"); p.CMP(i, D0); p.JZ("gx4"); p.LDB(c, X, i); p.CMPI(c, ord("*")); p.JZ("gx9"); p.CMPI(c, ord("?")); p.JZ("gx9")
    p.ADDI(i, 1); p.JMP("gx3")
    p.label("gx4"); p.MOV(DP, X); p.MOV(DP + 1, X + 1); p.MOV(PT, X); p.MOV(PT + 1, X + 1); p.ADDP(PT, D0)
    p.MOV(PTN, XN); p.SUB(PTN, D0)
    p.CMPI(D0, 0); p.JNZ("gx5"); ldp(X, "m_dot"); p.LDI(XN, 1); p.JMP("gx6")
    p.label("gx5"); p.MOV(XN, D0); p.CMPI(XN, 1); p.JZ("gx6"); p.ADDI(XN, 0xFF)
    p.label("gx6"); call("path"); call("isdir"); p.CMPI(r, 1); p.JNZ("gx9")
    ldp(IN, BUF0); ldp(OUT, BUF1); p.LDI(OUTN, 0); call("names")
    p.MOV(IN, OUT); p.MOV(IN + 1, OUT + 1); p.MOV(INN, OUTN); p.LDI(i, 0); p.LDI(MC, 0); p.MOV(INS, GT)
    p.label("gq1"); call("nextl"); p.CMPI(r, 0); p.JZ("gq9"); call("gm"); p.CMPI(r, 1); p.JNZ("gq1")
    p.CMPI(MC, 0); p.JZ("gq2"); p.CMPI(NT, NTOK); p.JZ("gq9")
    p.label("gq2"); p.MOV(t, TBN); p.ADD(t, D0); p.JC("gq9"); p.ADD(t, XN); p.JC("gq9")
    p.CMPI(MC, 0); p.JZ("gq4"); p.ADDI(INS, 1); p.MOV(u, NT)                  # make room at INS
    p.label("gq3"); p.CMP(u, INS); p.JZ("gq3b"); p.ADDI(u, 0xFF)
    for o in range(4):
        p.MOV(t, u); p.ADDI(t, o * NTOK); p.LDB(c, TK, t); p.ADDI(t, 1); p.STB(c, TK, t)
    p.JMP("gq3")
    p.label("gq3b"); p.ADDI(NT, 1)
    p.label("gq4"); p.STB(TBN, TK, INS); p.LDI(j, 0); p.LDI(u, 0)              # the text: dir part, name
    p.label("gq5"); p.CMP(u, D0); p.JZ("gq6"); p.LDB(c, DP, u); call("tbput"); p.ADDI(u, 1); p.JMP("gq5")
    p.label("gq6"); p.LDI(u, 0)
    p.label("gq7"); p.CMP(u, XN); p.JZ("gq8"); p.LDB(c, X, u); call("tbput"); p.ADDI(u, 1); p.JMP("gq7")
    p.label("gq8"); p.MOV(t, INS); p.ADDI(t, NTOK); p.STB(j, TK, t); p.ADDI(t, NTOK); p.STB(Z0, TK, t)
    p.ADDI(t, NTOK); p.STB(Z0, TK, t); p.ADDI(MC, 1); p.JMP("gq1")
    p.label("gq9"); p.MOV(GT, INS)
    p.label("gx9"); p.RET()
    # gm: does X, XN match the pattern PT, PTN (* and ?)? -> r
    p.label("gm"); p.LDI(gp, 0); p.LDI(gs, 0); p.LDI(gst, 255)
    p.label("gm1"); p.CMP(gs, XN); p.JZ("gm6"); p.CMP(gp, PTN); p.JZ("gm4")
    p.LDB(c, PT, gp); p.CMPI(c, ord("*")); p.JZ("gm3"); p.CMPI(c, ord("?")); p.JZ("gm2")
    p.LDB(t, X, gs); p.CMP(c, t); p.JNZ("gm4")
    p.label("gm2"); p.ADDI(gp, 1); p.ADDI(gs, 1); p.JMP("gm1")
    p.label("gm3"); p.MOV(gst, gp); p.MOV(gmk, gs); p.ADDI(gp, 1); p.JMP("gm1")
    p.label("gm4"); p.CMPI(gst, 255); p.JZ("gm8"); p.MOV(gp, gst); p.ADDI(gp, 1); p.ADDI(gmk, 1); p.MOV(gs, gmk); p.JMP("gm1")
    p.label("gm6"); p.CMP(gp, PTN); p.JZ("gm7"); p.LDB(c, PT, gp); p.CMPI(c, ord("*")); p.JNZ("gm8"); p.ADDI(gp, 1); p.JMP("gm6")
    p.label("gm7"); p.LDI(r, 1); p.RET()
    p.label("gm8"); p.LDI(r, 0); p.RET()

    # src: the command's text input -> OUT? no: into IN (args' files concatenated) unless no args; ERR on a bad file
    # (files are copied into the IN buffer so every command reads IN, INN)
    p.label("src"); p.MOV(TI, A0); p.ADDI(TI, 1); p.CMP(TI, S2); p.JZ("sr9")
    p.LDI(INN, 0)
    p.label("sr1"); p.CMP(TI, S2); p.JZ("sr9"); call("tok"); call("rdx"); p.CMPI(ERR, 0); p.JNZ("sr9")
    p.LDI(i, 0)
    p.label("sr2"); p.CMP(i, FN); p.JZ("sr3"); p.LDB(c, F, i); p.CMPI(INN, 255); p.JZ("sr3")
    p.STB(c, IN, INN); p.ADDI(INN, 1); p.ADDI(i, 1); p.JMP("sr2")
    p.label("sr3"); p.ADDI(TI, 1); p.JMP("sr1")
    p.label("sr9"); p.RET()
    # rdx: the file X, XN -> F, FN, or the error
    p.label("rdx"); p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN); call("path"); call("find")
    p.CMPI(r, 1); p.JZ("rd9"); call("isdir")
    p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN)
    ldp(F, "m_nofile"); p.CMPI(r, 0); p.JZ("rd8"); ldp(F, "m_isdir")
    p.label("rd8"); call("err")
    p.label("rd9"); p.RET()

    # line iterator over IN: from i: X, XN = the next line (without \n); r = 0 at the end
    p.label("nextl"); p.LDI(r, 0); p.CMP(i, INN); p.JZ("nl9")
    p.MOV(X, IN); p.MOV(X + 1, IN + 1); p.ADDP(X, i); p.LDI(XN, 0)
    p.label("nl1"); p.CMP(i, INN); p.JZ("nl8"); p.LDB(c, IN, i); p.ADDI(i, 1); p.CMPI(c, 10); p.JZ("nl8"); p.ADDI(XN, 1); p.JMP("nl1")
    p.label("nl8"); p.LDI(r, 1)
    p.label("nl9"); p.RET()
    p.label("outl"); call("outx"); p.MOV(c, NL); p.JMP("out")         # X, XN and a newline

    # ------------------------------------------------ cmd: argv = tokens A0 .. A0 + AC - 1
    p.label("cmd"); p.MOV(S2, A0); p.ADD(S2, AC)                          # S2: past the last argument
    p.MOV(TI, A0); call("tok"); p.MOV(TI, S2)
    p.MOV(G, X); p.MOV(G + 1, X + 1); p.MOV(GN, XN)
    ldp(D, "cmds"); p.LDI(u, 0)
    p.label("cm1"); p.CMPI(u, len(CMDS)); p.JZ("cmnf")
    p.LDI(i, 0); p.LDB(YN, D, i); p.MOV(Y, D); p.MOV(Y + 1, D + 1); p.ADDP(Y, ONE)
    p.MOV(X, G); p.MOV(X + 1, G + 1); p.MOV(XN, GN); call("eq"); p.CMPI(r, 1); p.JZ("cm2")
    p.ADDP(D, YN); p.ADDP(D, ONE); p.ADDI(u, 1); p.JMP("cm1")
    p.label("cmnf"); p.MOV(X, G); p.MOV(X + 1, G + 1); p.MOV(XN, GN); ldp(F, "m_notfound"); call("err"); p.RET()
    p.label("cm2")
    for k_, name in enumerate(CMDS): p.CMPI(u, k_); p.JZ("c_" + name)

    # echo
    p.label("c_echo"); call("echos"); p.JMP("ca9")
    p.label("echos"); p.MOV(S1, A0); p.ADDI(S1, 1)
    p.label("ec1"); p.CMP(S1, S2); p.JZ("ec3"); p.MOV(TI, S1); call("tok"); call("outx"); p.ADDI(S1, 1)
    p.CMP(S1, S2); p.JZ("ec3"); p.MOV(c, SP); call("out"); p.JMP("ec1")
    p.label("ec3"); p.MOV(c, NL); call("out"); p.RET()
    # pwd
    p.label("c_pwd"); p.MOV(X, CW); p.MOV(X + 1, CW + 1); p.MOV(XN, CWN)
    p.CMPI(CWN, 0); p.JNZ("pw1"); p.LDI(c, ord("/")); call("out")
    p.label("pw1"); call("outl"); p.RET()
    # cd
    p.label("c_cd"); p.CMPI(AC, 1); p.JNZ("cd1"); ldp(X, "m_home"); p.LDI(i, 0); p.LDB(XN, X, i); p.ADDP(X, ONE); p.JMP("cd2")
    p.label("cd1"); p.MOV(TI, A0); p.ADDI(TI, 1); call("tok")
    p.label("cd2"); p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN); call("path"); call("isdir")
    p.MOV(TI, S2); p.CMPI(r, 1); p.JZ("cd3")
    p.LDI(OUTN, 0); ldp(F, "m_cd"); call("outm"); p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); call("outx")
    ldp(F, "m_nodir"); call("outm"); p.MOV(c, NL); call("out"); p.LDI(ERR, 1); p.RET()
    p.label("cd3"); p.MOV(CWN, PN); p.LDI(i, 0)
    p.label("cd4"); p.CMP(i, PN); p.JZ("cd5"); p.LDB(c, PP, i); p.STB(c, CW, i); p.ADDI(i, 1); p.JMP("cd4")
    p.label("cd5"); p.RET()
    # cat
    p.label("c_cat"); call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0)
    p.label("ca1"); p.CMP(i, INN); p.JZ("ca9"); p.LDB(c, IN, i); call("out"); p.ADDI(i, 1); p.JMP("ca1")
    p.label("ca9"); p.MOV(TI, S2); p.RET()
    # grep
    p.label("c_grep"); p.LDI(GV, 0); p.LDI(GC, 0); p.LDI(GO, 0); p.LDI(GQ, 0)
    p.label("gf"); ldp(Y, "m_dv"); call("flag"); p.CMPI(r, 1); p.JNZ("gf2"); p.LDI(GV, 1); p.JMP("gf")
    p.label("gf2"); ldp(Y, "m_dc"); call("flag"); p.CMPI(r, 1); p.JNZ("gf2o"); p.LDI(GC, 1); p.JMP("gf")
    p.label("gf2o"); ldp(Y, "m_do"); call("flag"); p.CMPI(r, 1); p.JNZ("gf2q"); p.LDI(GO, 1); p.JMP("gf")
    p.label("gf2q"); ldp(Y, "m_dq"); call("flag"); p.CMPI(r, 1); p.JNZ("gf3"); p.LDI(GQ, 1); p.JMP("gf")
    p.label("gf3"); p.CMPI(AC, 1); p.JNZ("gr1"); ldp(F, "m_nopat"); call("errm"); p.RET()
    p.label("gr1"); p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); p.MOV(G, X); p.MOV(G + 1, X + 1); p.MOV(GN, XN)
    p.ADDI(A0, 1); call("src"); p.ADDI(A0, 0xFF); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0); p.LDI(LCT, 0)
    p.label("gr2"); call("nextl"); p.CMPI(r, 0); p.JZ("gre")
    p.MOV(Q, X); p.MOV(Q + 1, X + 1); p.MOV(BN, XN); p.LDI(u, 0)           # pattern anywhere in the line?
    p.label("gr3"); p.MOV(XN, BN); p.SUB(XN, u); p.MOV(YN, XN); p.CMP(XN, GN); p.JC("grn")
    p.MOV(Y, Q); p.MOV(Y + 1, Q + 1); p.ADDP(Y, u); p.MOV(X, G); p.MOV(X + 1, G + 1); p.MOV(XN, GN)
    p.MOV(k, i); call("pre"); p.MOV(i, k)
    p.CMPI(r, 1); p.JZ("gr4"); p.ADDI(u, 1); p.JMP("gr3")
    p.label("gr4"); p.CMPI(GV, 0); p.JNZ("gr2")                                    # a match
    p.CMPI(GO, 0); p.JZ("grh"); p.CMPI(GC, 0); p.JNZ("grh"); p.CMPI(GQ, 0); p.JNZ("grh")
    p.CMPI(GN, 0); p.JZ("grh"); p.ADDI(LCT, 1)
    p.MOV(X, G); p.MOV(X + 1, G + 1); p.MOV(XN, GN); call("outl")                               # -o: the match,
    p.ADD(u, GN); p.JMP("gr3")                                                                   # then on past it
    p.label("grn"); p.CMPI(GV, 0); p.JZ("gr2")                                     # no match
    p.label("grh"); p.ADDI(LCT, 1); p.CMPI(GC, 0); p.JNZ("gr2"); p.CMPI(GQ, 0); p.JNZ("gr2")    # a line to show
    p.CMPI(GO, 0); p.JNZ("gr2"); p.MOV(X, Q); p.MOV(X + 1, Q + 1); p.MOV(XN, BN); call("outl"); p.JMP("gr2")
    p.label("gre"); p.CMPI(LCT, 0); p.JNZ("ge1"); p.LDI(CST, 1)                      # nothing found: status 1
    p.label("ge1"); p.CMPI(GQ, 0); p.JNZ("ca9"); p.CMPI(GC, 0); p.JZ("ca9")
    p.MOV(t, LCT); call("num"); p.MOV(c, NL); call("out"); p.JMP("ca9")
    # flag: is the first argument the 2-character option at Y? Then r = 1, and it is dropped from argv
    p.label("flag"); p.LDI(r, 0); p.CMPI(AC, 1); p.JZ("fg9"); p.MOV(TI, A0); p.ADDI(TI, 1); call("tok")
    p.LDI(YN, 2); call("eq"); p.CMPI(r, 1); p.JNZ("fg9"); p.ADDI(A0, 1); p.ADDI(AC, 0xFF)
    p.label("fg9"); p.RET()
    # atoi: digits of X from i -> t (8-bit), i past them; r = 1 if there was one
    p.label("atoi"); p.LDI(t, 0); p.LDI(r, 0)
    p.label("at1"); p.CMP(i, XN); p.JZ("at9"); p.LDB(c, X, i); p.ADDI(c, 256 - ord("0")); p.CMPI(c, 10); p.JNC("at9")
    p.MOV(u, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, u); p.ADD(t, t); p.ADD(t, c); p.ADDI(i, 1); p.LDI(r, 1); p.JMP("at1")
    p.label("at9"); p.RET()
    # cntl: the lines of IN -> WCT
    p.label("cntl"); p.LDI(WCT, 0); p.LDI(i, 0)
    p.label("cl1"); call("nextl"); p.CMPI(r, 0); p.JZ("cl9"); p.ADDI(WCT, 1); p.JMP("cl1")
    p.label("cl9"); p.RET()
    # wc
    p.label("c_wc"); ldp(Y, "m_dl"); call("flag"); p.MOV(BF, r); call("src"); p.CMPI(ERR, 0); p.JNZ("ca9")
    p.LDI(LCT, 0); p.LDI(WCT, 0); p.LDI(u, 0); p.LDI(i, 0)               # u: in a word
    p.label("wc1"); p.CMP(i, INN); p.JZ("wc5"); p.LDB(c, IN, i); p.ADDI(i, 1)
    p.CMPI(c, 10); p.JNZ("wc2"); p.ADDI(LCT, 1)
    p.label("wc2"); p.CMPI(c, 10); p.JZ("wc3"); p.CMPI(c, 32); p.JZ("wc3")
    p.CMPI(u, 1); p.JZ("wc1"); p.LDI(u, 1); p.ADDI(WCT, 1); p.JMP("wc1")
    p.label("wc3"); p.LDI(u, 0); p.JMP("wc1")
    p.label("wc5"); p.CMPI(INN, 0); p.JZ("wc6"); p.MOV(t, INN); p.ADDI(t, 0xFF); p.LDB(c, IN, t)   # a last line
    p.CMPI(c, 10); p.JZ("wc6"); p.ADDI(LCT, 1)                                                   # without \n
    p.label("wc6"); p.MOV(t, LCT); call("num"); p.CMPI(BF, 0); p.JNZ("wc7"); p.MOV(c, SP); call("out"); p.MOV(t, WCT); call("num")
    p.MOV(c, SP); call("out"); p.MOV(t, INN); call("num")
    p.label("wc7"); p.MOV(c, NL); call("out"); p.JMP("ca9")
    # num: t in decimal
    p.label("num"); p.LDI(u, 0)
    for d in (100, 10):
        p.LDI(c, ord("0")); l1, l2 = L(), L()
        p.label(l1); p.CMPI(t, d); p.JC(l2); p.ADDI(t, 256 - d); p.ADDI(c, 1); p.LDI(u, 1); p.JMP(l1)
        p.label(l2); p.CMPI(u, 0); p.JZ(L2 := L()); call("out")
        p.label(L2)
    p.MOV(c, t); p.ADDI(c, ord("0")); p.JMP("out")
    # head [-N]
    p.label("c_head"); call("nsrc"); p.JMP("hd6")
    # nsrc: an optional -N (LCT, else 5), then src
    p.label("nsrc"); p.LDI(LCT, 5); p.CMPI(AC, 1); p.JZ("hd5")
    p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); p.CMPI(XN, 2); p.JC("hd5"); p.LDI(i, 0); p.LDB(c, X, i)
    p.CMPI(c, ord("-")); p.JNZ("hd5"); p.LDI(i, 1); call("atoi"); p.CMP(i, XN); p.JNZ("hd5")
    p.MOV(LCT, t); p.ADDI(A0, 1); call("src"); p.ADDI(A0, 0xFF); p.RET()
    p.label("hd5"); p.JMP("src")
    p.label("hd6"); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0)
    p.label("hd7"); p.CMPI(LCT, 0); p.JZ("ca9"); call("nextl"); p.CMPI(r, 0); p.JZ("ca9"); call("outl"); p.ADDI(LCT, 0xFF); p.JMP("hd7")
    # rev
    p.label("c_rev"); call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0)
    p.label("rv1"); call("nextl"); p.CMPI(r, 0); p.JZ("ca9"); p.MOV(u, XN)
    p.label("rv2"); p.CMPI(u, 0); p.JZ("rv3"); p.ADDI(u, 0xFF); p.LDB(c, X, u); call("out"); p.JMP("rv2")
    p.label("rv3"); p.MOV(c, NL); call("out"); p.JMP("rv1")
    # uniq
    p.label("c_uniq"); ldp(Y, "m_dc"); call("flag"); p.MOV(BF, r)
    call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0); p.LDI(WCT, 0)
    p.label("uq1"); call("nextl"); p.CMPI(r, 0); p.JZ("uq8")
    p.CMPI(WCT, 0); p.JZ("uq2"); p.MOV(Y, LS); p.MOV(Y + 1, LS + 1); p.MOV(YN, LCT); p.MOV(k, i); call("eq"); p.MOV(i, k)
    p.CMPI(r, 1); p.JNZ("uq3"); p.ADDI(BN, 1); p.JMP("uq1")
    p.label("uq3"); p.MOV(Q, X); p.MOV(Q + 1, X + 1); p.MOV(S1X, XN); call("uqo")
    p.MOV(X, Q); p.MOV(X + 1, Q + 1); p.MOV(XN, S1X)
    p.label("uq2"); p.LDI(WCT, 1); p.MOV(LS, X); p.MOV(LS + 1, X + 1); p.MOV(LCT, XN); p.LDI(BN, 1); p.JMP("uq1")
    p.label("uq8"); p.CMPI(WCT, 0); p.JZ("ca9"); call("uqo"); p.JMP("ca9")
    p.label("uqo"); p.CMPI(BF, 0); p.JZ("uo1"); p.MOV(t, BN); call("num"); p.MOV(c, SP); call("out")
    p.label("uo1"); p.MOV(X, LS); p.MOV(X + 1, LS + 1); p.MOV(XN, LCT); p.JMP("outl")
    # sort [-r]: an insertion sort of the lines' (start, length) in SORTS / SORTL; -r then reverses (tac)
    p.label("c_sort"); ldp(Y, "m_dr"); call("flag"); p.MOV(GV, r)
    call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); call("sortin"); p.CMPI(GV, 0); p.JZ("ca9")
    p.MOV(t, IN); p.MOV(u, IN + 1); p.MOV(IN, OUT); p.MOV(IN + 1, OUT + 1); p.MOV(OUT, t); p.MOV(OUT + 1, u)
    p.MOV(INN, OUTN); p.LDI(OUTN, 0); call("tacin"); p.JMP("ca9")
    p.label("lntab"); p.LDI(WCT, 0); p.LDI(i, 0)                       # IN's lines -> SORTS, SORTL, WCT
    p.label("so0"); p.MOV(u, i); call("nextl"); p.CMPI(r, 0); p.JZ("so0r")
    p.STB(u, SA, WCT); p.STB(XN, SB, WCT); p.ADDI(WCT, 1); p.JMP("so0")
    p.label("so0r"); p.RET()
    p.label("sortin"); call("lntab"); p.LDI(BI, 1)
    p.label("so2"); p.CMP(BI, WCT); p.JNC("so8")
    p.LDB(BQ, SA, BI); p.LDB(BN, SB, BI); p.MOV(S1X, BI)
    p.label("so3"); p.CMPI(S1X, 0); p.JZ("so5")
    p.MOV(t, S1X); p.ADDI(t, 0xFF); p.LDB(k, SA, t); p.LDB(YN, SB, t)
    p.MOV(Y, IN); p.MOV(Y + 1, IN + 1); p.ADDP(Y, k); p.MOV(X, IN); p.MOV(X + 1, IN + 1); p.ADDP(X, BQ); p.MOV(XN, BN)
    call("cmpxy"); p.CMPI(t, 0); p.JNZ("so5")
    p.MOV(t, S1X); p.ADDI(t, 0xFF); p.LDB(k, SA, t); p.STB(k, SA, S1X); p.LDB(k, SB, t); p.STB(k, SB, S1X)
    p.ADDI(S1X, 0xFF); p.JMP("so3")
    p.label("so5"); p.STB(BQ, SA, S1X); p.STB(BN, SB, S1X); p.ADDI(BI, 1); p.JMP("so2")
    p.label("so8"); p.LDI(BI, 0)
    p.label("so9"); p.CMP(BI, WCT); p.JZ("sor"); p.LDB(k, SA, BI); p.MOV(X, IN); p.MOV(X + 1, IN + 1); p.ADDP(X, k)
    p.LDB(XN, SB, BI); call("outl"); p.ADDI(BI, 1); p.JMP("so9")
    p.label("sor"); p.RET()
    # tac; tacin: IN's lines, last first
    p.label("c_tac"); call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); call("tacin"); p.JMP("ca9")
    p.label("tacin"); call("cntl"); p.MOV(BI, WCT)
    p.label("tc1"); p.CMPI(BI, 0); p.JZ("tc9"); p.ADDI(BI, 0xFF); p.LDI(i, 0); p.MOV(u, BI)
    p.label("tc2"); call("nextl"); p.CMPI(u, 0); p.JZ("tc3"); p.ADDI(u, 0xFF); p.JMP("tc2")
    p.label("tc3"); call("outl"); p.JMP("tc1")
    p.label("tc9"); p.RET()
    # tail [-N]
    p.label("c_tail"); call("nsrc"); p.CMPI(ERR, 0); p.JNZ("ca9"); call("cntl")
    p.MOV(BI, WCT); p.SUB(BI, LCT); p.JNC("tl1"); p.LDI(BI, 0)
    p.label("tl1"); p.LDI(i, 0); p.LDI(u, 0)
    p.label("tl2"); call("nextl"); p.CMPI(r, 0); p.JZ("ca9"); p.CMP(u, BI); p.JC("tl3"); call("outl")
    p.label("tl3"); p.ADDI(u, 1); p.JMP("tl2")
    # nl
    p.label("c_nl"); call("src"); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0); p.LDI(BI, 0)
    p.label("nb1"); call("nextl"); p.CMPI(r, 0); p.JZ("ca9"); p.ADDI(BI, 1); p.MOV(t, BI); call("num")
    p.MOV(c, SP); call("out"); call("outl"); p.JMP("nb1")
    # tr SET1 SET2 (standard input)
    p.label("c_tr"); p.CMPI(AC, 3); p.JNC("tr0")
    p.label("trm"); ldp(F, "m_tr"); call("errm"); p.RET()
    p.label("tr0"); p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); p.MOV(G, X); p.MOV(G + 1, X + 1); p.MOV(GN, XN)
    p.ADDI(TI, 1); call("tok"); p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN); p.CMPI(WN, 0); p.JZ("trm"); p.LDI(i, 0)
    p.label("tr1"); p.CMP(i, INN); p.JZ("ca9"); p.LDB(c, IN, i); p.ADDI(i, 1); p.LDI(u, 0)
    p.label("tr2"); p.CMP(u, GN); p.JZ("tr4"); p.LDB(t, G, u); p.CMP(t, c); p.JZ("tr3"); p.ADDI(u, 1); p.JMP("tr2")
    p.label("tr3"); p.CMP(u, WN); p.JC("tr3b"); p.MOV(u, WN); p.ADDI(u, 0xFF)
    p.label("tr3b"); p.LDB(c, W, u)
    p.label("tr4"); call("out"); p.JMP("tr1")
    # cut -cLIST: N, A-B, A-, -B
    p.label("c_cut"); p.CMPI(AC, 1); p.JZ("cub"); p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); p.CMPI(XN, 3); p.JC("cub")
    p.LDI(i, 0); p.LDB(c, X, i); p.CMPI(c, ord("-")); p.JNZ("cub"); p.LDI(i, 1); p.LDB(c, X, i); p.CMPI(c, ord("c")); p.JNZ("cub")
    p.LDI(i, 2); p.LDI(BI, 1); p.LDI(BN, 255); p.LDB(c, X, i); p.CMPI(c, ord("-")); p.JZ("cu3")
    call("atoi"); p.CMPI(r, 0); p.JZ("cub"); p.MOV(BI, t); p.MOV(BN, t); p.CMP(i, XN); p.JZ("cu5")
    p.LDB(c, X, i); p.CMPI(c, ord("-")); p.JNZ("cub"); p.LDI(BN, 255)
    p.label("cu3"); p.ADDI(i, 1); p.CMP(i, XN); p.JZ("cu5"); call("atoi"); p.CMPI(r, 0); p.JZ("cub")
    p.CMP(i, XN); p.JNZ("cub"); p.MOV(BN, t)
    p.label("cu5"); p.CMPI(BI, 0); p.JZ("cub")
    p.ADDI(A0, 1); call("src"); p.ADDI(A0, 0xFF); p.CMPI(ERR, 0); p.JNZ("ca9"); p.LDI(i, 0)
    p.label("cu6"); call("nextl"); p.CMPI(r, 0); p.JZ("ca9"); p.MOV(u, BI); p.ADDI(u, 0xFF)
    p.label("cu7"); p.CMP(u, XN); p.JNC("cu8"); p.CMP(u, BN); p.JNC("cu8"); p.LDB(c, X, u); call("out"); p.ADDI(u, 1); p.JMP("cu7")
    p.label("cu8"); p.MOV(c, NL); call("out"); p.JMP("cu6")
    p.label("cub"); ldp(F, "m_cut"); call("errm"); p.RET()
    # yes [words]: until the output is full
    p.label("c_yes"); p.CMPI(OUTN, 255); p.JZ("ca9"); p.CMPI(AC, 1); p.JZ("ye2"); call("echos"); p.JMP("c_yes")
    p.label("ye2"); p.LDI(c, ord("y")); call("out"); p.MOV(c, NL); call("out"); p.JMP("c_yes")
    # seq N, seq A B
    p.label("c_seq"); p.CMPI(AC, 2); p.JC("sqb"); p.CMPI(AC, 4); p.JNC("sqb")
    p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); p.LDI(i, 0); call("atoi"); p.CMPI(r, 0); p.JZ("sqb"); p.CMP(i, XN); p.JNZ("sqb")
    p.MOV(BI, t); p.CMPI(AC, 2); p.JNZ("sq2"); p.MOV(BN, BI); p.LDI(BI, 1); p.JMP("sq3")
    p.label("sq2"); p.MOV(TI, A0); p.ADDI(TI, 2); call("tok"); p.LDI(i, 0); call("atoi"); p.CMPI(r, 0); p.JZ("sqb")
    p.CMP(i, XN); p.JNZ("sqb"); p.MOV(BN, t)
    p.label("sq3"); p.CMP(BN, BI); p.JC("ca9")
    p.label("sq4"); p.MOV(t, BI); call("num"); p.MOV(c, NL); call("out"); p.CMP(BI, BN); p.JZ("ca9"); p.ADDI(BI, 1); p.JMP("sq4")
    p.label("sqb"); ldp(F, "m_seq"); call("errm"); p.RET()
    # true, false
    p.label("c_false"); p.LDI(CST, 1)
    p.label("c_true"); p.JMP("ca9")
    # rm: files in /tmp
    p.label("c_rm"); p.CMPI(AC, 1); p.JNZ("rm0"); ldp(F, "m_rm"); call("errm"); p.RET()
    p.label("rm0"); p.MOV(S1, A0); p.ADDI(S1, 1)
    p.label("rm1"); p.CMP(S1, S2); p.JZ("ca9"); p.MOV(TI, S1); call("tok"); p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN)
    call("path"); call("slot"); p.CMPI(r, 1); p.JNZ("rm3")
    p.MOV(t, k); p.ADD(t, k); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t)
    p.MOV(Y, TN); p.MOV(Y + 1, TN + 1); p.ADDP(Y, t); p.LDI(i, 0); p.STB(Z0, Y, i); p.ADDI(S1, 1); p.JMP("rm1")
    p.label("rm3"); call("find"); p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); ldp(F, "m_ro"); p.CMPI(r, 1); p.JZ("rm5")
    call("isdir"); p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); ldp(F, "m_nofile"); p.CMPI(r, 0); p.JZ("rm5"); ldp(F, "m_isdir")
    p.label("rm5"); call("err"); p.RET()
    # more, less: cat, and the pager if they are the last command (MOD)
    p.label("c_more"); call("c_cat"); p.LDI(MOD, 1); p.RET()
    p.label("c_less"); call("c_cat"); p.LDI(MOD, 2); p.RET()
    # cmpxy: compare X, XN with Y, YN -> t
    p.label("cmpxy"); p.LDI(j, 0)
    p.label("cx1"); p.CMP(j, XN); p.JZ("cx5"); p.CMP(j, YN); p.JZ("cx6")
    p.LDB(c, X, j); p.LDB(k, Y, j); p.CMP(c, k); p.JC("cx7"); p.JNZ("cx6"); p.ADDI(j, 1); p.JMP("cx1")
    p.label("cx5"); p.LDI(t, 1); p.CMP(j, YN); p.JZ("cx9")
    p.label("cx7"); p.LDI(t, 0); p.RET()
    p.label("cx6"); p.LDI(t, 2)
    p.label("cx9"); p.RET()
    # uname
    p.label("c_uname"); ldp(F, "m_uname"); p.CMPI(AC, 1); p.JZ("un1")
    p.MOV(TI, A0); p.ADDI(TI, 1); call("tok"); ldp(Y, "m_dasha"); p.LDI(YN, 2); call("eq"); p.CMPI(r, 1); p.JNZ("un0")
    ldp(F, "m_unamea"); p.JMP("un1")
    p.label("un0"); ldp(F, "m_uname")
    p.label("un1"); call("outm"); p.MOV(c, NL); call("out"); p.MOV(TI, S2); p.RET()
    # help
    p.label("c_help"); ldp(F, "m_help"); call("outm"); p.MOV(TI, S2); p.RET()
    # clear: only as the whole line
    p.label("c_clear"); p.CMP(A0, PS); p.JNZ("cmnf"); p.CMPI(AC, 1); p.JNZ("cmnf")      # the whole pipeline
    p.CMP(S2, NT); p.JZ("clr1"); p.MOV(TI, S2); call("tok"); p.CMPI(k, 3); p.JC("cmnf")
    p.label("clr1"); p.LDI(ERR, 2); p.MOV(TI, S2); p.RET()
    # ls
    p.label("c_ls"); p.MOV(S1, A0); p.ADDI(S1, 1); p.CMP(S1, S2); p.JNZ("lsa")
    p.LDI(XN, 1); ldp(X, "m_dot"); p.LDI(S1, 0xFF); p.JMP("lsb")
    p.label("lsa"); p.CMP(S1, S2); p.JZ("ca9"); p.MOV(TI, S1); call("tok")
    p.label("lsb"); p.MOV(W, X); p.MOV(W + 1, X + 1); p.MOV(WN, XN); call("path"); call("isdir"); p.CMPI(r, 1); p.JZ("lsd")
    p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); call("rdx"); p.CMPI(ERR, 0); p.JNZ("ca9")
    p.MOV(X, W); p.MOV(X + 1, W + 1); p.MOV(XN, WN); call("outl"); p.JMP("lsn")
    p.label("lsd"); call("names"); p.JMP("lsn")
    p.label("names")                                                     # names under PATH + "/" into IN, sorted out
    p.LDI(c, ord("/")); p.STB(c, PP, PN); p.ADDI(PN, 1); p.LDI(INN, 0)
    p.MOV(X, PP); p.MOV(X + 1, PP + 1); p.MOV(XN, PN)
    ldp(D, "files"); p.LDI(u, 1); call("lsl"); ldp(D, "dirs"); p.LDI(u, 0); call("lsl")
    p.LDI(u, 0)                                                          # /tmp slots
    p.label("lst"); p.CMPI(u, NSLOT); p.JZ("lss")
    p.MOV(t, u); p.ADD(t, u); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t); p.ADD(t, t)
    p.MOV(Y, TN); p.MOV(Y + 1, TN + 1); p.ADDP(Y, t); p.LDI(i, 0); p.LDB(YN, Y, i); p.ADDP(Y, ONE)
    p.CMPI(YN, 0); p.JZ("lst2"); p.MOV(k, u); call("lsname"); p.MOV(u, k)
    p.label("lst2"); p.ADDI(u, 1); p.JMP("lst")
    p.label("lss"); p.MOV(G, A0); call("sortin"); p.MOV(A0, G); p.RET()
    p.label("lsn"); p.CMPI(S1, 0xFF); p.JZ("ca9"); p.ADDI(S1, 1); p.JMP("lsa")
    # lsl: each entry of the table at D (u = 1: files, with contents to skip)
    p.label("lsl"); p.LDI(i, 0); p.LDB(YN, D, i); p.CMPI(YN, 0); p.JZ("ll9")
    p.MOV(Y, D); p.MOV(Y + 1, D + 1); p.ADDP(Y, ONE); p.ADDP(D, YN); p.ADDP(D, ONE)
    p.CMPI(u, 0); p.JZ("ll1"); p.LDB(t, D, i); p.ADDP(D, ONE); p.ADDP(D, t)
    p.label("ll1"); p.MOV(G, u); call("lsname"); p.MOV(u, G); p.JMP("lsl")
    p.label("ll9"); p.RET()
    # lsname: if Y, YN starts with X, XN (the dir + "/") and the rest is a name without "/": to IN
    p.label("lsname"); call("pre"); p.CMPI(r, 1); p.JNZ("ln9"); p.CMP(XN, YN); p.JZ("ln9")
    p.MOV(i, XN)
    p.label("ln1"); p.CMP(i, YN); p.JZ("ln2"); p.LDB(c, Y, i); p.CMPI(c, ord("/")); p.JZ("ln9"); p.ADDI(i, 1); p.JMP("ln1")
    p.label("ln2"); p.MOV(i, XN)
    p.label("ln3"); p.CMP(i, YN); p.JZ("ln4"); p.LDB(c, Y, i); p.STB(c, IN, INN); p.ADDI(INN, 1); p.ADDI(i, 1); p.JMP("ln3")
    p.label("ln4"); p.STB(NL, IN, INN); p.ADDI(INN, 1)
    p.label("ln9"); p.RET()

    # ------------------------------------------------ data
    p.data("files", files_blob()); p.data("dirs", dirs_blob())
    p.data("cmds", b"".join(bytes([len(x)]) + x.encode() for x in CMDS))
    for k_, s in MSG.items(): p.data("m_" + k_, bytes([len(s)]) + s.encode())
    p.data("m_dasha", b"-a"); p.data("m_dv", b"-v"); p.data("m_dc", b"-c"); p.data("m_dr", b"-r"); p.data("m_do", b"-o"); p.data("m_dq", b"-q"); p.data("m_dl", b"-l"); p.data("m_more", b"--more--"); p.data("m_end", b"(end)"); p.data("m_colon", b":"); p.data("m_dot", b".")
    motd = SH.ROMFS["/etc/motd"]; p.data("motd", bytes([len(motd)]) + motd.encode())
    return p


class Mem(bytearray):
    pass


def machine(keys):
    p = build(); code = p.assemble()
    mem = bytearray(0x10000); mem[CODE:CODE + len(code)] = code
    t = SH.Term()
    return VM(mem, CODE, VARS, STACK, t, iter(keys)), t, p


def keys_of(lines):
    """A test line is typed and run with EXE; a list is raw keys (a pager's)."""
    out = []
    for q in lines: out += list(q) if isinstance(q, list) else [ord(ch) for ch in q] + [K_EXE]
    return out


def model_term(lines):
    return SH.Console().run(keys_of(lines)).t


TESTS = SH.SESSION + [
    "ls /", "ls /etc /tmp", "cd ..", "pwd", "ls", "cd /", "pwd", "cd nowhere", "cat nothing", "cat /etc",
    "ls /proc/cpuinfo", "frob", "grep", "grep o /home/casio/todo", "cat /home/casio/fruit | grep i | sort",
    "wc /etc/passwd", "head /home/casio/fruit", "head -1 /etc/passwd /etc/motd", "echo a  b   c",
    "echo x > /etc/x", "echo one > /tmp/a", "echo two > /tmp/b", "ls /tmp", "cat /tmp/a /tmp/b | rev",
    "echo three > /tmp/a", "cat /tmp/a", "cd /tmp", "echo four > c", "ls", "cat c | wc", "| cat", "echo hi |",
    "cd ~", "ls /bin | head -3", "sort /home/casio/fruit | uniq | wc", "uname x", "help | wc", "clear", "ls /home",
    "cd /home/casio/../../etc/./", "pwd", "cat ../proc/version",
    "cd", "tail fruit", "tail -2 fruit", "tail -0 todo", "tail -9 todo", "tac todo", "nl todo", "cat fruit | tr pa xy",
    "echo banana | tr an o", "tr a", "cut -c2-3 fruit", "cut -c-2 todo", "cut -c3- todo", "cut -c2 fruit | uniq",
    "cut -x fruit", "cut -c0-2 fruit", "cut -c2-x fruit", "grep -v apple fruit", "grep -c i fruit",
    "grep -v -c apple fruit", "grep -v", "sort -r fruit", "uniq -c fruit", "sort fruit | uniq -c", "sort -r fruit | uniq -c",
    "yes | head -3", "yes hi there | wc", "yes no | tail -1", "seq 4", "seq 8 11", "seq 5 2", "seq x", "seq 1 2 3",
    "seq 120 130 | tac | head -2", "true", "false | wc", "ls /bin | tail -4", "help",
    "seq 20 | more", [K_EXE], [K_DOWN], [32], [32], "seq 12 | more", [K_AC], "seq 30 | more", [ord("q")],
    "more /etc/motd", "seq 3 | more | wc", "more nothing", "more /home/casio/todo > /tmp/m", "cat /tmp/m",
    "seq 30 | less", [K_DOWN], [K_DOWN], [K_UP], [K_EXE], [32], [32], [32], [K_UP], [K_AC],
    "ls /bin | less", [32], [K_DOWN], [ord("x")], [ord("q")], "echo short | less", [K_UP], [32], [K_AC],
    "echo abcdefghijklmnopqrstuvwxyz0123 | less", [K_AC], "less /etc", "true | less", [K_DOWN], [K_AC],
    "echo after", [K_UP, ord("a"), K_DOWN, K_DEL, ord("b"), K_EXE],
    "echo strawberry | grep -o r | wc -l", "echo strawberry | grep -o r", "grep -o ap fruit", "grep -o p fruit | wc",
    "echo aaaa | grep -o aa", "grep -o -c p fruit", "grep -v -o p fruit", "wc -l fruit todo", "cat todo | wc -l",
    "wc -l", "grep -o",
    "grep -q kiwi fruit && echo yum", "cat nothing || echo missing", "false; echo $?", "true; echo $?",
    "grep -q x fruit; echo $?", "echo a &&", "echo a & b", "false && echo no; echo $?",
    "false || false && echo no || echo yes", "cd /tmp; pwd; cd", "grep -c x fruit; echo $?", "echo $? $?",
    "echo a;echo b&&echo c||echo d", "; ls", "echo a ;; echo b", "echo a > /tmp/q x", "echo hi > ; ls",
    "frob || echo $?", "grep -o r todo > /tmp/r && wc -l /tmp/r", "grep -q i fruit | wc && echo yes",
    "clear; echo top", "echo x; clear", "ls | clear", "clear > /tmp/c", "seq 12 | more; echo done", [32],
    "seq 3 | less && echo after", [ord("q")], "grep -v $? todo", "echo $?$?",
    'echo "a  b | c"', "echo 'x;y' z", 'grep "port doom" ~/todo', 'echo "unclosed', "echo \"it's\" 'say \"hi\"'",
    'echo ""', 'cd ""; pwd', "cd", 'tr a ""', 'echo "$?"',
    "ls /etc/p*", "cat ~/f*", "ls ~/*o*", "cd ~; ls ?????", "echo *.txt", 'echo "*"', "echo /proc/*", "echo ../*",
    "ls /*/c*", "echo * | wc", "wc -l /etc/*", "grep -c a /etc/*", "echo ~ ~/x a~", "cd ~/..; pwd", "echo f* *t",
    "echo hi > /tmp/a; echo more >> /tmp/a; cat /tmp/a", "seq 3 >> /tmp/new; cat /tmp/new", "rm /tmp/a; ls /tmp",
    "rm /etc/motd", "rm /tmp/zz", "rm", "rm /tmp", "rm /tmp/new /etc/passwd; ls /tmp", "rm /tmp/*; ls /tmp | wc -l",
    "echo 1 > /tmp/a", "echo 2 > /tmp/b", "echo 3 > /tmp/c", "echo 4 > /tmp/d", "echo 5 > /tmp/e", "echo 6 > /tmp/f",
    "echo 7 > /tmp/g", "rm /tmp/c; echo 7 > /tmp/g; cat /tmp/*", "rm /tmp/*",
    "echo one", "echo two", [K_UP, K_EXE], [K_UP, K_UP, K_UP, K_DOWN, K_EXE], [K_UP, K_UP, K_UP, K_UP, K_UP, K_EXE],
    [ord("x"), K_UP, K_DOWN, K_DOWN, ord("p"), ord("w"), ord("d"), K_EXE], [K_UP, K_DEL, K_DEL, ord("s"), K_EXE],
]


def test(lines=TESTS):
    """Each prefix of the session: the VM's terminal against the model's."""
    vm, t, p = machine(keys_of(lines))
    assert vm.run() == "keys"
    m = model_term(lines)
    ok = t.grid == m.grid and (t.r, t.c) == (m.r, m.c)
    if not ok:
        for a_, b_ in zip(t.grid, m.grid): print("".join(a_), "|", "".join(b_))
    return ok, vm.steps, len(p.code)


if __name__ == "__main__":
    bad = 0
    for k in range(1, len(TESTS) + 1):
        ok, steps, n = test(TESTS[:k])
        if not ok: print("differs after", TESTS[k - 1]); bad = 1; break
    print("all", len(TESTS), "lines match the model" if not bad else "", f"; code {n} bytes, {steps} steps")

"""Four 8x8 products on the NM-320: (A) today's MUL step once per pair; (B) four lanes at once with the run
instructions (temporal SIMD): lanes biased so no carry or borrow crosses a lane, one signed quarter-square table
q(n - 256) at Q2 + 2n for the sums and the differences alike (no |a - m| branch)."""
import os, sys, subprocess, random
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples/stellar"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")]
from asm import Asm
import freezonenative as F
from freezonenative import b1

Q2 = 0x2400; QB2 = Q2 >> 8; assert Q2 % 512 == 0
B = Q2 // 512 + 1                               # lane bias (hi byte): 2 (256 B) = Q2 + 2 . 256

def run(body, ins, regs):
    a = Asm(0x1800); a.pst("IE", 0)
    F.emit_qsq_init(a)
    A_, M_ = ins
    for i in range(4): a.ld0(0x10 + i, A_[i]); a.ld(0x58 + i, M_[i])   # a_i: bank 0 $10.., m_i: bank 1 $58..
    a.label("A"); body(a); a.label("B"); a.jmp("B")
    code = a.assemble(); assert 0x1800 + len(code) <= Q2
    dst = "/tmp/claude-0/mulb"; os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for n in range(768):
        q = (n - 256) ** 2 // 4; r[Q2 + 2 * n] = q & 0xFF; r[Q2 + 2 * n + 1] = q >> 8
    r[0x1800:0x1800 + len(code)] = code
    r[0x7138:0x713B] = bytes([0x70, 0x18, 0x00]); open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    open("/tmp/claude-0/mulb.txt", "w").write("wait 2500\npress AC\nwait 3000\n")
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS=",".join(f"{x:02X}" for x in regs))
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/mulb.txt"], capture_output=True, text=True, env=env).stderr
    cyc = None; rd = {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for tok in line.split()[1:]: k, v = tok.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, [rd[regs[2 * i]] | rd[regs[2 * i + 1]] << 8 for i in range(4)]

def body_A(a):                                  # MUL's qs + subm, per pair; products to bank 1 $40..$47
    QB = F.N.QSQ >> 8
    for i in range(4):
        a.movrr0(0x00, 0x58 + i); a.ld0(0x01, 0)
        src = 0x10 + i
        a.movrr(0x48, src); a.byu(0x49); a.addm(0x48, 0x00, 2)
        a.roum(0x48, 0x49); a.sb(0x49, 0x100 - QB)
        a.movrr0(0x38, 0x48); b1(a, 0x78, 0x49); a.ldm(0x50, 0x51, ireg=0, bank1=True)
        ab = f"qa{i}"; a.movrr(0x5E, src); a.subrr(0x5E, 0x00); a.jmp(ab, cc="C", neg=True); a.cmp(0x5E)
        a.label(ab)
        a.byu(0x5F); a.biu(0x5E); a.rou(0x5F); a.sb(0x5F, 0x100 - QB)
        a.movrr0(0x38, 0x5E); b1(a, 0x78, 0x5F); a.ldm(0x00, 0x01, ireg=0, bank1=False)
        a.subm(0x50, 0x00, 2)
        b1(a, 0x40 + 2 * i, 0x50); b1(a, 0x41 + 2 * i, 0x51)

def body_B(a):                                  # four lanes; products to bank 0 $00..$07
    for i in range(4):                          # lanes: bank 0 P = a + 256 B, bank 1 M = m
        a.movrr(0x56, 0x10 + i); a.movrr0(0x08 + 2 * i, 0x56); a.ld0(0x09 + 2 * i, B)
        b1(a, 0x48 + 2 * i, 0x58 + i); a.byu(0x49 + 2 * i)
    lanes(a)

def lanes(a):
    a.addm(0x48, 0x08, 8)                       # S = a + m + 256 B (bank 1)
    a.byu(0x1D); a.roum(0x08, 0x0F)             # 2a + 512 B (carry clear first)
    a.subm0(0x08, 0x48, 8)                      # D = a - m + 256 B (bank 0)
    a.byu(0x1D); a.roum(0x08, 0x0F)             # addresses: Q2 + 2 (d + 256)
    a.byu(0x1D); a.roum(0x48, 0x4F)             #            Q2 + 2 (s + 256)
    a.ld0(0x39, 0)                              # IY lo = 0: D's loads index by the lane's lo byte
    for i in range(4):                          # q(d) -> bank 1 $40.. (ldm_ro: IY hi = the lane's page)
        a.movrr(0x79, 0x09 + 2 * i); a.ldm_ro(0x40 + 2 * i, 0x08 + 2 * i, 2, ireg=1)
    for i in range(4):                          # q(s) -> bank 0 $00..
        a.movrr0(0x38, 0x48 + 2 * i); b1(a, 0x78, 0x49 + 2 * i); a.ldm(0x00 + 2 * i, 0x01 + 2 * i, ireg=0, bank1=False)
    a.subm0(0x00, 0x40, 8)                      # a m = q(s) - q(d), four lanes (never a borrow)

if __name__ == "__main__":
    random.seed(1)
    tests = [([200, 17, 255, 96], [63, 250, 255, 7]), ([0, 0, 1, 255], [0, 255, 1, 0])]
    tests += [([random.randrange(256) for _ in range(4)], [random.randrange(256) for _ in range(4)]) for _ in range(6)]
    for name, body, regs in (("A per pair", body_A, list(range(0x40, 0x48))), ("B 4 lanes", body_B, list(range(0x00, 0x08)))):
        cs = []; ok = True
        for A_, M_ in tests:
            c, v = run(body, (A_, M_), regs); cs.append(c)
            ok &= v == [x * y for x, y in zip(A_, M_)]
            if v != [x * y for x, y in zip(A_, M_)]: print("  bad", A_, M_, v)
        print(f"{name}: {min(cs)}..{max(cs)} cycles for 4 products, correct on {len(tests)}: {ok}")
    # the lanes alone (inputs already in lane form)
    c, v = run(lambda a: None, tests[0], [0, 1, 2, 3, 4, 5, 6, 7]); print("empty:", c)

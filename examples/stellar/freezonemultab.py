"""(C) a per-frame product table for a fixed multiplier k (the frame's cs or sn): T[m] = k m at TB + 2m, built four
entries a step with the run instructions (stm 8 + addm 8), then one lookup per product."""
import freezonemulbench as M
from asm import Asm
from freezonenative import b1
TB = 0x6000
def build(a, k):
    for i in range(4):                                          # lanes: bank 1 $48.. = i k - 4k (pre-step), bank 0 $08.. = 4k
        v = i * k; a.ld(0x48 + 2 * i, v & 0xFF); a.ld(0x49 + 2 * i, v >> 8)
        a.ld0(0x08 + 2 * i, (4 * k) & 0xFF); a.ld0(0x09 + 2 * i, (4 * k) >> 8)
    a.ldw(2, TB - 1); a.ld(0x57, 64)
    a.label("tb"); a.stm(0x48, 0x4F, ireg=2, bank1=True); a.addm(0x48, 0x08, 8); a.sb(0x57, 1); a.jmp("tb", cc="NZ")
def look(a, src, dst):                                          # bank-1 dst, dst + 1 = k . (bank-0 src)
    a.movrr(0x56, src); a.byu(0x57); a.biu(0x56); a.rou(0x57)   # 2 m: lo, carry → hi
    o = 0x20 | (dst & 7); a.sb(0x57, 0x100 - (TB >> 8)); a.movrr0(o, 0x56)
    b1(a, 0x79, 0x57); a.ldm_ro(dst, o, 2, ireg=1)
def body(a):
    a.ld0(0x39, 0)
    for i in range(4): look(a, 0x10 + i, 0x40 + 2 * i)
K = 53
def pre_run(bodyf, ins):
    # the build before label A (outside the timing): patch M.run by wrapping emit_qsq_init
    import freezonenative as F
    orig = F.emit_qsq_init
    F.emit_qsq_init = lambda a: (orig(a), build(a, K))
    try: return M.run(bodyf, ins, list(range(0x40, 0x48)))
    finally: F.emit_qsq_init = orig
if __name__ == "__main__":
    import random; random.seed(2)
    ok = True; cs = []
    for _ in range(6):
        A_ = [random.randrange(256) for _ in range(4)]
        c, v = pre_run(body, (A_, [0] * 4)); cs.append(c); ok &= v == [K * x for x in A_]
    c1, _ = pre_run(lambda a: look(a, 0x10, 0x40), ([9] * 4, [0] * 4))
    print(f"lookups: 4 products {min(cs)} cycles (+ last-instruction skew ~12), correct: {ok}; one: {c1}")
    c, _ = M.run(lambda a: build(a, K), ([0] * 4, [0] * 4), list(range(0x40, 0x48)))
    print("build of one 256-entry table:", c)

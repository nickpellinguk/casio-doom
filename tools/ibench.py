"""Cycle cost of single NM-320 instructions, measured in the emulator (10 copies in a 200-pass loop)."""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, DAT
import qsquare
ROOT = qsquare.ROOT
def bench(body, n=200):
    a = Asm(0x1800); a.pst("IE", 0)
    a.ldw(0, 0x0000); a.ldw(1, 0x0000); a.ldw(2, 0x4fff)
    a.label("A"); a.ld(0x6F, n)
    a.label("lp"); body(a); a.sb(0x6F, 1); a.jmp("lp", cc="NZ")
    a.label("B"); a.jmp("B")
    code = a.assemble()
    dst = "/tmp/claude-0/ib"; os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read()); r[0x1800:0x1800+len(code)] = code
    r[0x7138:0x713B] = bytes([0x70, 0x18, 0x00]); open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    open("/tmp/claude-0/ib.txt", "w").write("wait 2500\npress AC\nwait 2500\n")
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/ib.txt"], capture_output=True, text=True, env=env).stderr
    return next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
base = bench(lambda a: None)
tests = {
 "movrr (bank1<-bank0)": lambda a: [a.movrr(0x50, 0x10) for _ in range(10)],
 "ld immediate": lambda a: [a.ld(0x50, 3) for _ in range(10)],
 "sb immediate": lambda a: [a.sb(0x50, 3) for _ in range(10)],
 "an immediate": lambda a: [a.an(0x50, 3) for _ in range(10)],
 "orrr": lambda a: [a.orrr(0x50, 0x10) for _ in range(10)],
 "addm 2 bytes": lambda a: [a.addm(0x50, 0x10, 2) for _ in range(10)],
 "rod": lambda a: [a.rod(0x50) for _ in range(10)],
 "ldm 1 reg": lambda a: [a.ldm(0x50, 0x50, ireg=0, bank1=True) for _ in range(10)],
 "ldm 8 regs": lambda a: [a.ldm(0x48, 0x4F, ireg=0, bank1=True) for _ in range(10)],
 "st_inc": lambda a: [a.st_inc(0x50, 2) for _ in range(10)],
 "stlem 8 regs": lambda a: [a.stlem(0x48, 0x4F, DAT) for _ in range(10)],
 "xrm 8 regs": lambda a: [a.xrm(0x48, 0x08) for _ in range(10)],
 "nam 8 regs": lambda a: [a.nam(0x48, 0x08) for _ in range(10)],
 "byum 8 regs": lambda a: [a.byum(0x48, 0x4F) for _ in range(10)],
 "dium 8 regs": lambda a: [a.dium(0x48, 0x4F) for _ in range(10)],
 "roum 8 regs": lambda a: [a.roum(0x48, 0x4F) for _ in range(10)],
 "adw": lambda a: [a.adw(2, 1) for _ in range(10)],
 "st imm (+I)": lambda a: [(a.ldw(2, 0x4fff), a.st_imm(2, 0)) for _ in range(10)],
 "ldw (to subtract)": lambda a: [a.ldw(2, 0x4fff) for _ in range(10)],
 "ld io (I+imm8)": lambda a: [a.ld_io(0x10, 0, 5) for _ in range(10)],
 "st io (I+imm8)": lambda a: [(a.st_io(0x10, 2, 5)) for _ in range(10)],
 "ldm io 8 regs": lambda a: [a.ldm_io(0x08, 0x0F, 0, 5) for _ in range(10)],
 "stm io 8 regs": lambda a: [a.stm_io(0x08, 0x0F, 2, 5) for _ in range(10)],
 "adm imm 2 regs": lambda a: [a.adm_i(0x50, 0x51, 5) for _ in range(10)],
 "adm imm 8 regs": lambda a: [a.adm_i(0x48, 0x4F, 5) for _ in range(10)],
 "ldm fill 8 regs": lambda a: [a.ldm_fill(0x48, 0x4F, 5) for _ in range(10)],
 "tsbm imm 2 regs": lambda a: [a.tsbm_i(0x50, 0x51, 5) for _ in range(10)],
 "swp": lambda a: [a.swp(0x50) for _ in range(10)],
 "xcls": lambda a: [a.xcls(0x50, 0x10) for _ in range(10)],
 "xclsm 8 regs": lambda a: [a.xclsm(0x48, 0x08, 8) for _ in range(10)],
 "xcm 8 regs": lambda a: [a.xcm(0x48, 0x08, 8) for _ in range(10)],
 "cmpm 8 regs": lambda a: [a.cmpm(0x48, 0x4F) for _ in range(10)],
 "bit imm": lambda a: [a.bit_i(0x50, 3) for _ in range(10)],
 "bup 16 bytes + 3 ldw": lambda a: [(a.ldw(0, 0x4000), a.ldw(1, 0x4010), a.ldw(2, 0x4100), a.bup()) for _ in range(10)],
 "3 ldw (to subtract)": lambda a: [(a.ldw(0, 0x4000), a.ldw(1, 0x4010), a.ldw(2, 0x4100)) for _ in range(10)],
 "jmp (taken)": lambda a: [(a.jmp(f"j{id(a)}_{k}"), a.label(f"j{id(a)}_{k}")) for k in range(10)],
}
if __name__ == "__main__": print("loop overhead per iteration:", base / 200)
if __name__ == "__main__":
  for k, f in tests.items():
    c = bench(f); print(f"{k:22s} {(c - base) / 2000:5.1f} cycles")

"""c64gen.s against c64gen.gen() / c64build.code() for every frame, in a 6502 emulator (py65)."""
import os, pickle, subprocess, sys, tempfile
from py65.devices.mpu6502 import MPU
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c64build as B, c64gen as G

ORG, SCRIPT, OUT = 0x2000, 0x4000, 0x6000
tmp = tempfile.mkdtemp()
cfg = os.path.join(tmp, "g.cfg"); open(cfg, "w").write(f"MEMORY {{ R: start=${ORG:04X}, size=$1000, file=%O; }}\nSEGMENTS {{ CODE: load=R; }}\n")
binf = os.path.join(tmp, "g.bin")
subprocess.run(["cl65", "-t", "none", "-C", cfg, "-o", binf, os.path.join(HERE, "c64gen.s")], check=True)
for fn in os.listdir(HERE):
    if fn.endswith(".o"): os.remove(os.path.join(HERE, fn))
prog = open(binf, "rb").read()
fr = pickle.load(open(os.path.join(B.C.OUT, "frames.pkl"), "rb"))
ok = 0
for g, f in enumerate(fr):
    want, _ = B.code(f, g); sc = G.script(f)
    m = MPU(); mem = m.memory
    mem[ORG:ORG + len(prog)] = list(prog); mem[SCRIPT:SCRIPT + len(sc)] = list(sc)
    org = B.CODEBUF[g % 4]
    for a, v in ((0xE0, SCRIPT), (0xE2, OUT), (0xE4, org)): mem[a], mem[a + 1] = v & 255, v >> 8
    mem[0xE6] = (B.BANKS[g % 2] >> 8) + 3
    mem[0x0300] = 0x20; mem[0x0301] = ORG & 255; mem[0x0302] = ORG >> 8; mem[0x0303] = 0x00   # jsr gen / brk
    m.pc = 0x0300; n = 0
    while mem[m.pc] != 0 or m.pc != 0x0303:
        m.step(); n += 1
        assert n < 2_000_000
    got = bytes(mem[OUT:OUT + len(want) + 4])
    ok += got[:len(want)] == want and (mem[0xE2] | mem[0xE3] << 8) == OUT + len(want)
    if got[:len(want)] != want and ok == g:
        i = next(i for i in range(len(want)) if got[i] != want[i]); print("frame", g, "differs at", i, got[i - 4:i + 4].hex(), want[i - 4:i + 4].hex())
print(f"6502 generator: {ok} of {len(fr)} frames byte-exact")

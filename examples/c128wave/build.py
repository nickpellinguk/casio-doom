"""Build wave.prg (decoder + one coded frame) and check it on an emulated 6502 against wave.py's decoder.
Usage: python3 build.py [frame=79]  -> out/c128wave/wave.prg, out/c128wave/check.png"""
import os, sys, subprocess
import numpy as np, cv2
from py65.devices.mpu6502 import MPU
sys.path.insert(0, os.path.dirname(__file__))
import wave as Wv

HERE = os.path.dirname(os.path.abspath(__file__))


def build(frame):
    ks = list(range(66, 93)); cuts = Wv.cuts_for(ks)
    lv = Wv.source(frame, cuts)
    data = Wv.encode(lv).bytes()
    open(os.path.join(Wv.OUT, "frame.bin"), "wb").write(data)
    prg = os.path.join(Wv.OUT, "wave.prg")
    subprocess.run(["ca65", "-g", "--bin-include-dir", Wv.OUT, "-o", "/tmp/claude-0/s/734098753066/scratchpad/wavedec.o", os.path.join(HERE, "wavedec.s")],
                   check=True, cwd=HERE)
    subprocess.run(["ld65", "-C", os.path.join(HERE, "wavedec.cfg"), "-o", prg, "-Ln",
                    "/tmp/claude-0/s/734098753066/scratchpad/wavedec.lbl", "/tmp/claude-0/s/734098753066/scratchpad/wavedec.o"],
                   check=True, cwd=HERE)
    return lv, data, prg


def run(prg):
    lab = {}
    for line in open("/tmp/claude-0/s/734098753066/scratchpad/wavedec.lbl"):
        _, a, n = line.split(); lab[n.lstrip(".")] = int(a, 16)
    mem = bytearray(65536); b = open(prg, "rb").read()
    load = b[0] | b[1] << 8; mem[load:load + len(b) - 2] = b[2:]
    cpu = MPU(memory=mem); cpu.pc = lab["start"]; cpu.sp = 0xff
    steps = 0
    while cpu.pc != lab["done"]:
        cpu.step(); steps += 1
    return mem, cpu.processorCycles, steps


def screen(mem):
    """What the VIC would show: multicolour bitmap at $e000, screen $c000, colour RAM $d800, background $d021."""
    bm = np.frombuffer(bytes(mem[0xe000:0xe000 + 8000]), np.uint8).reshape(25, 40, 8)
    codes = np.stack([(bm >> s) & 3 for s in (6, 4, 2, 0)], -1)        # 25, 40, 8 rows, 4 px
    codes = codes.transpose(0, 2, 1, 3).reshape(200, 160)
    scr = mem[0xc000]; col = mem[0xd800] & 15; bgc = mem[0xd021] & 15
    colour = {0: bgc, 1: scr >> 4, 2: scr & 15, 3: col}
    return codes, np.vectorize(colour.get)(codes)


def main():
    frame = int(sys.argv[1]) if len(sys.argv) > 1 else 79
    lv, data, prg = build(frame)
    print(f"frame {frame}: {len(data)} bytes coded; wave.prg {os.path.getsize(prg)} bytes")
    mem, cyc, steps = run(prg)
    codes, cols = screen(mem)
    want = Wv.GRAY[Wv.decode(data)]                                     # python decoder, as bitmap codes
    print(f"6502 decode: {steps} instructions, {cyc} cycles = {cyc / 985248:.1f} s on a PAL C64/C128 (1 MHz)")
    print(f"bitmap matches python decoder: {(codes == want).all()} ({(codes != want).sum()} pixels differ)")
    print(f"VIC registers: $d011={mem[0xd011]:02x} $d016={mem[0xd016]:02x} $d018={mem[0xd018]:02x} "
          f"$dd00 bank bits={mem[0xdd00] & 3} screen={mem[0xc000]:02x} colour RAM={mem[0xd800]:02x} bg={mem[0xd021]}")
    import c128mock as M
    img = M.PAL[cols].astype(np.uint8)
    cv2.imwrite(os.path.join(Wv.OUT, "check.png"), cv2.resize(img[..., ::-1], (640, 400), interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "..", "c128rick"))
    main()

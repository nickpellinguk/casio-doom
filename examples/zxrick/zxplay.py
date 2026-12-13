#!/usr/bin/env python3
"""Python player for the Spectrum screen stream (out/zx/rick.scrs: 6912-byte SCR frames, 12.5 fps).

Plays the frames as the Spectrum would show them (bitmap row interleave, attributes, Fuse's palette)
inside a 32-pixel border, to a looping GIF at 80 ms a frame. It also reports what changes from
frame to frame, as a guide for the coming delta / VQ coder.

--check K,K,..  puts screen K in a 48K snapshot (SkoolKit bin2sna: screen at 16384, DI; JR $ at 23296),
runs it in Fuse under Xvfb, screenshots the emulator window and compares it with the player's frame.

    python3 examples/zxrick/zxplay.py [--check 0,64,128]     -> out/zx/rick-zx.gif
"""
import argparse, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
import zxscreen as Z

FPS, BORDER = 12.5, 32


def frames(path):
    d = open(path, "rb").read(); assert len(d) % 6912 == 0
    return [d[k:k + 6912] for k in range(0, len(d), 6912)]


def with_border(img, colour=0):
    out = np.zeros((192 + 2 * BORDER, 256 + 2 * BORDER, 3), np.uint8); out[:] = Z.PALETTE[colour]
    out[BORDER:BORDER + 192, BORDER:BORDER + 256] = img; return out


def stats(scrs):
    a = np.frombuffer(b"".join(scrs), np.uint8).reshape(len(scrs), 6912)
    d = a[1:] != a[:-1]
    return d[:, :6144].sum(1), d[:, 6144:].sum(1)


def fuse_shot(scr, out_png, display=":97"):
    """Screen in Fuse (48K), screenshot of its 320 x 240 window -> 192 x 256 x 3."""
    with tempfile.TemporaryDirectory() as t:
        blob = bytearray(scr) + bytes(23296 - 16384 - 6912) + bytes([0xF3, 0x18, 0xFE])    # DI; JR $
        open(f"{t}/s.bin", "wb").write(blob)
        subprocess.run(["bin2sna.py", "-o", "16384", "-s", "23296", "-p", "32768", "-b", "0", f"{t}/s.bin", f"{t}/s.z80"],
                       check=True, capture_output=True)
        xv = subprocess.Popen(["Xvfb", display, "-screen", "0", "640x480x24"], stderr=subprocess.DEVNULL)
        time.sleep(1.0)
        env = dict(os.environ, DISPLAY=display, SDL_AUDIODRIVER="dummy")
        fu = subprocess.Popen(["fuse-sdl", "--machine", "48", "--no-sound", "--no-confirm-actions", "--snapshot", f"{t}/s.z80"],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(4.0)
        subprocess.run(["import", "-display", display, "-window", "root", out_png], check=True)
        fu.kill(); xv.kill(); fu.wait(); xv.wait()
    img = np.array(Image.open(out_png).convert("RGB"))
    return img


def index_map(img):
    """RGB -> palette index (0-15) by nearest colour; Fuse's own levels (197 / 194 normal) differ a little."""
    ref = Z.PALETTE.astype(int); ref = np.where(ref == 0xC0, 196, ref)
    d = ((img[..., None, :].astype(int) - ref) ** 2).sum(-1); return d.argmin(-1)


def locate(shot, want):
    """Offset where the 256 x 192 picture sits in the screenshot, compared as palette indices
    (BRIGHT black and black are the same colour, so both count as 0)."""
    s, w = index_map(shot), index_map(want)
    s = np.where(s == 8, 0, s); w = np.where(w == 8, 0, w)
    for y in range(shot.shape[0] - 191):
        for x in range(shot.shape[1] - 255):
            if s[y, x] == w[0, 0] and (s[y:y + 192, x:x + 256] == w).all(): return 1, y, x
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scrs", default=os.path.join(ROOT, "out", "zx", "rick.scrs"))
    ap.add_argument("--check", default=""); o = ap.parse_args()
    scrs = frames(o.scrs)
    imgs = [with_border(Z.render(s)) for s in scrs]
    ims = [Image.fromarray(i).resize((i.shape[1] * 2, i.shape[0] * 2), Image.NEAREST) for i in imgs]
    gif = os.path.join(ROOT, "out", "zx", "rick-zx.gif")
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)
    bm, at = stats(scrs)
    print(f"{len(scrs)} frames, {len(scrs) / FPS:.2f} s at {FPS:g} fps -> {gif}")
    print(f"changed per frame: bitmap bytes mean {bm.mean():.0f} of 6144, attribute bytes mean {at.mean():.0f} of 768; "
          f"raw stream {len(scrs) * 6912} B")
    for k in [int(x) for x in o.check.split(",") if x]:
        want = Z.render(scrs[k])
        shot = fuse_shot(scrs[k], os.path.join(ROOT, "out", "zx", f"fuse-{k}.png"))
        hit = locate(shot, want)
        print(f"frame {k}: Fuse window {shot.shape[1]}x{shot.shape[0]}: " +
              (f"exact match at scale {hit[0]}, offset {hit[2]},{hit[1]}" if hit else "NO exact match"))

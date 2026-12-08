"""Bad Apple as 95x63 1-bit frames: crop 4:3 to 3:2, area-scale, threshold."""
import subprocess, sys
import numpy as np

W, H = 95, 63

def frames(path, fps=10, start=0, dur=None):
    vf = f"fps={fps},crop=480:320:0:20,scale={W}:{H}:flags=area"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)] + (["-t", str(dur)] if dur else []) + \
          ["-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W) < 128      # True = black

def changed_bytes(fr):
    """Changed 8-pixel row bytes per frame (rough delta-coding cost)."""
    p = np.packbits(np.pad(fr, ((0, 0), (0, 0), (0, 1))), axis=2)
    return (p[1:] != p[:-1]).sum(axis=(1, 2))

if __name__ == "__main__":
    from PIL import Image
    src, out, fps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    fr = frames(src, fps)
    c = changed_bytes(fr)
    print(f"{len(fr)} frames at {fps} fps; changed bytes/frame mean {c.mean():.1f}, "
          f"max {c.max()}; raw delta total {c.sum()*2/1024:.0f} KB (byte+pos)")
    ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((3*W, 3*H), Image.NEAREST) for f in fr]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=1000//fps, loop=0)

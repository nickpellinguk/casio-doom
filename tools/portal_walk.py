#!/usr/bin/env python3
"""Record the native portal demo on the emulated fx-7000G at the calculator's real speed (one GIF
frame per 100 ms of emulated time). The key script is planned in closed loop: each step holds a key
in 200 ms taps until fxrun's `regs` reports the pose (cx $14, cz $15, yaw from bank-1 $64/$65) meets
its goal. Route: start in the corner opposite both portals with both in view, walk to portal A
and through it (out of B), then turn and walk to A again and through it,
and cross to beside A to look into A and see A again through itself."""
import math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal as P, logkernel as Kn
from PIL import Image

START = (240, 16, 448)                      # far corner from both portals, facing between them
HDR = "wait 2500\npress AC\nwait 300\n"


def bearing(x, z, tx, tz):                  # yaw (0 = +z, 128 = +x) from (x, z) to (tx, tz)
    return round(math.atan2(tx - x, tz - z)*P.NA/(2*math.pi)) % P.NA


def facing(tx, tz, tol=4):                  # goal: pointing at (tx, tz)
    return lambda x, z, y: abs((y - bearing(x, z, tx, tz) + 256) % 512 - 256) <= tol


def turn_to(tx, tz):                        # (key, goal) turning the short way, decided at plan time
    return ("TURN", (tx, tz))


ROUTE = [                                   # (key, goal on (cx, cz, yaw 0..511), pause ms after)
    ("WAIT", None, 1500),                                  # both portals in view from the corner
    turn_to(128, 256) + (300,),                            # face portal A
    ("UP",    lambda x, z, y: z < 200 and x < 40, 0),      # walk through A, out of B
    ("UP",    lambda x, z, y: x >= 56, 300),
    turn_to(128, 256) + (300,),                            # face portal A again
    ("UP",    lambda x, z, y: x < 40 and z < 200, 0),      # through A once more, out of B
    ("UP",    lambda x, z, y: x >= 40, 300),
    turn_to(160, 240) + (0,),                              # cross the room to beside portal A
    ("UP",    lambda x, z, y: z >= 224, 300),
    ("YAW", 456, 3000),                                    # look into A: A again inside it
]
FXRUN = os.path.join(Kn.ROOT, "build", "fxrun")


def pose(dst, body):
    path = os.path.join(Kn.ROOT, "out", "portal-plan.txt")
    open(path, "w").write(HDR + body + "regs 14 15 64 65\n")
    o = subprocess.run([FXRUN, "-d", dst, path], capture_output=True, text=True, check=True).stdout.split()
    cx, cz, lo, hi = (int(v, 16) for v in o[o.index("REGS") + 1:][:4])
    return cx, cz, ((lo | hi << 8)//4 + P.MID) % P.NA


def plan(dst, route=ROUTE):
    body = "wait 600\n"
    for key, goal, pause in route:
        if key == "YAW":                    # turn the short way to an absolute yaw
            x, z, y = pose(dst, body); t = goal
            key = "RIGHT" if (t - y) % P.NA < P.NA//2 else "LEFT"
            goal = lambda x, z, y, t=t: abs((y - t + 256) % 512 - 256) <= 4
        if key == "TURN":
            x, z, y = pose(dst, body)
            key = "RIGHT" if (bearing(x, z, *goal) - y) % P.NA < P.NA//2 else "LEFT"
            goal = facing(*goal)
        while key != "WAIT" and not goal(*pose(dst, body)):
            body += f"hold 200\ngap 0\npress {key}\n"
        body += f"wait {pause}\n" if pause else ""
    return body


def main(out=os.path.join(Kn.ROOT, "media", "portal-walk.gif")):
    P.HALT = False
    labels, dst, *_ = P.build(*START)
    body = plan(dst)
    rec = os.path.join(Kn.ROOT, "out", "portal-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    path = os.path.join(Kn.ROOT, "out", "portal-walk.txt")
    open(path, "w").write(HDR + f"record {rec} 100\n" + body + "record off\n")
    subprocess.run([FXRUN, "-d", dst, path], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P")
              for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames ({len(frames) / 10:.1f} s real time) -> {out}")


if __name__ == "__main__":
    main()

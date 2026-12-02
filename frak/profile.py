#!/usr/bin/env python3
"""Profile Frak! on the emulator: cycles per routine over a scripted play session.

Builds the ROM (frakrom.py) with one level, starts it from the menu with EXE, plays a fixed run of
key presses and attributes every cycle to the routine it was spent in (by code label)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import frakrom as F

ROUTINES = [  # (first label, name): a routine runs to the next one listed
    ("menu", "menu"), ("go", "level load"), ("restart", "level (re)start"), ("hz_clr", "level (re)start"),
    ("P_keys", "frame: keys + tick loop"), ("P_camera", "frame: camera + Trogg/yoyo draw"),
    ("P_copy", "frame: copy window to LCD"), ("P_restore", "frame: restore under sprites"), ("B", "frame: end"),
    ("draw", "draw sprite"), ("draws", "draw sprite, saving under it"), ("restore_all", "restore under sprites"),
    ("yo_draw", "draw yoyo + string"), ("pfind", "platform_find"), ("lfind", "ladder_find"), ("norm", "normalise y"),
    ("sclimb", "standing (climb start)"), ("standing", "standing"), ("falling", "falling"), ("climbing", "climbing"),
    ("tick", "tick (keys, dispatch)"), ("timg", "Trogg image select"), ("collide_all", "collisions"),
    ("hz_spawn", "hazard spawn"), ("hz_rx", "random"), ("hazards", "hazard movement"),
    ("draw_movers", "draw balloons + daggers"), ("yo_ldr", "yoyo logic"), ("yo_keys", "yoyo keys"),
    ("yo_init", "yoyo init")]
KEYS = ("wait 300\nhold 2600\npress UP\nwait 100\nhold 2600\npress RIGHT\nwait 100\nhold 1200\npress LEFT\n"
        "wait 100\nhold 600\npress UP\nwait 600\nhold 2500\npress RIGHT\nwait 3000\nhold 2000\npress LEFT\nwait 2000")


def profile(level, keys=KEYS):
    labels, dst, _ = F.build([level])
    os.makedirs("/tmp/claude-0/frak", exist_ok=True)
    prof, sc = "/tmp/claude-0/frak/prof.txt", "/tmp/claude-0/frak/p.txt"
    open(sc, "w").write("wait 2500\npress AC\nwait 400\npress EXE\nwait 1500\n" + keys + "\n")
    out = subprocess.run([os.path.join(F.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof)).stderr
    frame = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    marks = sorted((labels[k], n) for k, n in ROUTINES if k in labels)
    per = {}
    for line in open(prof):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if not (F.CODE <= adr < 0x4000 or 0x8000 <= adr < 0xC000): n = "(calculator OS / boot)"
        else: n = next((n for m, n in reversed(marks) if m <= adr), "(startup)")
        per[n] = per.get(n, 0) + c
    return per, frame


if __name__ == "__main__":
    for level in sys.argv[1:] or ("room_A_1", "room_B_1", "room_A_4"):
        per, frame = profile(level)
        skip = ("(calculator OS / boot)", "menu", "level load", "(startup)")
        play = {k: v for k, v in per.items() if k not in skip}; tot = sum(play.values())
        print(f"\n== {level}: play {tot:,} cycles ({tot / 910000:.1f} s at 910 kHz); first frame {frame:,} cycles;"
              f" load {per.get('level load', 0):,}")
        for k, v in sorted(play.items(), key=lambda t: -t[1]): print(f"  {k:34s} {v:12,d}  {100 * v / tot:5.1f}%")

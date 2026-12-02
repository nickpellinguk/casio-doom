#!/usr/bin/env python3
"""Profile Frak! on the emulator: cycles per routine over a scripted play session."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import game as G

REGIONS = [("clr", "load: clear bitmaps"), ("obj", "load: draw level"), ("cpy", "load: clean copy"),
           ("restart", "restart"), ("P_keys", "keys + tick loop"), ("P_camera", "camera + Trogg frame"),
           ("P_copy", "copy window to LCD"), ("P_restore", "restore (side stack)"), ("restore_all", "restore (side stack)"), ("draws", "draw Trogg (saving)"), ("B", "frame end"),
           ("draw", "draw sprite (Trogg / level)"), ("pfind", "platform_find"), ("lfind", "ladder_find"),
           ("lf_found", "ladder_find (found)"), ("norm", "normalise y"), ("standing", "standing"),
           ("falling", "falling"), ("climbing", "climbing"), ("tick", "tick (keys, dispatch)"), ("collide_all", "collisions"), ("timg", "Trogg image select"), ("restore_one", "restore (side stack)"), ("hazards", "balloons + daggers (move)"), ("hz_spawn", "balloons + daggers (spawn)"), ("hz_rx", "random"), ("dm_lp", "draw balloons + daggers")]


def profile(level, keys, secs):
    labels, dst, lv, Lv, cs, tid = G.build(level)
    prof = "/tmp/claude-0/frak/prof.txt"
    open("/tmp/claude-0/frak/p.txt", "w").write("wait 2500\npress AC\nwait 400\n" + keys + "\n")
    out = subprocess.run([os.path.join(G.ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/frak/p.txt"],
                         capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof)).stderr
    marks = sorted((labels[k], name) for k, name in REGIONS if k in labels)
    per = {}; total = 0
    for line in open(prof):
        adr, c = line.split(); adr = int(adr, 16); c = int(c)
        if not (G.CODE <= adr < 0x3000): per["(calculator OS / boot)"] = per.get("(calculator OS / boot)", 0) + c; continue
        name = "(startup)"
        for m, n in marks:
            if m <= adr: name = n
        per[name] = per.get(name, 0) + c
    return per, labels


if __name__ == "__main__":
    keys = ("wait 300\nhold 2600\npress UP\nwait 100\nhold 2600\npress RIGHT\nwait 100\nhold 1200\npress LEFT\n"
            "wait 100\nhold 600\npress UP\nwait 600\nhold 2500\npress RIGHT\nwait 3000\nhold 2000\npress LEFT\nwait 2000")
    for level in ("room_A_1", "room_B_1"):
        per, labels = profile(level, keys, 20)
        load = sum(v for k, v in per.items() if k and k.startswith("load"))
        os_ = per.pop("(calculator OS / boot)", 0)
        play = {k: v for k, v in per.items() if not (k and k.startswith("load"))}
        tot = sum(play.values())
        print(f"\n== {level}: load {load:,} cycles ({load/910000:.2f} s); play {tot:,} cycles ({tot/910000:.1f} s)")
        logic = sum(v for k, v in play.items() if k in ("platform_find", "ladder_find", "ladder_find (found)",
                    "normalise y", "standing", "falling", "climbing", "tick (keys, dispatch)", "keys + tick loop"))
        for k, v in sorted(play.items(), key=lambda t: -t[1]):
            print(f"  {k:32s} {v:12,d}  {100*v/tot:5.1f}%")
        print(f"  {'(game logic in total)':32s} {logic:12,d}  {100*logic/tot:5.1f}%")

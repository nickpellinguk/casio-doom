#!/usr/bin/env python3
"""Profile the native free-vertex zone renderer (freezonenative.py): cycles per routine for one frame at
poses of the walk. fxbench's per-address cycle counts (PROF) are attributed to the nearest preceding
routine label (upper-case names: SIDE, FA_l, ...) in any of the code segments, then grouped.

    python3 examples/stellar/freezoneprof.py [pose ...]       # default: 9 poses across the walk
"""
import os, re, subprocess, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freezonenative as F
N = F.N

GROUPS = {                                    # label prefix -> group (longest prefix wins)
    "MAIN": "frame setup (QSQ table init)", "FRAME": "frame setup", "CLR_VC": "frame setup", "FSTART": "frame setup",
    "WALK": "walk", "WK_": "walk",
    "SIDE": "SIDE (record, face, near test, projection)", "HPREP": "SIDE (record, face, near test, projection)",
    "VERT": "VERT (vertex transform)", "MUL": "MUL",
    "NCL": "near/guard clip", "GCL": "near/guard clip", "GUARD": "near/guard clip", "LRP": "near/guard clip",
    "PROJX": "PROJX/PROJY", "PROJY": "PROJX/PROJY", "LOGPOS": "LOG", "LOG": "LOG", "EXP": "EXP",
    "DRAWSIDE": "DRAWSIDE/DRAWPORTAL (setup, L/S pass)", "DRAWPORTAL": "DRAWSIDE/DRAWPORTAL (setup, L/S pass)",
    "ENDS": "ENDS", "EN_": "ENDS",
    "EDGE": "EDGE", "ED_": "EDGE", "EG_": "EDGE", "EDIV": "EDGE", "EDGEY": "EDGE",
    "DG": "EDGE", "DH": "EDGE", "DE": "EDGE", "DX": "EDGE",          # EDGE's column cells (Duff)
    "ECOLS": "ECOLS (column span)", "EC_": "ECOLS (column span)",
    "SD_": "SIDE (record, face, near test, projection)", "SD_GUARD": "near/guard clip",
    "XTERM": "VERT (vertex transform)", "YTERM": "VERT (vertex transform)",
    "FACE": "FACE", "FA_": "FACE", "RT": "RT/BT (bitmap toggles)", "BT": "RT/BT (bitmap toggles)",
    "SPANS": "spans (stretches, intervals)", "TESTGE": "spans (tests)", "COND": "spans (tests)",
    "SCAN": "spans (scans)", "PUSHSPL": "spans (scans)", "VALS": "spans (values)", "SEL": "spans (choices)",
    "LPTR": "spans (choices)", "DRAWF": "DRAWF (faces)", "MKWIN": "child windows", "COPYL": "child windows",
    "CHADD": "child windows", "ST96": "frame setup", "IVW": "spans (choices)", "IVO": "spans (choices)",
    "CHT": "spans (choices)", "CHB": "spans (choices)", "CH3": "spans (choices)", "CONDV": "spans (tests)",
    "GEX": "spans (tests)", "FBK": "spans (scans)", "SP_": "spans (stretches, intervals)",
    "CREASE": "creases", "FLIP": "creases", "CORNER": "corner lines", "FINISH": "FINISH (integrate, LCD)",
}


def group(name):
    best = max((p for p in GROUPS if name.startswith(p)), key=len, default=None)
    return GROUPS[best] if best else name


def profile(idx, poses):
    px, py, ang, z0, E = [int(v) for v in poses[idx]]
    dst, labels, _ = F.build_frame((px, py, ang, E), z0, name="rom-fzprof")
    named = sorted((v, n) for n, v in labels.items() if re.match(r"^[A-Z][A-Za-z0-9_]*$", n) and n not in ("A", "B"))
    named.append((labels["A"], "MAIN")); named.sort()
    prof, profn, sc = "/tmp/claude-0/fzprof.out", "/tmp/claude-0/fzprofn.out", "/tmp/claude-0/fzprof.txt"
    open(sc, "w").write("wait 2500\npress AC\nwait 9000000\n")
    out = subprocess.run([os.path.join(N.ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", PROF=prof, PROFN=profn)).stderr
    frame = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    segs = [(org, end) for org, end in F.SEGS]
    fine = {}
    for line in open(prof):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if not any(org <= adr < end for org, end in segs) or adr == labels["B"]: continue   # (B: the idle loop)
        if F.CODE <= adr < labels["A"]: continue   # start-up (before the frame)
        n = next((n for m, n in reversed(named) if m <= adr and (m >= 0x8000) == (adr >= 0x8000)), "?")
        fine[n] = fine.get(n, 0) + c
    hits = {}                                 # executions of each label's first instruction: its calls / passes
    at = {v: n for v, n in named}
    for line in open(profn):
        adr, k = line.split(); adr = int(adr, 16)
        if adr in at: hits[at[adr]] = int(k)
    return frame, fine, hits


if __name__ == "__main__":
    poses = json.load(open("/tmp/claude-0/e1/poses.json"))
    idxs = [int(v) for v in sys.argv[1:]] or list(range(0, len(poses), len(poses) // 8))[:9]
    totg, totf, toth, frames = {}, {}, {}, []
    for i in idxs:
        frame, fine, hits = profile(i, poses); frames.append(frame)
        for n, h in hits.items(): toth[n] = toth.get(n, 0) + h
        per = {}
        for n, c in fine.items(): per[group(n)] = per.get(group(n), 0) + c
        top = sorted(per.items(), key=lambda kv: -kv[1])[:5]
        print(f"pose {i:3d} zone {poses[i][3]:2d}: {frame:>9,} cycles  " + "  ".join(f"{g.split(' ')[0]} {100 * c / frame:.0f}%" for g, c in top), flush=True)
        for g, c in per.items(): totg[g] = totg.get(g, 0) + c
        for n, c in fine.items(): totf[n] = totf.get(n, 0) + c
    s, k = sum(totg.values()), len(idxs)
    print(f"\n== mean frame {sum(frames) // k:,} cycles ({sum(frames) / k / 910e3:.2f} s at 910k cycles/s); slowest {max(frames):,}")
    for g, c in sorted(totg.items(), key=lambda kv: -kv[1]):
        print(f"  {g:44s} {c // k:>10,} {100 * c / s:5.1f}%")
    print("\n== by label (mean per frame; entries: executions of the label's first instruction)")
    for n, c in sorted(totf.items(), key=lambda kv: -kv[1])[:32]:
        h = toth.get(n, 0)
        print(f"  {n:20s} {c // k:>10,} {100 * c / s:5.1f}%  {h / k:8.1f} entries  {c / h if h else 0:8.0f} cycles each")

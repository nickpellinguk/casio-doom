#!/usr/bin/env python3
"""Per-instruction profile of DEPTH, LOG and EXP on one pose: a label before each of their instructions (they survive
the optimiser; ~0.4% slower), cycles per source line.  cd examples/stellar; python3 freezoneiprof.py 238 [min cycles]"""
"""Per-instruction profile of the native frame: each emitted instruction tagged with its method and source line."""
import sys, os, json, inspect, pickle, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freezonenative as F, freezoneprof as P
from asm import Asm
TAG = {}                 # id(asm) -> list of (pos, meth, file:line)
FUNCS = {"emit_depth", "emit_log", "_log_ends", "emit_exp", "_exp_ends", "emit_exp_ends"}
NT = [0]; INFO = {}
def wrap(name, f):
    def w(self, *a, **k):
        st = inspect.stack()
        hit = next((fr for fr in st[1:8] if fr.function in FUNCS), None)
        if hit is None or getattr(self, "_in", False): return f(self, *a, **k)
        self._in = True
        try:
            t = f"zt_{NT[0]}"; NT[0] += 1
            Asm.label(self, t); INFO[t] = (name, f"{os.path.basename(hit.filename)}:{hit.lineno}", hit.function)
            return f(self, *a, **k)
        finally: self._in = False
    return w
for n, f in list(vars(Asm).items()):
    if callable(f) and not n.startswith("_") and n not in ("assemble", "label"): setattr(Asm, n, wrap(n, f))
SEGS = []
ocb = F.code_blobs
def cb(a):
    out = ocb(a); SEGS[:] = [(x, org) for x, (org, _) in zip([a] + a.more, out)]; return out
F.code_blobs = cb
poses = json.load(open('/tmp/claude-0/e1/poses.json'))
i = int(sys.argv[1])
frame, fine, hits = P.profile(i, poses)
cyc = {}; cnt = {}
for line in open("/tmp/claude-0/fzprof.out"): ad, c = line.split(); cyc[int(ad, 16)] = int(c)
for line in open("/tmp/claude-0/fzprofn.out"): ad, c = line.split(); cnt[int(ad, 16)] = int(c)
rows = []
labels = {}
for x, org in SEGS: labels.update(x.labels)
ads = sorted((labels[t], t) for t in INFO if t in labels)
for (ad, t), nxt in zip(ads, ads[1:] + [(ads[-1][0] + 3, None)]):
    c = sum(cyc.get(x, 0) for x in range(ad, nxt[0] if nxt[0] - ad < 40 else ad + 3))
    rows.append((ad, INFO[t][0], INFO[t][1], INFO[t][2], cnt.get(ad, 0), c, ""))
pickle.dump(dict(frame=frame, rows=rows, labels=labels, fine=fine, hits=hits), open(f'/tmp/claude-0/iprof{i}.pkl', 'wb'))
print(frame, len(rows))

REPORT = r"""
import pickle, sys
d = pickle.load(open(f'/tmp/claude-0/iprof{i}.pkl','rb')); rows = d['rows']
print("frame", d['frame'], "fine DEPTH", d['fine'].get('DEPTH'), "LOG", d['fine'].get('LOG'), "EXP", d['fine'].get('EXP'), "hits", {k: d['hits'].get(k) for k in ('DEPTH','LOG','EXP')})
src = {"freezonenative.py": open('/home/user/casio-doom/examples/stellar/freezonenative.py').read().splitlines(),
       "native.py": open('/home/user/casio-doom/doom/native.py').read().splitlines()}
by = {}
for ad, meth, s, fn, n, c, _ in rows:
    g = "DEPTH" if fn == "emit_depth" else ("LOG" if "log" in fn else "EXP")
    e = by.setdefault((g, s), [0, 0, []]); e[0] += c; e[1] = max(e[1], n); e[2].append(meth)
for g in ("DEPTH", "LOG", "EXP"):
    items = [(s, v) for (gg, s), v in by.items() if gg == g]
    print(f"\n== {g}: {sum(v[0] for s, v in items):,}")
    for s, (c, n, ms) in sorted(items, key=lambda kv: int(kv[0].split(':')[1])):
        f, l = s.split(":")
        if c >= int(sys.argv[2]) if len(sys.argv) > 2 else 1000: print(f"{c:7,} x{n:4} {l:>5} {src[f][int(l) - 1].strip()[:100]}")
"""
exec(REPORT)

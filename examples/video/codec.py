"""Column transition codec for 1-bit video (encoder + reference decoder).

Each frame is 95 columns of 63 pixels.  A column is its list of transitions
(rows where the colour flips, starting white), so its 8 LCD bytes are the XOR
of a "white above y, black from y down" mask for each transition.

Per frame the columns are coded left to right.  Line symbols (table L):
  Tk     the next k columns are unchanged from the previous frame
  Ak     the next k columns are copies of the column to their left
  t / a  edit the previous frame's column / the left column:
         a sequence of edit symbols (table D) walking the reference list:
           d-3..d3  emit ref[j] + d, move to ref[j+1]
           skip     drop ref[j]
           n g      emit a new transition g rows after the previous one
           end      drop the rest of the reference, column done
The encoder is lossy: a transition within TOL rows of its reference snaps to it.
"""
import heapq, collections
import numpy as np

H, W = 63, 95
TMAX = 60                  # longest T run symbol
DMAX = 4
NEWBITS = 6


def transitions(col):
    return [int(i) for i in np.flatnonzero(np.diff(np.concatenate([[0], col.astype(np.int8)])))]


def render(tr):
    c = np.zeros(H, bool)
    for y in tr: c[y:] ^= True
    return c


# ---------------- edit alignment ----------------
def align(ref, cur, tol, cost):
    """Cheapest edit script turning ref into (approximately) cur.
    Returns (bits, symbols, output list)."""
    n, m = len(ref), len(cur)
    INF = 1e9
    # D[i][k]: best cost having consumed ref[:i] and produced cur[:k]
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0
    for i in range(n + 1):
        for k in range(m + 1):
            c0 = D[i][k]
            if c0 >= INF: continue
            if i < n:                                    # skip ref[i]
                c = c0 + cost[('skip',)]
                if c < D[i + 1][k]: D[i + 1][k], B[i + 1][k] = c, ('skip', None)
            if k < m:                                    # new
                g = cur[k] - (cur[k - 1] + 1 if k else 0)
                c = c0 + (cost[('n', g)] if g >= 0 else 99)
                if c < D[i][k + 1]: D[i][k + 1], B[i][k + 1] = c, ('new', cur[k])
            if i < n and k < m and abs(cur[k] - ref[i]) <= DMAX:
                y = ref[i] if abs(cur[k] - ref[i]) <= tol else cur[k]
                c = c0 + cost[('d', y - ref[i])]
                if c < D[i + 1][k + 1]: D[i + 1][k + 1], B[i + 1][k + 1] = c, ('d', y)
    # finish: either consumed all ref, or 'end' drops the rest
    best = None
    for i in range(n + 1):
        c = D[i][m] + (cost[('end',)] if i < n or True else 0)
        if best is None or c < best[0]: best = (c, i)
    c, i = best
    k = m; syms = []; out = []
    while i or k:
        op, v = B[i][k]
        if op == 'skip': syms.append(('skip',)); i -= 1
        elif op == 'new': syms.append(('new', v)); out.append(v); k -= 1
        else: syms.append(('d', v - ref[i - 1])); out.append(v); i -= 1; k -= 1
    syms.reverse(); out.reverse(); syms.append(('end',))
    # outputs must stay strictly increasing (snapping can collide)
    if any(out[j] >= out[j + 1] for j in range(len(out) - 1)): return None
    # 'new' carries the gap after the previous output
    k = 0; prev = -1; fixed = []
    for q in syms:
        if q[0] == 'new': fixed.append(('n', q[1] - prev - 1)); prev = q[1]
        elif q[0] == 'd': fixed.append(q); prev = out[k]
        else: fixed.append(q)
        if q[0] in ('new', 'd'): k += 1
    syms = fixed
    return c, syms, out


class Model:
    """Static code lengths (bits) used by the encoder's choices."""
    def __init__(self, L=None, D=None):
        self.L = L or collections.defaultdict(lambda: 4.0)
        if D is None:                            # first pass: a rough prior
            D = collections.defaultdict(lambda: 7.0)
            D.update({('d', 0): 1.0, ('end',): 2.0, ('skip',): 4.0})
            for v in range(1, DMAX + 1): D[('d', v)] = D[('d', -v)] = 3.0 + v
        self.D = D


# Player cycles, fitted to the emulator (examples/video/player.py): per frame, per
# Huffman bit, per symbol / column / edit kind.
COST = dict(const=16048, bit=35.6, Tsym=96.5, Asym=288.1, Acol=644.5, ed=833.0,
            d0=75.5, dn=388.1, skip=167.9, n=245.0, rest=166.0)


def col_costs(syms, prev, out, model):
    """Estimated player cycles of each coded column of one frame: {x: cycles}."""
    cost = {}; x = 0; ref = None; j = 0
    for t, q in syms:
        bits = model.L[q] if t == 'L' else model.D[q]
        if t == 'L':
            if q[0] == 'T': c = COST['Tsym']; x += q[1]
            elif q[0] == 'A':
                for i in range(q[1]): cost[x + i] = COST['Acol'] + (COST['Asym'] + bits * COST['bit']) / q[1]
                x += q[1]; continue
            else:
                c = COST['ed']; ref = prev[x] if q[0] == 't' else out[x - 1]; j = 0; x += 1
                cost[x - 1] = c + bits * COST['bit']; continue
            continue
        k = q[0]
        if k == 'd': c = COST['d0' if q[1] == 0 else 'dn']; j += 1
        elif k == 'skip': c = COST['skip']; j += 1
        elif k == 'n': c = COST['n']
        else: c = COST['rest'] * (len(ref) - j)
        cost[x - 1] += c + bits * COST['bit']
    return cost


def frame_cost(syms, prev, out, model):
    tsyms = sum(1 for t, q in syms if t == 'L' and q[0] == 'T')
    return COST['const'] + tsyms * (COST['Tsym'] + 2 * COST['bit']) + sum(col_costs(syms, prev, out, model).values())


def encode_frames(frames, tol, model, budget=None):
    """-> list of per-frame symbol lists, decoded frames.  With a cycle budget, a
    frame over it leaves its costliest column updates to the next frame."""
    prev = [[] for _ in range(W)]
    allsyms, decoded = [], []
    for f in frames:
        hold = set()
        while True:
            syms, out = encode_frame(f, prev, tol, model, hold)
            if budget is None or frame_cost(syms, prev, out, model) <= budget: break
            cc = col_costs(syms, prev, out, model)
            cand = [x for x in cc if x not in hold]
            if not cand: break
            hold.add(max(cand, key=lambda x: cc[x]))
        allsyms.append(syms); decoded.append(out); prev = out
    return allsyms, decoded


def encode_frame(f, prev, tol, model, hold=()):
    if True:
        cols = [transitions(f[:, x]) for x in range(W)]
        out, syms = [], []
        run, kind = 0, None
        def flush():
            nonlocal run
            while run:
                k = min(run, TMAX); syms.append(('L', (kind, k))); run -= k
        for x in range(W):
            cur = cols[x] if x not in hold else prev[x]          # held: keep last frame's column
            cand = []
            if cur == prev[x]: cand.append((0, 'T', None, cur))
            ca = 0.5 if kind == 'A' and run else 3.0            # a run of 'A' is nearly free
            if x and cur == out[x - 1]: cand.append((ca, 'A', None, cur))
            for tag, ref in (('t', prev[x]), ('a', out[x - 1] if x else None)):
                if ref is None: continue
                tt = tol if isinstance(tol, int) else tol[tag == 'a']      # (temporal, spatial)
                r = align(ref, cur, tt, model.D)
                if r is None: r = align(ref, cur, 0, model.D)
                c, s, o = r
                if o == prev[x]: cand.append((0, 'T', None, o))
                elif x and o == out[x - 1]: cand.append((ca, 'A', None, o))
                else: cand.append((c + model.L[(tag,)], tag, s, o))
            c, tag, s, o = min(cand, key=lambda q: (q[0], q[1] != 'T'))
            if tag in ('T', 'A'):
                if kind != tag: flush(); kind = tag
                run += 1
            else:
                flush(); syms.append(('L', (tag,)))
                if s: syms += [('D', q) for q in s]
            out.append(o)
        flush()
        return syms, out


# ---------------- Huffman ----------------
def huffman(counts):
    """Code lengths for a symbol->count dict (length-limited is not needed here)."""
    if len(counts) == 1: return {next(iter(counts)): 1}
    h = [(c, i, (s,)) for i, (s, c) in enumerate(counts.items())]
    heapq.heapify(h); n = len(h)
    depth = collections.Counter()
    while len(h) > 1:
        c1, _, a = heapq.heappop(h); c2, _, b = heapq.heappop(h)
        for s in a + b: depth[s] += 1
        heapq.heappush(h, (c1 + c2, n, a + b)); n += 1
    return dict(depth)


def canonical(lengths):
    """symbol -> (code, length), canonical order."""
    code, prevlen, out = 0, 0, {}
    for s, l in sorted(lengths.items(), key=lambda q: (q[1], repr(q[0]))):
        code <<= (l - prevlen); out[s] = (code, l); code += 1; prevlen = l
    return out


def key(s):
    return s


def build_tables(allsyms):
    cL, cD = collections.Counter(), collections.Counter()
    for syms in allsyms:
        for t, s in syms:
            (cL if t == 'L' else cD)[key(s)] += 1
    return huffman(cL), huffman(cD)


def encode(frames, tol, passes=3, budget=None):
    model = Model()
    for p in range(passes):
        allsyms, decoded = encode_frames(frames, tol, model, budget if p == passes - 1 else None)
        lL, lD = build_tables(allsyms)
        model = Model(collections.defaultdict(lambda: 12.0, {k: float(v) for k, v in lL.items()}),
                      collections.defaultdict(lambda: 12.0, {k: float(v) for k, v in lD.items()}))
    return allsyms, decoded, lL, lD


def bitstream(allsyms, lL, lD):
    cL, cD = canonical(lL), canonical(lD)
    bits = []
    for syms in allsyms:
        for t, s in syms:
            c, l = (cL if t == 'L' else cD)[key(s)]
            bits += [(c >> (l - 1 - i)) & 1 for i in range(l)]
    return bits


# ---------------- reference decoder ----------------
def decode(bits, nframes, lL, lD):
    def table(lengths):
        return {v: k for k, v in canonical(lengths).items()}
    tL, tD = table(lL), table(lD)
    pos = 0
    def sym(t):
        nonlocal pos
        c, l = 0, 0
        while (c, l) not in t: c = (c << 1) | bits[pos]; pos += 1; l += 1
        return t[(c, l)]
    def raw(n):
        nonlocal pos
        v = 0
        for _ in range(n): v = (v << 1) | bits[pos]; pos += 1
        return v
    prev = [[] for _ in range(W)]; frames = []
    for _ in range(nframes):
        out = []
        while len(out) < W:
            s = sym(tL)
            if s[0] == 'T': out += prev[len(out):len(out) + s[1]]; continue
            x = len(out)
            if s[0] == 'A': out += [out[x - 1]] * s[1]; continue
            ref = prev[x] if s[0] == 't' else out[x - 1]
            j, o = 0, []
            while True:
                e = sym(tD)
                if e[0] == 'end': break
                if e[0] == 'skip': j += 1
                elif e[0] == 'n': o.append((o[-1] + 1 if o else 0) + e[1])
                else: o.append(ref[j] + e[1]); j += 1
            out.append(o)
        frames.append(out); prev = out
    return frames, pos

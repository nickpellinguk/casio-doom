"""Gears as byte operations: each in-between frame is built byte by byte from the nearest key frame.

The screen is 8 byte rows x 96 columns (bit r of a byte = pixel row r). Key frames are stored for
the 11 views x 8 spin states. Every byte of an in-between frame comes from one of:
  fill   0 or 255
  copy   the key byte dx columns away (same byte row)
  pair   two vertically adjacent key bytes dx columns away, as 16 bits, shifted right s and cut to 8
         (sub-byte vertical movement)
  or/and two nearby key bytes combined
  lit    a stored byte
Bytes are taken in screen order (column by column, top to bottom), and a byte that can use the same
operation and parameters as the byte before it extends that run, so a frame is a short list of runs.
The output is checked against patterns.frame (the exact renderer), and runs, sizes and cycles are
tallied.
"""
import numpy as np
import model as M, tween as T, pwm as P, patterns as PT

H, W = M.H, M.W
R = H // 8
DX = range(-3, 4)
CYC_OP = 18                                   # cycles a plain instruction
# instructions: per run (read and dispatch the header), and per byte for each operation
RUN_INS = 6
BYTE_INS = {"fill": 1, "copy": 2, "pair": 7, "or": 5, "and": 5, "lit": 2}
C_LCD = PT.C_LCD


def to_bytes(img):
    b = np.zeros((R, W), np.int64)
    for r in range(8): b |= img[r::8, :].astype(np.int64) << r
    return b


def to_img(b):
    img = np.zeros((H, W), bool)
    for r in range(8): img[r::8, :] = (b >> r) & 1
    return img


def at(B, j, x):
    return int(B[j, x]) if 0 <= j < R and 0 <= x < W else 0


def candidates(K, j, x):
    """Every (op, params) that rebuilds the byte at (j, x) from key K, cheapest first."""
    out = []
    for dx in DX:
        out.append((("copy", dx), at(K, j, x + dx)))
    for dx in DX:
        for dj in (-1, 0):
            w = at(K, j + dj, x + dx) | at(K, j + dj + 1, x + dx) << 8
            for s in range(1, 8):
                out.append((("pair", dx, dj, s), (w >> s) & 255))
    return out


def encode(K, tgt):
    """The runs that rebuild tgt from K: a list of [token, count, extra bytes]."""
    runs = []
    prev = None
    for x in range(W):
        for j in range(R):
            t = int(tgt[j, x])
            if prev is not None and prev[0] != "lit" and evaluate(K, prev, j, x) == t:
                runs[-1][1] += 1; continue
            if t in (0, 255): tok = ("fill", t)
            else:
                tok = next((op for op, v in candidates(K, j, x) if v == t), None)
                if tok is None:
                    near = [(dx, at(K, j, x + dx)) for dx in DX]
                    tok = next((("or", a, b) for a, va in near for b, vb in near if a < b and va | vb == t), None) or \
                        next((("and", a, b) for a, va in near for b, vb in near if a < b and va & vb == t), None)
                if tok is None:
                    runs.append([("lit",), 1, [t]]); prev = ("lit",); continue
            runs.append([tok, 1, []]); prev = tok
    return runs


def evaluate(K, tok, j, x):
    op = tok[0]
    if op == "fill": return tok[1]
    if op == "copy": return at(K, j, x + tok[1])
    if op == "pair":
        _, dx, dj, s = tok
        return ((at(K, j + dj, x + dx) | at(K, j + dj + 1, x + dx) << 8) >> s) & 255
    if op == "or": return at(K, j, x + tok[1]) | at(K, j, x + tok[2])
    if op == "and": return at(K, j, x + tok[1]) & at(K, j, x + tok[2])


def decode(K, runs):
    out = np.zeros((R, W), np.int64)
    i = 0
    for tok, n, lits in runs:
        for k in range(n):
            x, j = divmod(i, R)
            out[j, x] = lits[k] if tok[0] == "lit" else evaluate(K, tok, j, x)
            i += 1
    return out


def size(runs):
    """Bytes: a header per run (op + length), plus its parameters, plus literals."""
    par = {"fill": 0, "copy": 1, "pair": 2, "or": 1, "and": 1, "lit": 0}
    return sum(1 + par[t[0]] + len(l) for t, n, l in runs)


def cycles(runs):
    return CYC_OP * sum(RUN_INS + BYTE_INS[t[0]] * n for t, n, _ in runs) + C_LCD


if __name__ == "__main__":
    keys = {}
    def key(k, q):
        if (k, q) not in keys: keys[k, q] = to_bytes(PT.frame(M.YAW0 + M.DYAW * k, q))
        return keys[k, q]
    frames, sizes, cyc, nruns, mix = [], [], [], [], {}
    for t, s in enumerate(T.demo_path()):
        q = t % PT.Q; k = int(round(s / T.SUB))
        tgt = to_bytes(PT.frame(M.YAW0 + M.DYAW * s / T.SUB, t))
        assert (tgt == to_bytes(PT.frame(M.YAW0 + M.DYAW * s / T.SUB, q))).all()   # spin repeats every Q steps
        K = key(k, q)
        runs = [[("copy", 0), R * W, []]] if s % T.SUB == 0 else encode(K, tgt)
        out = decode(K, runs)
        assert (out == tgt).all(), f"frame {t} differs"
        frames.append(to_img(out))
        if s % T.SUB:
            sizes.append(size(runs)); cyc.append(cycles(runs)); nruns.append(len(runs))
            for tk, n, _ in runs: mix[tk[0]] = mix.get(tk[0], 0) + n
    T.save_gif(frames, "gears-byteops.gif", ms=80)
    tot = sum(mix.values())
    print(f"{len(frames)} frames, all pixel-exact; {len(sizes)} in-between frames")
    print("bytes by operation: " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in sorted(mix.items(), key=lambda a: -a[1])))
    print(f"runs a frame: mean {np.mean(nruns):.0f}; encoded size: mean {np.mean(sizes):.0f}, max {max(sizes)} bytes")
    n_between = (T.NK - 1) * (T.SUB - 1) * PT.Q
    print(f"storage: {T.NK * PT.Q} raw keys {T.NK * PT.Q * R * W} bytes; {n_between} in-betweens ~{n_between * np.mean(sizes):.0f} bytes")
    cy = np.array(cyc)
    print(f"cycles an in-between frame: mean {cy.mean():.0f}, max {cy.max()} (~{910000 / cy.mean():.1f} fps)")

"""Gears as prediction families: one token per key-frame byte predicts every in-between near that key.

A token is a motion (vx, vy), in pixels per key step (7 degrees of turn). For an in-between at
fraction f of a key step away (f = -3/8 .. +4/8), the byte at (byte row j, column x) is the key's
pixels from (x - round(vx f), rows - round(vy f)): a copy or a two-byte shift, the same instructions
whatever f is. So one field of motion tokens per key and spin state covers all 7 in-betweens that key
owns, on both sides. Neighbouring bytes usually share a token, so the field is coded as runs. Bytes
the field gets wrong at some f are stored as exceptions for that frame.
Everything is checked against patterns.frame (the exact renderer).
"""
import numpy as np
import model as M, tween as T, patterns as PT
import byteops as B

H, W, R = B.H, B.W, B.R
VR = 8                                        # motion range, pixels per key step
VS = [(vx, vy) for vx in range(-VR, VR + 1) for vy in range(-VR, VR + 1)]
VS.sort(key=lambda v: abs(v[0]) + abs(v[1]))  # still first: ties go to the smallest motion


def shifted(img, dx, dy):
    out = np.zeros_like(img)
    ys = slice(max(0, dy), H + min(0, dy)); yd = slice(max(0, -dy), H + min(0, -dy))
    xs = slice(max(0, dx), W + min(0, dx)); xd = slice(max(0, -dx), W + min(0, -dx))
    out[ys, xs] = img[yd, xd]
    return out


def predict(key_img, v, f):
    return B.to_bytes(shifted(key_img, int(round(v[0] * f)), int(round(v[1] * f))))


def offsets(k):
    """The in-betweens key k owns, in eighths of a key step (the nearest key wins; ties go right)."""
    return [o for o in range(-3, 5) if o and 0 <= k * T.SUB + o <= (T.NK - 1) * T.SUB]


def target(k, o, q):
    return B.to_bytes(PT.frame(M.YAW0 + M.DYAW * (k + o / T.SUB), q))


def build(k, q):
    """The token field for key (k, q), its runs, and the exceptions per offset."""
    key_img = PT.frame(M.YAW0 + M.DYAW * k, q)
    offs = offsets(k)
    tg = {o: target(k, o, q) for o in offs}
    score = np.zeros((len(VS), R, W), int)
    for i, v in enumerate(VS):
        for o in offs: score[i] += predict(key_img, v, o / T.SUB) == tg[o]
    best = score.max(0)
    field = np.zeros((R, W), int); runs = 0; prev = None
    for x in range(W):                         # screen order; keep the previous token when it is as good
        for j in range(R):
            if prev is not None and score[prev, j, x] == best[j, x]: field[j, x] = prev; continue
            prev = int(np.argmax(score[:, j, x])); field[j, x] = prev; runs += 1
    exc = {}
    for o in offs:
        pred = np.zeros((R, W), np.int64)
        for i in np.unique(field):
            m = field == i; pred[m] = predict(key_img, VS[i], o / T.SUB)[m]
        bad = pred != tg[o]
        out = np.where(bad, tg[o], pred)
        assert (out == tg[o]).all()
        exc[o] = (int(bad.sum()), out)
    return field, runs, exc


if __name__ == "__main__":
    fields, nrun, nexc, nbytes = {}, [], [], 0
    for k in range(T.NK):
        for q in range(PT.Q):
            fields[k, q] = build(k, q)
            _, runs, exc = fields[k, q]
            nrun.append(runs); nexc += [n for n, _ in exc.values()]
    frames = []
    for t, s in enumerate(T.demo_path()):
        q = t % PT.Q; k = (s + 3) // T.SUB; o = s - k * T.SUB
        frames.append(B.to_img(B.to_bytes(PT.frame(M.YAW0 + M.DYAW * k, q))) if o == 0 else B.to_img(fields[k, q][2][o][1]))
        assert (frames[-1] == PT.frame(M.YAW0 + M.DYAW * s / T.SUB, t)).all()
    T.save_gif(frames, "gears-family.gif", ms=80)
    nr, ne = np.array(nrun), np.array(nexc)
    field_bytes = 2 * nr.sum()                 # a run: length byte + token byte (vx, vy packed)
    exc_bytes = 2 * ne.sum()                   # an exception: position skip byte + value
    print(f"{len(frames)} demo frames, all pixel-exact")
    print(f"token runs per key field: mean {nr.mean():.0f}, max {nr.max()}  ({len(nr)} fields: {field_bytes} bytes)")
    print(f"exceptions per in-between: mean {ne.mean():.1f}, max {ne.max()} of {R * W} bytes  ({len(ne)} frames: {exc_bytes} bytes)")
    print(f"total beyond the raw keys: {field_bytes + exc_bytes} bytes (byteops.py: ~169040)")
    # cycles: each byte is a two-byte shift at worst (7 instructions), plus run headers and exceptions
    cyc = B.CYC_OP * (7 * R * W + B.RUN_INS * nr.mean() + 4 * ne.mean()) + B.C_LCD
    print(f"cycles an in-between frame: ~{cyc:.0f} (~{910000 / cyc:.1f} fps)")

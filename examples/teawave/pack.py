"""Pack the scene for the native player, and a model of exactly what the player draws.

Pixels here are "dark = 1" (the LCD's sense). A column is natural: 8 bytes, byte j = rows 8j..8j+7,
row 8j in the top bit.

Waves: Wv.PER frames x 48 columns x 8 LCD bytes (left half). The player mirrors the right half,
and inverts every byte for the second half of the wave loop.

Teapot records: [xfirst, ncols], then per column either $FF (nothing) or [ytop, ybot, the natural
bytes of bands ytop>>3 .. ybot>>3 holding rows ytop..ybot]. The column's rows ytop..ybot replace
the waves (with any water inside baked in: each record always plays over the same wave frame).

Shown frames: (wave frame, inverted, teapot record, k, cut table). k shifts the record down k rows;
a cut table has a byte per record column: $FF none, $FE hide the column, else row c: the column is
kept down to row c - 1, row c is dark, rows c+1, c+2 light (the outline and halo at the waterline).
The turn's frames use their own records with k = 0 and no cuts; the rise and sink use the first
turn frame's record (the teapot at yaw 0) with a shift and cuts.
"""
import numpy as np
import scene as S
import waves as Wv
import layers as Ly

M = S.M
W, H = 96, 64
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]


def lcd_col(c):
    """64 dark bits -> 8 LCD bytes."""
    return bytes(sum(BIT[r] for r in range(8) if c[8 * b + r]) for b in range(8))


def wave_frames():
    out = []
    for t in range(M.PER):
        d = 1 - Wv.frame_sym(t)
        out.append(b"".join(lcd_col(d[:, x]) for x in range(48)))
    return out


def record(f):
    """The teapot record of shown frame f (rows where the scene differs from the waves, spanned)."""
    full = 1 - S.frame(f); bg = 1 - Ly.wave_img(f)
    diff = full != bg
    xs = np.flatnonzero(diff.any(0)); x0, x1 = int(xs[0]), int(xs[-1])
    cols = []
    for x in range(x0, x1 + 1):
        ys = np.flatnonzero(diff[:, x])
        if not len(ys): cols.append(None); continue
        yt, yb = int(ys[0]), int(ys[-1])
        cols.append((yt, yb, full[:, x].copy()))
    return x0, cols


def rec_bytes(x0, cols):
    out = bytearray([x0, len(cols)])
    for c in cols:
        if c is None: out.append(0xFF); continue
        yt, yb, px = c
        out += bytes([yt, yb])
        for b in range(yt >> 3, (yb >> 3) + 1):
            out.append(sum(0x80 >> r for r in range(8) if px[8 * b + r] and yt <= 8 * b + r <= yb))
    return bytes(out)


def true_visible(f):
    """Rows of the real teapot (not its halo) visible in frame f, per column."""
    t = f % Wv.NF; _, _, ws = Wv.hit(t); tz, col, pid = M.teapot(f, t)
    return tz < ws


def shift_cut(f, base_x0, base_cols):
    """k and the cut table for a rise / sink frame, fitting the yaw-0 record to the real teapot."""
    # k: from the height difference, projected at the teapot's axis
    pos, right, up, fwd = M.cam()
    def ys(frame):
        dy, _ = M.teapot_pose(frame)
        dy += M.BASEY + M.wave(0, 0, frame % Wv.NF) * 0.7
        p = np.array([0.0, 1.5 * M.TEASCALE + dy, 0.0]) - pos
        return H / 2 - M.FOC * (p @ up) / (p @ fwd)
    k = max(0, int(round(ys(f) - ys(M.RISE))))          # the player only shifts down
    vis = true_visible(f)
    cuts = []
    for i, c in enumerate(base_cols):
        x = base_x0 + i
        if c is None: cuts.append(0xFF); continue
        yt, yb, _ = c
        rows = np.flatnonzero(vis[:, x])
        if yt + k > 63 or not len(rows): cuts.append(0xFE); continue
        cut = int(rows[-1]) + 1
        if cut > yb + k: cut = 0xFF if yb + k <= 63 else None
        if cut is None or cut == 0xFF:
            assert yb + k <= 63, (f, x)
            cuts.append(0xFF); continue
        cut = max(cut, yt + k)                              # the real teapot ends above the picture's top
        if cut > 61: cuts.append(0xFE); continue

        cuts.append(cut)
    return k, bytes(cuts)


def build():
    stored, idx = Ly.unique_frames()
    r, tf, n = M.RISE, M.TURNF, M.loop_frames()
    recs = {f: record(f) for f in range(r, r + tf)}
    base = recs[r]
    shown = []
    for f in range(n):
        wt = f % Wv.NF
        if r <= f < r + M.TURNS * tf:
            shown.append((wt % M.PER, wt >= M.PER, r + (f - r) % tf, 0, None))
        else:
            k, cuts = shift_cut(f, *base)
            shown.append((wt % M.PER, wt >= M.PER, r, k, cuts))
    return wave_frames(), {f: rec_bytes(*recs[f]) for f in recs}, recs, shown


def draw(waves, recs, s):
    """The player's frame, from the packed data: light = 1, as the scene's images."""
    wt, inv, rf, k, cuts = s
    img = np.zeros((H, W), np.uint8)                       # dark = 1 here
    wb = waves[wt]
    for x in range(48):
        for b in range(8):
            v = wb[8 * x + b] ^ (0xFF if inv else 0)
            for rr in range(8):
                d = 1 if v & BIT[rr] else 0
                img[8 * b + rr, x] = d; img[8 * b + rr, 95 - x] = d
    x0, cols = recs[rf]
    for i, c in enumerate(cols):
        if c is None: continue
        cut = cuts[i] if cuts else 0xFF
        if cut == 0xFE: continue
        yt, yb, px = c
        for y in range(yt, yb + 1):
            yy = y + k
            if yy > 63 or (cut != 0xFF and yy >= cut): continue
            img[yy, x0 + i] = px[y]
        if cut != 0xFF:
            img[cut, x0 + i] = 1
            for yy in (cut + 1, cut + 2):
                if yy <= 63: img[yy, x0 + i] = 0
    return 1 - img


if __name__ == "__main__":
    import os
    from PIL import Image
    waves, rb, recs, shown = build()
    wsz = sum(map(len, waves)); tsz = sum(map(len, rb.values())); csz = sum(len(s[4]) for s in shown if s[4])
    print(f"waves {wsz} B, teapot records {tsz} B ({len(rb)} frames), cut tables {csz} B, frame table {8 * len(shown)} B")
    print(f"total data {wsz + tsz + csz + 8 * len(shown)} B")
    diffs = [int((draw(waves, recs, s) != S.frame(f)).sum()) for f, s in enumerate(shown)]
    print("pixels unlike the scene: turn frames", sum(diffs[M.RISE:M.RISE + M.TURNS * M.TURNF]),
          "; rise / sink frames: mean", round(np.mean(diffs[:M.RISE] + diffs[M.RISE + M.TURNS * M.TURNF:]), 1),
          "max", max(diffs[:M.RISE] + diffs[M.RISE + M.TURNS * M.TURNF:]))
    fs = [draw(waves, recs, s) for s in shown]
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(S.M.HERE, "packed.gif"), save_all=True, append_images=big[1:], duration=125, loop=0)

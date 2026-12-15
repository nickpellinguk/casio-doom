"""Shot 7's Rick as persistent 2D Gaussian splats (no hardware limits yet).

Each splat keeps its colour, opacity and shape (two scales) for the whole shot; only its position and rotation
change per frame. Splats are composited front to back (fixed order) over the static backdrop and fitted with
Adam to the target pictures (Rick over the backdrop, in RGB), plus a small penalty on frame-to-frame motion
so the tracks stay smooth (that is what should make it compressible).

Usage: python3 c128splat.py [splats=600] [steps=2000]
Writes out/c128/splat7-{N}.png (target | splats | splats snapped to the palette) and splat7-{N}.gif, and
prints error and parameter counts."""
import os, sys, time
import numpy as np, cv2
import jax, jax.numpy as jnp, optax
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

SHOT = 7
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
RICK_PAL = [0, 1, 8, 9, 10, 11, 12, 15]


def render(prm, t, H, W, scale):
    """Frames t (array of indices) -> (len(t), H, W, 3) in [0,1], plus coverage alpha."""
    pos = prm["pos"][t] * scale                                   # (T, N, 2) x, y in full-res pixels
    rot = prm["rot"][t]                                           # (T, N)
    s = jnp.exp(prm["logs"]) * scale                              # (N, 2)
    col = jax.nn.sigmoid(prm["col"]); op = jax.nn.sigmoid(prm["op"])
    yy, xx = jnp.mgrid[0:H, 0:W]; px = jnp.stack([xx, yy], -1).reshape(-1, 2) + 0.5   # (P, 2)
    def one(p, r):
        d = px[None] - p[:, None]                                 # (N, P, 2)
        c, si = jnp.cos(r)[:, None], jnp.sin(r)[:, None]
        u = d[..., 0] * c + d[..., 1] * si; v = -d[..., 0] * si + d[..., 1] * c
        g = jnp.exp(-0.5 * ((u / s[:, 0:1]) ** 2 + (v / s[:, 1:2]) ** 2))
        a = jnp.clip(op[:, None] * g, 0, 0.995)                   # (N, P)
        T = jnp.cumprod(jnp.concatenate([jnp.ones((1, a.shape[1])), 1 - a[:-1]], 0), 0)
        w = a * T
        return (w[..., None] * col[:, None]).sum(0), w.sum(0)     # (P, 3), (P,)
    rgb, al = jax.vmap(one)(pos, rot)
    return rgb.reshape(-1, H, W, 3), al.reshape(-1, H, W)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    frames, cls, bg, hb = P.prepare(SHOT)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    wants = [P.target(i, c, hb) for i, c in zip(frames, cls)]
    T = len(wants)
    # fit at half resolution (100x160): backdrop as its average colour per pixel there
    def half(a): return cv2.resize(a.astype(np.float32), (160, 100), interpolation=cv2.INTER_AREA)
    bgr = half(M.PAL[under] / 255.0)
    tgt = np.stack([half(M.PAL[np.where(w >= 0, w, under)] / 255.0) for w in wants])
    fig = np.stack([half((w >= 0).astype(float)) for w in wants])
    weight = 1.0 + 3.0 * (cv2.dilate(fig.max(0), np.ones((5, 5))) > 0)   # his area counts more
    # init: centres sampled from Rick in the middle frame, moved per frame with his centre of mass
    rng = np.random.default_rng(0)
    mid = T // 2; ys, xs = np.nonzero(fig[mid] > 0.5)
    k = rng.choice(len(ys), N, replace=False)
    p0 = np.stack([xs[k], ys[k]], -1).astype(np.float32) + 0.5
    cen = np.array([np.argwhere(f > 0.5).mean(0)[::-1] for f in fig])
    pos = np.stack([p0 + (cen[t] - cen[mid]) for t in range(T)]).astype(np.float32)
    col0 = tgt[mid][ys[k], xs[k]].clip(0.02, 0.98)
    prm = dict(pos=jnp.array(pos), rot=jnp.zeros((T, N)), logs=jnp.full((N, 2), np.log(2.0)),
               col=jnp.array(np.log(col0 / (1 - col0))), op=jnp.full((N,), 1.5))
    tg, bgj, wj = jnp.array(tgt), jnp.array(bgr), jnp.array(weight)
    LAM = 0.02

    def loss(prm, t):
        rgb, al = render(prm, t, 100, 160, 1.0)
        out = rgb + (1 - al[..., None]) * bgj
        e = (((out - tg[t]) ** 2).sum(-1) * wj).mean()
        mv = ((prm["pos"][1:] - prm["pos"][:-1]) ** 2).sum(-1).mean() + ((prm["rot"][1:] - prm["rot"][:-1]) ** 2).mean()
        return e + LAM * mv * 1e-2

    sched = optax.cosine_decay_schedule(0.05, steps)
    opt = optax.adam(sched); st = opt.init(prm)

    @jax.jit
    def step(prm, st, t):
        l, g = jax.value_and_grad(loss)(prm, t)
        g["pos"] = g["pos"] * 20.0                                # positions move in pixels
        u, st = opt.update(g, st, prm)
        return optax.apply_updates(prm, u), st, l

    t0 = time.time()
    for it in range(steps):
        t = jnp.array(rng.choice(T, 3, replace=False))
        prm, st, l = step(prm, st, t)
        if it % 250 == 0 or it == steps - 1:
            print(f"step {it:5d} loss {float(l):.5f}  {time.time() - t0:.0f}s", flush=True)

    # full-resolution render, frame by frame
    bgf = M.PAL[under] / 255.0; outs = []
    for t in range(T):
        rgb, al = render(prm, jnp.array([t]), 200, 320, 2.0)
        outs.append(np.array(rgb[0] + (1 - al[0][..., None]) * bgf))
    outs = np.stack(outs).clip(0, 1)
    lab = cv2.cvtColor((outs.reshape(-1, 320, 3) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(T, 200, 320, 3).astype(float)
    snap = np.array(RICK_PAL)[((lab[..., None, :] - LAB[RICK_PAL]) ** 2).sum(-1).argmin(-1)]
    snap = np.where(np.stack([w >= 0 for w in wants]) | (np.abs(outs - bgf).sum(-1) > 0.15), snap, under[None])
    des, desn = [], []
    for t, w in enumerate(wants):
        f = w >= 0; ref = LAB[np.where(f, w, under)]
        des.append(np.linalg.norm(lab[t] - ref, axis=-1)[f].mean())
        desn.append(np.linalg.norm(LAB[snap[t]] - ref, axis=-1)[f].mean())
    pos = np.array(prm["pos"]); mv = np.abs(np.diff(pos, axis=0))
    print(f"\n{N} splats, {T} frames | dE Rick: smooth {np.mean(des):.2f}, snapped to palette {np.mean(desn):.2f}")
    print(f"per splat for the shot: 6 numbers (colour 3, opacity, 2 scales); per frame: 3 (x, y, rotation)")
    print(f"motion per frame: median {np.median(mv):.2f} px, 90% under {np.percentile(mv, 90):.2f} px, "
          f"moved > 0.5 px: {(mv.max(-1) > 0.5).mean() * 100:.0f}% of splats")
    pick = [1, 7, 13, 19, 25]
    ref = np.hstack([M.PAL[np.where(wants[j] >= 0, wants[j], under)] for j in pick])
    a = np.hstack([outs[j] * 255 for j in pick]); b = np.hstack([M.PAL[snap[j]] for j in pick])
    sheet = np.vstack([ref, a, b]).astype(np.uint8)[..., ::-1]
    cv2.imwrite(os.path.join(M.OUT, f"splat{SHOT}-{N}.png"), cv2.resize(sheet, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
    ims = [Image.fromarray(np.hstack([outs[t] * 255, M.PAL[snap[t]]]).astype(np.uint8)).resize((1280, 400), Image.NEAREST) for t in range(T)]
    ims[0].save(os.path.join(M.OUT, f"splat{SHOT}-{N}.gif"), save_all=True, append_images=ims[1:], duration=80, loop=0)
    np.savez(os.path.join(M.OUT, f"splat{SHOT}-{N}.npz"), **{k: np.array(v) for k, v in prm.items()})


if __name__ == "__main__":
    main()

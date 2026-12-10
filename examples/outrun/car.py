"""The stunt overlay: a low-poly car, chase-camera view, over the road loop.

Car frame n is composited over background frame n % 4 and stored as its XOR delta from that frame,
so playback is: show background frame n % 4, flip the delta's pixels. The car is filled white with
a black outline (wheels and windows black), so it reads on the black road and the busy palms.

Choreography (all in world units, the camera's frame: x right, y up, z forward; the road is static
in this frame and the background loop supplies the motion):
  cruise, weaving a little; a ramp slides in from the distance; the car hits it, launches, barrel
  rolls a full turn while it rises and falls, lands on its roof and skids away, spinning, into the
  distance, until it is a speck.
"""
import math
import numpy as np
import road as R

W, H = 96, 64


def box(x0, x1, y0, y1, z0, z1, kind):
    v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    # faces as vertex index quads, outward normals
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, [(q, kind) for q in f]


def car_mesh():
    """Vertices (x, y, z), faces (index list, kind). Origin at the middle of the car on the ground.
    kinds: 'b' body (white), 'w' window (black), 'k' wheel/tyre (black)."""
    V, F = [], []
    def add(v, f):
        o = len(V); V.extend(v); F.extend([([o + i for i in q], k) for q, k in f])
    # body: a wedge, low at the nose (z+), up at the tail
    L, Wd = 0.8, 0.45
    v = [(-Wd, 0.1, -L), (Wd, 0.1, -L), (Wd, 0.46, -L), (-Wd, 0.46, -L),        # tail
         (-Wd, 0.1, L), (Wd, 0.1, L), (Wd, 0.3, L), (-Wd, 0.3, L)]           # nose
    f = [((0, 1, 2, 3), 'b'), ((5, 4, 7, 6), 'b'), ((3, 2, 6, 7), 'b'), ((1, 0, 4, 5), 'k'),
         ((0, 3, 7, 4), 'b'), ((2, 1, 5, 6), 'b')]
    add(v, f)
    # tail lights: two black bars on the tail
    for x0, x1 in ((-0.4, -0.18), (0.18, 0.4)):
        add([(x0, 0.32, -L - 0.01), (x1, 0.32, -L - 0.01), (x1, 0.4, -L - 0.01), (x0, 0.4, -L - 0.01)], [((0, 1, 2, 3), 'k')])
    # cabin: black glass all round, a white roof
    c = [(-0.38, 0.46, -0.45), (0.38, 0.46, -0.45), (0.28, 0.8, -0.25), (-0.28, 0.8, -0.25),
         (-0.38, 0.4, 0.35), (0.38, 0.4, 0.35), (0.28, 0.8, 0.05), (-0.28, 0.8, 0.05)]
    cf = [((0, 1, 2, 3), 'w'), ((5, 4, 7, 6), 'w'), ((3, 2, 6, 7), 'b'), ((0, 3, 7, 4), 'w'),
          ((2, 1, 5, 6), 'w'), ((1, 0, 4, 5), 'k')]
    add(c, cf)
    for sx in (-0.45, 0.45):
        for sz in (-0.5, 0.5):
            x0, x1 = (sx - 0.1, sx + 0.04) if sx < 0 else (sx - 0.04, sx + 0.1)
            add(*box(x0, x1, 0.0, 0.3, sz - 0.17, sz + 0.17, 'k'))
    return np.array(V, float), F


MESH = car_mesh()


def rot(roll=0.0, yaw=0.0, pitch=0.0):
    cr, sr = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Ry @ Rx @ Rz


def project(p):
    x, y, z = p[..., 0], p[..., 1] - R.CAM, p[..., 2]
    return np.stack([W/2 + R.FOCAL*x/z, R.HORIZON - R.FOCAL*y/z], -1)


def fill_poly(img, pts, val):
    """Even-odd scanline fill of a convex/concave polygon (pixel centres)."""
    ys = pts[:, 1]
    for y in range(max(0, int(math.floor(ys.min()))), min(H, int(math.ceil(ys.max())) + 1)):
        yc = y + 0.5; xs = []
        n = len(pts)
        for i in range(n):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
            if (y0 <= yc) != (y1 <= yc): xs.append(x0 + (yc - y0)*(x1 - x0)/(y1 - y0))
        xs.sort()
        for a, b in zip(xs[::2], xs[1::2]):
            l, r = max(0, int(math.ceil(a - 0.5))), min(W - 1, int(math.ceil(b - 0.5)) - 1)
            if r >= l: img[y, l:r + 1] = val


def line(img, a, b, val=1):
    (x0, y0), (x1, y1) = a, b
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    for t in np.linspace(0, 1, n + 1):
        x, y = int(math.floor(x0 + (x1 - x0)*t)), int(math.floor(y0 + (y1 - y0)*t))
        if 0 <= x < W and 0 <= y < H: img[y, x] = val


def draw_solid(img, V, F, pos, Rm):
    P = V @ Rm.T + pos
    if (P[:, 2] < 0.4).any(): return
    S = project(P)
    order = []
    for idx, kind in F:
        q = P[idx]; n = np.cross(q[1] - q[0], q[2] - q[0])
        pass
        order.append((q[:, 2].mean(), idx, kind))
    for _, idx, kind in sorted(order, key=lambda t: -t[0]):
        pts = S[idx]
        fill_poly(img, pts, 0 if kind == 'b' else 1)
        for i in range(len(idx)): line(img, pts[i], pts[(i + 1) % len(idx)])


def ramp(img, z):
    """A wedge ramp on the road, its near edge at depth z: white top, black outline."""
    V = np.array([(-0.7, 0, z), (0.7, 0, z), (0.7, 0, z + 1.6), (-0.7, 0, z + 1.6),
                  (0.7, 0.5, z + 1.6), (-0.7, 0.5, z + 1.6)])
    F = [([0, 1, 4, 5], 'b'), ([1, 2, 4], 'b'), ([3, 0, 5], 'b')]
    draw_solid(img, V, F, np.zeros(3), np.eye(3))


# ---------------- the stunt path ----------------
Z0 = 2.8                      # the car's distance ahead of the camera while it cruises
CRUISE, APPROACH = 40, 10     # frames
SKID, STOP = 20, 6           # skid frames; frames for the road to stop
VREL = 0.0                    # the car keeps pace with the camera on the road


def states():
    """Per frame: dict(pos, roll, yaw, pitch, ramp z or None)."""
    out = []
    for n in range(CRUISE):
        out.append(dict(pos=(0.3*math.sin(n*0.3), 0, Z0), roll=0.025*math.cos(n*0.3), yaw=-0.06*math.cos(n*0.3), ramp=None))
    # the ramp slides in from far away (the road moves towards us at PZ/4 a frame)
    v = R.PZ/4
    rz = Z0 + v*APPROACH
    for n in range(APPROACH):
        rz -= v
        out.append(dict(pos=(0, 0, Z0), roll=0, yaw=0, pitch=-0.3 if rz < Z0 + 0.6 else 0, ramp=rz))
    # launch: the camera keeps going, the car's forward speed holds, a ballistic arc and a full roll
    N = 22
    for n in range(1, N + 1):
        t = n/N
        y = 0.5 + 2.6*t - 2.9*t*t            # up then down onto the roof
        z = Z0 + 1.2*t
        out.append(dict(pos=(0.25*t, max(y, 0.5*(1 - t)), z), roll=-2*math.pi*t*0.5 - math.pi*0.5*t, yaw=0.15*t,
                        pitch=-0.25*math.sin(math.pi*t), ramp=None))
    # on its roof, skidding: the camera brakes hard (the road's scroll eases to a stop) while the car
    # slides on, slowing more gently, so it draws away and comes to rest further down the road
    last = out[-1]; z = last["pos"][2]; x = last["pos"][0]; yaw = last["yaw"]
    for n in range(1, SKID + 1):
        cam, car = max(0.0, 1 - n/STOP), 0.88**n
        z += (car - cam)*R.PZ/4; x += 0.03*car; yaw += 0.25*car
        out.append(dict(pos=(x, 0.42, z), roll=math.pi, yaw=yaw, pitch=0, ramp=None, cam=cam))
    return out


def car_frame(s):
    img = np.zeros((H, W), int) - 1                      # -1 = transparent
    if s.get("ramp") is not None and s["ramp"] > Z0 - 1.0: ramp(img, s["ramp"])
    V, F = MESH
    p = np.array(s["pos"], float)
    Rm = rot(s.get("roll", 0), s.get("yaw", 0), s.get("pitch", 0))
    # the car turns about its own centre: lift the mesh so the roll is round its middle
    c = np.array([0, 0.3, 0])
    draw_solid(img, V - c, F, p + Rm @ c, Rm)
    m = img >= 0                                          # a white halo round the silhouette
    d = m.copy()
    d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
    img[d & ~m] = 0
    return img


TITLE = 34                    # frames the title stays up, over the cruise


def title_layer():
    """GRAND THEFT CASIO in the sky: black blocky letters (the 3x5 font scaled up), a white halo."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "space"))
    from station import FONT
    img = np.zeros((H, W), int) - 1
    def word(s, k, y, ink=1):
        w = (4*len(s) - 1)*k; x0 = (W - w)//2
        for i, ch in enumerate(s):
            g = FONT[ch]
            for r in range(5):
                for c in range(3):
                    if g[3*r + c] == "1": img[y + k*r:y + k*r + k, x0 + k*(4*i + c):x0 + k*(4*i + c) + k] = ink
    word("GRAND THEFT", 2, 2)
    m = img >= 0
    d = m.copy()
    d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
    img[d & ~m] = 0
    img[13:32] = 1                                        # CASIO: white on a black plate
    word("CASIO", 3, 15, ink=0)
    return img


def phases(S, extra=0):
    """Background frame per stunt frame (+ extra frames held at the end): a quarter period a frame
    at the camera's speed, easing to a stop as it brakes after the landing."""
    out, ph = [], 0.0
    for s in S:
        out.append(int(ph) % 4); ph += s.get("cam", 1.0)
    return out + [out[-1]]*extra


def composite(f, layer, bgs):
    bg = np.array(bgs[f])
    return np.where(layer >= 0, layer, bg)


if __name__ == "__main__":
    import sys
    from PIL import Image
    bgs = [R.frame(f) for f in range(4)]
    S = states()
    fr = []; nd = []
    for n, (s, f) in enumerate(zip(S, phases(S))):
        c = composite(f, car_frame(s), bgs)
        d = c ^ np.array(bgs[f])
        fr.append(c); nd.append(int(d.sum()))
        # transitions in the delta's columns: a rough cost
    print(len(fr), "frames; delta pixels max", max(nd))
    out = sys.argv[1] if len(sys.argv) > 1 else "stunt-model.gif"
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in fr]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=[120]*(len(ims) - 1) + [1500], loop=0)
    cols = 8; rows = (len(ims) + cols - 1)//cols
    sheet = Image.new("L", (cols*100, rows*68), 128)
    for i, f in enumerate(fr): sheet.paste(Image.fromarray(np.where(f, 40, 200).astype(np.uint8)), ((i % cols)*100, (i//cols)*68))
    sheet.resize((cols*200, rows*136), Image.NEAREST).save(out.replace(".gif", ".png"))

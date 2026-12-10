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


def clip_near(q, zn=0.5):
    """Clip a 3D polygon to z >= zn (Sutherland-Hodgman)."""
    out = []
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        if a[2] >= zn: out.append(a)
        if (a[2] >= zn) != (b[2] >= zn):
            t = (zn - a[2])/(b[2] - a[2]); out.append(a + (b - a)*t)
    return np.array(out)


def ramp(img, z):
    """A wedge ramp on the road, its near edge at depth z: black like the road, white edges, so it
    reads but costs only its outline. Clipped at the camera, so it can slide under us."""
    V = np.array([(-0.7, 0, z), (0.7, 0, z), (0.7, 0, z + 1.6), (-0.7, 0, z + 1.6),
                  (0.7, 0.5, z + 1.6), (-0.7, 0.5, z + 1.6)])
    for idx in ([1, 2, 4], [3, 0, 5], [0, 1, 4, 5]):              # sides, then the slope in front
        q = clip_near(V[idx])
        if len(q) < 3: continue
        S = project(q)
        fill_poly(img, S, 1)
        for i in range(len(S)): line(img, S[i], S[(i + 1) % len(S)], 0)


# ---------------- the stunt path ----------------
Z0 = 2.8                      # the car's distance ahead of the camera while it cruises
CRUISE, APPROACH = 30, 10     # frames
SKID, STOP = 20, 6           # skid frames; frames for the road to stop
VREL = 0.0                    # the car keeps pace with the camera on the road


def states():
    """Per frame: dict(pos, roll, yaw, pitch, ramp z or None)."""
    out = []
    for n in range(CRUISE):
        out.append(dict(pos=(0.3*math.sin(n*0.3), 0, Z0), roll=0.025*math.cos(n*0.3), yaw=-0.06*math.cos(n*0.3), ramp=None))
    # the hit: a rival car comes up ahead, an RPG streaks into it, it blows up and tumbles back over us
    for n, e in enumerate(attack()):
        k = CRUISE + n
        x = 0.3*math.sin(CRUISE*0.3) + (-0.35 - 0.3*math.sin(CRUISE*0.3))*min(1, n/6)
        out.append(dict(pos=(x, 0, Z0), roll=0, yaw=0, ramp=None, **e))
    # the helicopter: it roars in over us, pulls ahead, takes an RPG and spins down onto the road
    for e in heli_attack():
        out.append(dict(pos=(-0.35, 0, Z0), roll=0, yaw=0, ramp=None, **e))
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
                        pitch=-0.25*math.sin(math.pi*t), ramp=rz - R.PZ/4*n))
    # on its roof, skidding: the camera brakes hard (the road's scroll eases to a stop) while the car
    # slides on, slowing more gently, so it draws away and comes to rest further down the road
    last = out[-1]; z = last["pos"][2]; x = last["pos"][0]; yaw = last["yaw"]
    for n in range(1, SKID + 1):
        cam, car = max(0.0, 1 - n/STOP), 0.88**n
        z += (car - cam)*R.PZ/4; x += 0.03*car; yaw += 0.25*car
        out.append(dict(pos=(x, 0.42, z), roll=math.pi, yaw=yaw, pitch=0, ramp=None, cam=cam))
    return out


# the rival: the same car in negative (black body, white glass and tyres)
ENEMY = (MESH[0], [(q, {'b': 'k', 'w': 'b', 'k': 'b'}[k]) for q, k in MESH[1]])
EZ0, EX = 6.5, 1.0              # where the rival is hit; its lane
APPROACH_E, ROCKET, BOOM, TUMBLE = 12, 6, 4, 14


def attack():
    """Per frame of the hit: the rival (pos, pitch), the rocket (pos), the blast (pos, radius)."""
    out = []
    for n in range(APPROACH_E):                          # the rival draws in from the distance
        t = (n + 1)/APPROACH_E
        out.append(dict(enemy=((EX, 0, 16 - (16 - EZ0)*t), 0.0)))
    r0 = np.array([-0.35, 0.85, Z0])                       # launched from our roof
    for n in range(ROCKET):
        t = (n + 1)/ROCKET
        p = r0 + (np.array([EX, 0.35, EZ0 - 0.9]) - r0)*t
        out.append(dict(enemy=((EX, 0, EZ0), 0.0), rocket=tuple(p), trail=[tuple(r0 + (p - r0)*f) for f in (0.35, 0.65)]))
    for n in range(BOOM):                                # the blast; the rival starts to lift
        out.append(dict(enemy=((EX, 0.15*n, EZ0 - 0.2*n), -0.25*n), boom=((EX, 0.5, EZ0 - 0.9), (0.8, 1.4, 1.8, 1.3)[n])))
    y0, z0 = 0.45, EZ0 - 0.6
    for n in range(1, TUMBLE + 1):                       # thrown back at us, end over end, over our car
        t = n/TUMBLE
        z = z0 - (z0 - 0.2)*t
        y = y0 + 2.2*t - 0.5*t*t
        out.append(dict(enemy=((EX - 1.3*t, y, z), -1.0 - 2.4*math.pi*t)))
    return out


def heli_mesh():
    """A helicopter, nose along +z: black cabin with a white windscreen, tail boom and fin, skids."""
    V, F = [], []
    def add(v, f):
        o = len(V); V.extend(v); F.extend([([o + i for i in q], k) for q, k in f])
    v, f = box(-0.35, 0.35, 0.3, 0.9, -0.5, 0.6, 'k')
    f = [(q, 'b' if q == (1, 5, 7, 3) else k) for q, k in f]       # the +z face: windscreen
    add(v, f)
    add(*box(-0.07, 0.07, 0.6, 0.74, -1.7, -0.5, 'k'))            # tail boom
    add(*box(-0.03, 0.03, 0.6, 1.1, -1.75, -1.55, 'k'))           # fin
    for sx in (-0.32, 0.32):
        add(*box(sx - 0.04, sx + 0.04, 0.02, 0.09, -0.55, 0.7, 'k'))   # skids
    return np.array(V, float), F


HELI = heli_mesh()
HFLY, HROCKET, HBOOM, HFALL = 14, 7, 4, 14


def heli_attack():
    out = []
    a = 0.0
    for n in range(HFLY):                                # in from behind, overhead, out ahead to the right
        t = (n + 1)/HFLY; a += 1.1
        out.append(dict(heli=((-0.3 + 1.5*t, 2.6 - 0.5*t, 0.6 + 6.4*t**0.8), 0.15*t, a, -0.25*(1 - t))))
    hp = np.array([1.2, 2.1, 7.0])
    r0 = np.array([-0.35, 0.85, Z0])
    for n in range(HROCKET):                             # it hovers; the rocket climbs to it
        t = (n + 1)/HROCKET; a += 1.1
        p = r0 + (hp + np.array([0, 0.3, -0.7]) - r0)*t
        out.append(dict(heli=(tuple(hp), 0.15, a, 0.0), rocket=tuple(p), trail=[tuple(r0 + (p - r0)*f) for f in (0.35, 0.65)]))
    for n in range(HBOOM):
        a += 0.9
        out.append(dict(heli=(tuple(hp + np.array([0, -0.1*n, 0])), 0.15 + 0.4*n, a, 0.1*n), boom=((hp[0], hp[1] + 0.4, hp[2] - 0.9), (0.9, 1.5, 1.9, 1.4)[n])))
    y, z, yaw = hp[1] - 0.4, hp[2], 1.75
    for n in range(1, HFALL + 1):                        # spins down, hits the road, the wreck slides past
        yaw += 0.6; y = max(0.0, y - 0.05*n); z -= R.PZ/4*0.3; x = hp[0] + 2.2*(n/HFALL)**2
        e = dict(heli=((x, y, z), yaw, None, 0.3))
        if y == 0.0 and "hit" not in out[-1]: e["boom"] = ((x, 0.5, z - 0.6), 1.0); e["hit"] = True
        elif "hit" in out[-1]: e["hit"] = True
        out.append(e)
    return out


def draw_heli(img, p, yaw, rotor, roll):
    p = np.array(p, float)
    Rm = rot(roll, yaw, 0)
    draw_solid(img, HELI[0], HELI[1], p, Rm)
    if rotor is not None:                                # two blades, a thin black bar each
        hub = p + Rm @ np.array([0, 1.0, 0])
        for k in range(2):
            a = rotor + k*math.pi/2
            d = Rm @ np.array([math.cos(a), 0, math.sin(a)])*1.3
            P = np.array([hub - d, hub + d])
            if (P[:, 2] > 0.4).all():
                S = project(P)
                for o in (0, 1): line(img, S[0] + (0, o), S[1] + (0, o))


def blast(img, p, r):
    """A star burst at p, radius r (world units): white with a black outline and a black core."""
    pts = []
    for k in range(16):
        a = 2*math.pi*k/16; rr = r if k % 2 == 0 else r*0.5
        pts.append((p[0] + rr*math.cos(a), p[1] + rr*math.sin(a), p[2]))
    S = project(np.array(pts))
    fill_poly(img, S, 0)
    for i in range(16): line(img, S[i], S[(i + 1) % 16])
    c = project(np.array(p)); rc = R.FOCAL*r*0.25/p[2]
    fill_poly(img, np.array([(c[0] + rc*math.cos(a), c[1] + rc*math.sin(a)) for a in np.linspace(0, 2*math.pi, 9)[:-1]]), 1)


def dot(img, p, size):
    c = project(np.array(p)); r = max(1, round(R.FOCAL*size/p[2]))
    x0, y0 = int(c[0]) - r//2, int(c[1]) - r//2
    img[max(0, y0 - 1):max(0, y0 + r + 1), max(0, x0 - 1):max(0, x0 + r + 1)] = 0
    img[max(0, y0):max(0, y0 + r), max(0, x0):max(0, x0 + r)] = 1


def car_frame(s):
    img = np.zeros((H, W), int) - 1                      # -1 = transparent
    if s.get("ramp") is not None and s["ramp"] + 1.6 > 0.5: ramp(img, s["ramp"])
    c = np.array([0, 0.3, 0])                            # cars turn about their middles
    items = []                                           # (depth, draw), drawn far to near
    p = np.array(s["pos"], float)
    Rm = rot(s.get("roll", 0), s.get("yaw", 0), s.get("pitch", 0))
    items.append((p[2], lambda: draw_solid(img, MESH[0] - c, MESH[1], p + Rm @ c, Rm)))
    if "enemy" in s:
        ep, epitch = np.array(s["enemy"][0], float), s["enemy"][1]
        Re = rot(0, math.pi*0.0, epitch)
        items.append((ep[2], lambda: draw_solid(img, ENEMY[0] - c, ENEMY[1], ep + Re @ c, Re)))
    if "heli" in s:
        hp = s["heli"]
        items.append((hp[0][2], lambda: draw_heli(img, *hp)))
    if "boom" in s: items.append((s["boom"][0][2] - 1, lambda: blast(img, s["boom"][0], s["boom"][1])))
    if "rocket" in s:
        for q in s["trail"]: items.append((q[2], lambda q=q: dot(img, q, 0.08)))
        items.append((s["rocket"][2], lambda: dot(img, s["rocket"], 0.13)))
    for _, f in sorted(items, key=lambda t: -t[0]): f()
    m = img >= 0                                          # a white halo round the silhouette
    d = m.copy()
    d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
    img[d & ~m] = 0
    return img


TITLE = 28                    # frames the title stays up, over the cruise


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

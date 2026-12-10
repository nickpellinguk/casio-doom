"""The Casiopunk drive: per frame, what's on screen, in the pieces the native player builds it from.

  bg      background frame (city.py, 4-frame loop)
  pan     the 96-column window into the 128-column city (-16..16): the camera's heading
  camx    the camera's sideways offset in the street (only the gags see it)
  pose    the wheel: 0 left, 1 centre, 2 right;   sway: the cockpit's offset (-2..2)
  layer   the gags, in screen coordinates for this window (-1 transparent, 0 white, 1 black)
  tear    per band, an extra column offset for the glitch (city and cockpit both)
  title   True: CASIOPUNK 2077 laid over the top (the opening)

The gags move toward the camera at the road's speed, PZ/4 a frame: a CASIO hologram we drive
through, a bridge we pass under, and a car that falls out of the sky into our lane, which we swerve
round. It opens on the title, which the glitch tears away, and ends on another tear.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "outrun"), os.path.join(HERE, os.pardir, "space")]
import city as C
import car as OC
from station import FONT
FONT = dict(FONT, V="101101101101010", M="101111111101101", **{"'": "010010000000000", "!": "010010010000010"})

W, H = 96, 64
V = C.PZ/4                                    # road speed, units a frame

# timeline (frames)
OPEN = 28                                     # title, then torn away
HOLO_PASS, BRIDGE_PASS = OPEN + 28, OPEN + 46
BOARD = OPEN + 41                             # the billboard face reaches the camera's plane               # when each reaches the camera
DROP0, LAND, CAR_PASS = OPEN + 51, OPEN + 58, OPEN + 67            # the car: starts falling, lands, passes us
SWERVE = (OPEN + 55, OPEN + 75)                             # camx out and back
TEAR = [(OPEN - 8, OPEN), (OPEN + 80, OPEN + 88)]
HANG = OPEN + 80                              # from here the street stops: the picture hangs, torn
END = OPEN + 112


def project(p, pan, camx):
    p = np.asarray(p, float)
    x, y, z = p[..., 0] - camx, p[..., 1] - C.CAM, p[..., 2]
    return np.stack([W/2 - pan + C.FOCAL*x/z, C.HORIZON - C.FOCAL*y/z], -1)


def solid(img, Vt, F, pan, camx, edge=1):
    """Faces (index list, kind) of world-space vertices Vt, painter-sorted, clipped at the near plane."""
    order = sorted(((Vt[list(idx)][:, 2].mean(), list(idx), k) for idx, k in F), key=lambda t: -t[0])
    for _, idx, k in order:
        q = OC.clip_near(Vt[idx], 0.4)
        if len(q) < 3: continue
        S = project(q, pan, camx)
        if np.abs(S).max() > 4000: continue
        OC.fill_poly(img, S, 0 if k == 'b' else 1)
        for i in range(len(S)): OC.line(img, S[i], S[(i + 1) % len(S)], 0 if k != 'b' else edge)


def hologram(img, z, pan, camx, n):
    """CASIO in big block letters on a gantry-sized plane across the street at depth z: scan-line
    stripes inside a black outline, so they read against the lit windows. As we pass through it, the
    screen goes to stripes for a moment."""
    if z < 0.1: return
    if z < 0.9:                                # inside it: the whole view in scan lines
        img[:] = 1; img[(np.arange(H) % 2 == n % 2)] = 0; return
    s = "CASIO"; k = 0.4                       # world size of a font pixel
    w = (4*len(s) - 1)*k; x0, y0 = -w/2, 2.2
    ys, xs = np.mgrid[0:H, 0:W]
    X = (xs + 0.5 - (W/2 - pan))*z/C.FOCAL + camx
    Y = C.CAM - (ys + 0.5 - C.HORIZON)*z/C.FOCAL
    gx = np.floor((X - x0)/k).astype(int); gy = np.floor((y0 - Y)/k).astype(int)
    on = np.zeros((H, W), bool)
    ok = (gx >= 0) & (gx < 4*len(s) - 1) & (gy >= 0) & (gy < 5)
    for i, ch in enumerate(s):
        g = FONT[ch]
        for r in range(5):
            for c in range(3):
                if g[3*r + c] == "1": on |= ok & (gx == 4*i + c) & (gy == r)
    if not on.any(): return
    d = on.copy()
    for _ in range(2 if z < 8 else 1):         # black outline
        e = d.copy(); e[1:] |= d[:-1]; e[:-1] |= d[1:]; e[:, 1:] |= d[:, :-1]; e[:, :-1] |= d[:, 1:]; d = e
    img[d] = 1
    lit = on & ((ys % 2 == n % 2) | (z > 10))  # far off: solid; nearer: scan lines that crawl
    if n % 7 == 5: lit &= xs % 4 != 0          # a glitch now and then
    img[lit] = 0


TW, TH = 30, 36                                # the billboard's picture, in texels


def face(n):
    """The giant face on the billboard (1 black, 0 white): a portrait in white lines on black, eyes
    following the camera as we pass, a slow blink, and a wink as we go by."""
    t = np.ones((TH, TW), int)
    t[0, :] = t[-1, :] = 0; t[:, 0] = t[:, -1] = 0       # the screen's frame
    ys, xs = np.mgrid[0:TH, 0:TW] + 0.5
    cx, cy = TW/2, 19
    r = ((xs - cx)/11)**2 + ((ys - cy)/14)**2
    t[(r < 1) & (r > 0.78)] = 0                           # head
    hair = (ys < 12) & (r < 1.25) & (((xs*2 + ys) % 5) < 1.4)
    t[hair & (ys < cy)] = 0                               # hair, in strands
    z = BOARD - n                                         # frames to go: the eyes turn as we close
    look = int(np.clip(round(3 - z/3), 0, 3))             # pupils slide right (toward us)
    for side, ex in ((-1, cx - 5), (1, cx + 5)):
        shut = (n % 23 == 11) or (side == 1 and z <= 2)   # a blink; then a wink, right eye
        if shut: t[18, int(ex) - 3:int(ex) + 3] = 0; continue
        e = ((xs - ex)/3.6)**2 + ((ys - 18)/2.0)**2
        t[e < 1] = 0                                      # eye white
        t[(abs(xs - (ex - 1.5 + look)) < 1.2) & (abs(ys - 18) < 1.4)] = 1   # pupil
        t[14, int(ex) - 3:int(ex) + 3] = 0                # brow
    t[20:25, int(cx)] = 0; t[25, int(cx) - 1:int(cx) + 2] = 0             # nose
    m = 3 if z > 2 else 4                                 # mouth: a smile, wider for the wink
    for dx in range(-m, m + 1): t[29 - (1 if abs(dx) == m else 0), int(cx) + dx] = 0
    return t


def billboard(img, z, pan, camx, n):
    """A giant screen on the left-hand towers, facing down the street, at depth z."""
    if z < 0.6: return
    x0, x1, y0, y1 = -4.4, -0.8, -0.4, 3.9
    ys, xs = np.mgrid[0:H, 0:W]
    X = (xs + 0.5 - (W/2 - pan))*z/C.FOCAL + camx
    Y = C.CAM - (ys + 0.5 - C.HORIZON)*z/C.FOCAL
    on = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
    if not on.any(): return
    tx = np.clip(((X - x0)/(x1 - x0)*TW).astype(int), 0, TW - 1)
    ty = np.clip(((y1 - Y)/(y1 - y0)*TH).astype(int), 0, TH - 1)
    img[on] = face(n)[ty[on], tx[on]]


def bridge(img, z, pan, camx):
    """An overpass across the street at depth z: a black deck (white edges) with lights on its face."""
    if z + 1.4 < 0.4: return
    x0, x1, y0, y1, d = -C.HALF - 0.5, C.HALF + 0.5, 2.3, 3.0, 1.4
    Vb, Fb = OC.box(x0, x1, y0, y1, z, z + d, 'k')
    solid(img, np.array(Vb), Fb, pan, camx, edge=0)
    for i in range(9):                         # lights along the face
        lx = x0 + 0.4 + i*(x1 - x0 - 0.8)/8
        if z > 0.5:
            c = project((lx, (y0 + y1)/2, z), pan, camx)
            r = max(0, round(0.06*C.FOCAL/z))
            xi, yi = int(c[0]), int(c[1])
            img[max(0, yi - r):max(0, yi + r + 1), max(0, xi - r):max(0, xi + r + 1)] = 0


def falling_car(img, n, pan, camx):
    """A car out of the sky into our lane: falls tumbling, bounces once, lands on its roof."""
    if n < DROP0: return
    zl = (CAR_PASS - LAND)*V + 0.3             # where it lands, so it reaches us at CAR_PASS
    z = zl - (n - LAND)*V
    if z < 0.6: return
    if n < LAND:
        t = (n - DROP0)/(LAND - DROP0); y = 6.0*(1 - t*t); roll = 2.5*t; pitch = -1.2*t
    else:
        k = n - LAND
        y = max(0.0, 0.8*math.sin(math.pi*k/5)) if k < 5 else 0.0
        roll = 2.5 + min(k, 5)*(math.pi - 2.5)/5; pitch = -1.2 + min(k, 5)*1.2/5
    Rm = OC.rot(roll, 0.6 + 0.15*(n - DROP0), pitch)
    c = np.array([0, 0.3, 0])
    P = (OC.MESH[0] - c) @ Rm.T + np.array([0.0, y + 0.42, z]) + Rm @ c
    solid(img, P, OC.MESH[1], pan, camx)


def halo(img):
    m = img >= 0; d = m.copy()
    d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
    img[d & ~m] = 0


def frames():
    out = []
    rng = np.random.default_rng(7)
    held = [0]*8
    for n in range(END):
        # the swerve: camx eases out to the right and back; heading (pan) and wheel lead it
        a, b = SWERVE
        t = min(1, max(0, (n - a)/(b - a)))
        camx = 1.3*math.sin(math.pi*t)**2
        dx = 1.3*math.pi*math.sin(2*math.pi*t)/(b - a) if a <= n < b else 0.0    # d(camx)/dn
        pan = int(round(max(-16, min(16, 22*dx/V*0.7))))
        pose = 2 if dx > 0.05 else 0 if dx < -0.05 else 1
        sway = 0 if pose == 1 else (2 if pose == 2 else -2)
        if n < a: pan = int(round(3*math.sin(n*0.25))); sway = int(round(math.sin(n*0.25)))
        layer = np.full((H, W), -1, int)
        hologram(layer, (HOLO_PASS - n)*V, pan, camx, n)
        billboard(layer, (BOARD - n)*V, pan, camx, n)
        bridge(layer, (BRIDGE_PASS - n)*V, pan, camx)
        falling_car(layer, n, pan, camx)
        if (layer == 1).any(): halo(layer)
        tear = [0]*8
        if any(t0 <= n < t1 for t0, t1 in TEAR):
            tear = [int(v) for v in rng.integers(-12, 13, 8) * (rng.random(8) < 0.6)]
        elif n >= HANG:                        # hung: the last tear holds, a band twitching now and then
            tear = list(held)
            if n % 6 == 0: held[int(rng.integers(8))] = int(rng.integers(-12, 13))
            if n % 9 == 4: tear = [v + int(rng.integers(-3, 4)) for v in tear]
        if n == TEAR[1][1] - 1: held = list(tear)
        out.append(dict(bg=(n if n < HANG else HANG) % 4, pan=pan, camx=camx, pose=pose, sway=sway, layer=layer,
                        tear=tear, title=n < OPEN, hacked=n >= TEAR[1][1] + 2 and (n % 8 != 5)))
    if not _BG: preload()
    last = compose(out[-1])
    for img in melt(last): out.append(dict(out[-1], melt=img, hacked=False))
    return out


def title_layer():
    img = np.full((H, W), -1, int)
    def word(s, k, y, ink):
        w = (4*len(s) - 1)*k; x0 = (W - w)//2
        for i, ch in enumerate(s):
            g = FONT[ch]
            for r in range(5):
                for c in range(3):
                    if g[3*r + c] == "1": img[y + k*r:y + k*r + k, x0 + k*(4*i + c):x0 + k*(4*i + c) + k] = ink
    img[6:20] = 1; word("CASIOPUNK", 2, 8, 0)
    img[21:31] = 1; word("2077", 2, 22, 0)
    img[5] = 0; img[31] = 0
    return img


def hacked_layer():
    """The end card: YOU'VE BEEN / HACKED! in white on a black plate, rows 20-47."""
    img = np.full((H, W), -1, int)
    def word(t, k, y):
        w = (4*len(t) - 1)*k; x0 = (W - w)//2
        for i, ch in enumerate(t):
            g = FONT[ch]
            for r in range(5):
                for c in range(3):
                    if g[3*r + c] == "1": img[y + k*r:y + k*r + k, x0 + k*(4*i + c):x0 + k*(4*i + c) + k] = 0
    img[21:47] = 1; img[20] = 0; img[47] = 0
    word("YOU'VE BEEN", 2, 23); word("HACKED!", 2, 35)
    return img


MELT_W = 2                                     # columns melt in pairs


def melt(img):
    """The screen-melt wipe to black: each column pair slides down from its own random start,
    speeding up, until every column has gone. Returns the frames, ending all black."""
    rng = np.random.default_rng(2077)
    nc = W//MELT_W
    y = np.zeros(nc, int); y[0] = -int(rng.integers(0, 12))
    for c in range(1, nc): y[c] = int(np.clip(y[c - 1] + rng.integers(-2, 3), -11, 0))
    frames, steps = [], []
    while True:
        y = np.where(y < 0, y + 2, y + np.minimum(np.maximum(y, 1)//2 + 2, 9))   # Doom-ish: start late, accelerate
        f = np.ones((H, W), int)
        for c in range(nc):
            d = 4*(max(0, y[c])//4)               # in 4-row steps: half a byte, cheap on the calculator
            if d < H: f[d:, MELT_W*c:MELT_W*(c + 1)] = img[:H - d, MELT_W*c:MELT_W*(c + 1)]
        frames.append(f); steps.append([min(17, max(0, v)//4) for v in y])
        if (y >= H).all(): break
    melt.steps = steps + [steps[-1]]*3             # per frame, per column pair: how many 4-row steps down
    return frames + [frames[-1]]*3


def compose(s):
    """The screen for a frame state, as the native player will build it."""
    import cockpit as K
    if s.get("melt") is not None: return s["melt"]
    out = np.zeros((H, W), int)
    bg = C.frame(s["bg"]) if s["bg"] not in _BG else _BG[s["bg"]]
    for b in range(8):
        off = s["pan"] + s["tear"][b]
        rows = slice(8*b, 8*b + 8)
        col = np.clip(np.arange(W) + C.MARGIN + off, 0, C.WIDE - 1)
        band = bg[rows][:, col]
        band = np.where(s["layer"][rows] >= 0, s["layer"][rows], band)
        ck = K.LAYERS[s["pose"]][rows][:, np.clip(np.arange(W) + K.PAD - s["sway"] + s["tear"][b], 0, K.W - 1)]
        band = np.where(ck >= 0, ck, band)
        out[rows] = band
    if s["title"] or s.get("hacked"):
        t = title_layer() if s["title"] else hacked_layer()
        for b in range(8):                     # the tear rips the title too
            rows = slice(8*b, 8*b + 8)
            sh = 2*s["tear"][b] if s["title"] else 0             # the end card sits still on the torn picture
            tb = t[rows][:, np.clip(np.arange(W) - sh, 0, W - 1)]
            out[rows] = np.where(tb >= 0, tb, out[rows])
    return out


_BG = {}


def preload():
    for f in range(4): _BG[f] = C.frame(f)


if __name__ == "__main__":
    from PIL import Image
    preload()
    S = frames()
    imgs = [compose(s) for s in S]
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "scene-model.gif")
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in imgs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0)
    cols = 8; rows = (len(imgs) + cols - 1)//cols
    sheet = Image.new("L", (cols*100, rows*68), 128)
    for i, f in enumerate(imgs): sheet.paste(Image.fromarray(np.where(f, 40, 200).astype(np.uint8)), ((i % cols)*100, (i//cols)*68))
    sheet.resize((cols*200, rows*136), Image.NEAREST).save(out.replace(".gif", ".png"))

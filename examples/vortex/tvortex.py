"""The vortex background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

A gaseous time-tunnel. Looking down a tube (depth d = K / r from the centre), the wall is made of
streaks: thin angular lanes, each carrying a train of bright blobs that travel out toward the viewer
(their phase is d minus the frame's shift, so they really move rather than pulse). Each lane has its
own phase and brightness, and lanes curl with depth, the curl mirrored either side of the vertical,
so the field is left-right symmetric (the frames are stored mirrored) and swirls inward from both
sides. A glowing core sits at the centre; the edges fall dark. The blobs move a quarter of their
spacing a frame, so 4 frames loop. Pushed to black and white, with dither only in transitions.
"""
import numpy as np

CX, CY = 80, 31.5                 # source centre (the vanishing point the gate tracks)
K = 60.0                          # depth scale: d = K / r
P = 2.0                           # blob spacing along the depth
LANES = 14                        # streak lanes across each half turn
TWIST = 0.45                      # curl per unit depth (radians)
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


def frame(f, W=160):
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - CX + 0.5, (y - CY)*1.25
    r = np.maximum(np.hypot(dx, dy), 0.6)
    d = K/r
    th = np.abs(np.arctan2(dx, -dy))                          # 0 up .. pi down, the same both sides
    q = (th + TWIST*d)/np.pi*LANES                            # lane coordinate, curling with depth
    lane = np.floor(q); across = q - lane
    rng = np.random.default_rng(4)
    ph = rng.uniform(0, 1, LANES*4 + 8)[lane.astype(int) % (LANES*4 + 8)]      # each lane's phase
    gain = rng.uniform(0.4, 1.0, LANES*4 + 8)[lane.astype(int) % (LANES*4 + 8)]
    along = ((d - P*f/4)/P + ph) % 1                          # travelling: moves out as f grows
    blob = np.clip(1 - np.abs(along - 0.5)*2.0, 0, 1)*np.clip(1 - np.abs(across - 0.5)*1.7, 0, 1)
    light = np.clip(1.25 - r/60, 0.2, 1)                      # brighter toward the far end
    b = 3.2*blob*gain*light + np.exp(-r/7)*1.5                # streak blobs, and the core
    b = np.where(r > 74, 0, b)
    b = np.clip((b - 0.45)*3.0 + 0.5, 0, 1)                   # mostly solid black or white
    return (b < BAYER[y.astype(int) % 4, x.astype(int) % 4]).astype(int).tolist()

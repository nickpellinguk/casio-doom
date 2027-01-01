# The Cortina luge run

![The run on the emulator](luge.gif)

A first-person ride down the luge track of the Milano Cortina 2026 Winter Olympics (the Cortina Sliding Centre),
drawn live on the FX-8000G / fx-7000G from external ROM, at a steady 4.2 fps: 289 frames, about 70 seconds, start
to finish.

**How faithful it is:** the track is a stylised reconstruction. What's real: 16 curves, the men's start's 1,478 m
of track, curve 4 ("Labirinti") as three fast curves back to back, a long hairpin, and the track steepening from
curve 9. The curves' exact angles and radii aren't published, so those are invented, and the run is compressed
(about 125 track units for 1,478 m) to fit the ROM.

- **`luge.py`**, the track model: curves as eased curvature profiles (left and right turns), integrated into a 2D
  centre line; a vertical profile that steepens after curve 9; and the banking, the sled riding up the outside
  wall in proportion to the curvature (more at the faster, lower end). `rel(s0, s)` gives a track point
  relative to the camera.
- **`player.py`**, the native player: `examples/trench`'s live U-channel renderer (ring transforms by temporal
  SIMD multiplies, panels as edge flags, the XOR fill as the frame goes to the LCD), fed by the luge track. Two
  changes:
  - **The whole view rolls as one**, since the channel doesn't twist: the sled does. The roll is stored once per
    frame, so a frame is 25 bytes.
  - **The frame number is 16-bit**, so the run isn't limited to 256 frames.

| | |
| --- | --- |
| Per-frame data | 25 bytes (slot, parity, roll, then 11 ring offsets) |
| Code | 6,081 bytes |
| Frame cost before padding | 146k–216k cycles |

`python3 player.py` builds `out/rom-luge` and checks frames against the model (all pixel-exact);
`python3 -c "import player; player.record_gif(ms=240)"` records `luge.gif` on the emulator.

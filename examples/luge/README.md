# The Cortina luge run

![The run on the emulator](luge.gif)

A first-person ride down the luge track of the Milano Cortina 2026 Winter Olympics (the Cortina Sliding Centre),
drawn live on the FX-8000G / fx-7000G from external ROM, at a steady 4.1 fps: 289 frames, about 70 seconds, start
to finish. As you reach each curve, its number (and its name, where it's known) shows on the top line.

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
  - **Captions:** from 5 track units before a curve's entry to 4 after, the top band is sent again as a black bar
    with the curve's number in white, from a 3×5 font (4 pixels a character). The curve's id rides in spare bits of
    the parity byte, so it costs no per-frame ROM; the routine (about 150 bytes) sits in free high ROM, as the main
    code's slot is full. Only curve 4's name, Labirinti, is confirmed in public sources; the rest show their
    number (`NAMES` in `player.py` takes more).

| | |
| --- | --- |
| Per-frame data | 25 bytes (slot, parity, roll, then 11 ring offsets) |
| Code | 6,090 bytes, plus the caption routine |
| Frame cost before padding | 150k–220k cycles |

`python3 player.py` builds `out/rom-luge` and checks frames against the model (all pixel-exact);
`python3 -c "import player; player.record_gif(ms=244)"` records `luge.gif` on the emulator.

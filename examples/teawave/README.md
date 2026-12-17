# Teapot in the waves

A checkerboard Utah teapot rises out of a circular wave, turns twice and sinks again. The waves are
seen in three-quarters view: black and white rings with 16 one-pixel spokes that follow the wave height.

- `model.py`, `waves.py`, `scene.py`: the Python reference (`scene.gif`).
- `layers.py`, `pack.py`: the stored layers. There are 18 half-width wave frames; the player mirrors
  them and, for the second half of the wave loop, inverts them. There are 36 teapot records for one
  turn, which plays twice. The rise and sink reuse the first record, moved down and cut at the
  waterline, with a dark outline and a light halo. `packed.gif` is what the player draws.
- `native.py`: the fx-7000G player. `python3 native.py 30 11` checks shown frames against the model.
  `python3 native.py measure` paces the loop and writes `delays.bin`. `native.gif` is recorded from
  the running ROM in fxbench.

The loop is 108 frames, three wave cycles, so it wraps without a jump. The rise and sink take 18
frames each, and the teapot starts and ends fully under the water.

Each frame has a delay byte that pads it to 113,750 cycles, which is 8 fps. The turn frames all fit
in that budget. The slowest rise and sink frames take up to about 149,000 cycles (6.1 fps), so 86 of
the 108 frames run at 8 fps.

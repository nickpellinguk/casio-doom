# Talking head test

A grid-textured head that talks, played natively on the fx-7000G from external ROM.
It's a test of whether the look reads at 96×64 in 1-bit, not a finished piece.

![The talking head on the emulator](talk.gif)

- **Head poses** are rendered off-line in Blender (`blender/render_heads.py`) from the Rain rig:
  a longitude/latitude grid on an ellipsoid fitted to the skull, taken from the rest pose so it
  stretches with the face; lines XORed so crossings are white; grid only on the forehead, cheeks,
  upper lip and chin; white vertical lines on black for the hair; outlined eyes with pupils; the
  nose tip and ear hollows sculpted in black. `blender/preview.py` reduces the renders to 1-bit.
- **`heads.npz`** holds the 1-bit poses: 9 head turns × 3 jaw openings, 54 × 63 each.
- **`talk.py`** builds `out/rom-talk`: 15 poses (5 turns × 3 jaws) stored band by band, a frame
  table for an 8-second placeholder "speech", and a 247-byte player that streams the head box to
  the LCD 8 bytes at a time (about 10,000 cycles a frame), paced to 12 fps. It checks frames
  against the model pixel for pixel and records `talk.gif` from the emulator.

```bash
python3 examples/talkhead/talk.py
```

Rendering the poses again needs Blender 4.5 and the Rain rig (not included):

```bash
blender -b rain_rig.blend --python examples/talkhead/blender/render_heads.py -- out 14 0.17 0.25 g 20 24 0.02
```

## Credit

The head is the Rain rig, CC-BY: Rain Rig © Blender Foundation | cloud.blender.org

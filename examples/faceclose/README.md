# Facial close-up test

A full-screen close-up of eyes, nose and mouth, to see whether facial animation (not just jaw
movement) reads on the fx-7000G's 96×64 1-bit screen. Played natively from external ROM.

![The close-up on the emulator](face.gif)

- **Expressions** are rendered off-line in Blender from the Rain rig (`blender/expressions.py`,
  using `blender/render_face.py`): neutral, blink and half-closed lids, glances left and right,
  frown (two strengths), smile (two strengths), wide smile, sad, open "ah" (two sizes), "ee" and
  "oo". The face carries the grid texture of `examples/talkhead`, at a coarser pitch for the
  close-up; the lip seam and nostrils are inked where the skin is tucked away.
  `blender/face1bit.py` reduces each render to a full 96×64 1-bit screen (`faces.npz`).
- **`face.py`** builds `out/rom-face`: 15 full screens (11.5 KB), a scene of 64 runs (pose, frames
  to hold it), and a 253-byte player that streams each screen to the LCD (about 11,500 cycles a
  frame), paced to 12 fps. It checks frames against the model pixel for pixel and records
  `face.gif` from the emulator.

```bash
python3 examples/faceclose/face.py
```

Rendering the expressions again needs Blender 4.5 and the Rain rig (not included):

```bash
blender -b rain_rig.blend --python examples/faceclose/blender/expressions.py -- out 24 0.17 0.25 g 8 44 0.02
python3 examples/faceclose/blender/face1bit.py out neutral blink half frown frown2 look_l look_r smile smile2 smile_w sad ah ah2 ee oo
```

## Credit

The face is the Rain rig, CC-BY: Rain Rig © Blender Foundation | cloud.blender.org

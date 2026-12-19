# Gears

Three meshing gears, the classic OpenGL arrangement (20, 10 and 10 teeth), spinning in black and white on the
96x64 LCD at 25 frames a second. LEFT and RIGHT turn the view, one step per press, through 11 angles from
-5 to 65 degrees (the classic 30 in the middle).

[Run it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-gears&title=Gears)

![the native ROM in the emulator](gears-native.gif)

## How it works

- `model.py` renders the gears: flat polygons, z-buffered at 4x, reduced to black and white with no dither
  (white faces, black rims and bores, an outline where faces meet). The pattern repeats every 18 degrees of the
  big gear's turn, so each view is a 6-frame loop.
- `native.py` stores, per view, a keyframe and 6 deltas (the last wraps back to frame 0) as skip/copy codes over
  the 768-byte LCD frame buffer: 17.5 KB in all. The 489-byte player decodes one delta a frame into RAM and sends
  the buffer to the LCD. Changing view rebuilds the current frame from the new view's keyframe (at most 5 deltas).
- `python3 native.py` builds `out/rom-gears` and checks the emulator's screen against the model, pixel for pixel,
  after runs with and without key presses; `python3 native.py gif` records `gears-native.gif`.

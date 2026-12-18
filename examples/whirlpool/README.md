# Whirlpool

![the whirlpool on the calculator](whirlpool-native.gif)

A three-quarters view of water spiralling down a funnel, at 8 fps on the fx-7000G.

[Run it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-whirlpool&title=whirlpool)

## How it looks

The camera matches the teawave demo's. The water is flat far out and dips into a funnel: you see its far inner wall, the near wall is hidden behind the rim, and the throat at the bottom is black. The surface carries a checkerboard laid out in spiral lanes. The lanes stay put, and each square slides down its own lane, so the texture turns and sinks with the swirl. Distant water fades to plain light, where squares would break up into stripes.

The loop is 16 frames. Over it every square moves two squares along its lane, so the pattern lines up again and the loop is seamless.

## How it is built

| File | What it is |
|---|---|
| `model.py` | The Python model: the camera, the funnel (ray-marched, then bisected), the lane texture. It writes `whirlpool.gif` and `whirlpool.png`. |
| `native.py` | The native player. It builds `out/rom-whirlpool`, draws each frame in the fxbench emulator and compares it with the model (all 16 match), and with `gif` records `whirlpool-native.gif`. |
| `delay.txt` | The delay loop count that paces a frame to 8 fps, measured in fxbench. |

The 16 frames are stored in external ROM in the LCD's own byte order, 768 bytes each, back to back from $0000 (12 KB). The player is 211 bytes at $8000. For each frame it streams the bytes to the LCD with `stlem`, 8 at a time, which takes about 31,000 cycles, then waits out the rest of the 1/8 s. A frame takes 113,944 cycles, 7.98 fps.

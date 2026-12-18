# Whirlpool

![a pirate ship drawn down into the whirlpool, on the calculator](ship-native.gif)

A pirate ship drawn down into a whirlpool, at 8 fps on the fx-7000G. There is also the whirlpool on its own.

[Run the ship in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-whirlpool-ship&title=whirlpool%20ship) · [the whirlpool alone](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-whirlpool&title=whirlpool)

![the whirlpool alone](whirlpool-native.gif)

## How it looks

The camera matches the teawave demo's. The water is flat far out and dips into a funnel: you see its far inner wall, the near wall is hidden behind the rim, and the throat at the bottom is black. The surface carries a checkerboard laid out in spiral lanes. The lanes stay put, and each square slides down its own lane, so the texture turns and sinks with the swirl. Distant water fades to plain light, where squares would break up into stripes.

The loop is 16 frames. Over it every square moves two squares along its lane, so the pattern lines up again and the loop is seamless.

## The ship

The ship is a small 3D model of my own: a hull with a raised stern and a light gun-deck stripe, three masts with two square sails each, a bowsprit and a flag. The yards are braced round so the sails show their faces when the ship is side-on. It is drawn with a depth test against the water, so the near rim and the waterline hide it, and it gets a dark outline and a two-pixel light halo to stand clear of the checks.

It sails in from off-screen right, sweeps large across the front, circles about 1¼ turns down the funnel (tilted to the slope, faster as it falls, shrinking a little), then pitches bow-down and plunges near the throat. After about 1½ s of empty whirlpool it comes round again. The whole scene is a 64-frame loop, four turns of the background's 16.

## How it is built

| File | What it is |
|---|---|
| `model.py` | The Python model: the camera, the funnel (ray-marched, then bisected), the lane texture. It writes `whirlpool.gif` and `whirlpool.png`. |
| `native.py` | The native player. It builds `out/rom-whirlpool`, draws each frame in the fxbench emulator and compares it with the model (all 16 match), and with `gif` records `whirlpool-native.gif`. |
| `ship.py` | The ship's Python model: its geometry, path, rasteriser and compositing. It writes `ship.gif` and `ship-sheet.png`. |
| `shipnative.py` | The native ship player. It builds `out/rom-whirlpool-ship`, checks every frame in fxbench against the model (all 64 match), measures per-frame delays into `ship-delays.bin` (`measure`), and records `ship-native.gif` (`gif`). |
| `delay.txt` | The delay loop count that paces a frame to 8 fps, measured in fxbench. |

The 16 frames are stored in external ROM in the LCD's own byte order, 768 bytes each, back to back from $0000 (12 KB). The player is 211 bytes at $8000. For each frame it streams the bytes to the LCD with `stlem`, 8 at a time, which takes about 31,000 cycles, then waits out the rest of the 1/8 s. A frame takes 113,944 cycles, 7.98 fps.

The ship player keeps the same 16 background frames and adds, per shown frame, a ship record: runs of 8-byte groups, each with 8 AND bytes (clearing the ship and halo) and 8 OR bytes (its dark pixels), 15.4 KB in all. Each frame it copies the background frame into a RAM buffer at $5000, applies the record with `ldm`, `andm`, `orm` and `stm`, and streams the buffer to the LCD. That takes 24,000 to 43,000 cycles depending on the ship's size; a per-frame delay makes each frame 113,500 to 114,000 cycles, 7.98 fps or better. The player is 228 bytes, and about 4 KB of ROM is left.

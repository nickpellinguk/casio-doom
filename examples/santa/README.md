# Santa's Skidoo Run

[Play it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-santa&title=Santa%27s%20Skidoo%20Run)

Santa rides a skidoo down an XOR-filled snow trench on the fx-7000G. The trench bends left and right,
its vanishing point swinging from side to side, and every bend throws the skidoo towards the outside
wall. Hit a wall and you lose a heart; lose all five and it's game over. Presents sit on the floor
ahead and come down the trench towards you: steer into them to collect them.

**Keys:** LEFT and RIGHT steer (the cursor keys in the web emulator); EXE (Enter) starts again after
GAME OVER.

![The native game](santa-native.gif)

- `game.py`: the first Python model, with falling snow (`santa-model.gif`).
- `nmodel.py`: the integer model of the native build (`santa-nmodel.gif`).
- `native.py`: the native build, on the trench demo's engine, in 2 KB of RAM; sprites are written into
  the edge-flag buffer so that the XOR fill draws them. It checks the calculator against `nmodel.py`
  pixel for pixel and builds `out/rom-santa`; `native.py gif` records `santa-native.gif`.

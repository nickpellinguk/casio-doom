# Santa's Skidoo Run

[Play it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-santa&title=Santa%27s%20Skidoo%20Run)

Santa rides a skidoo down an XOR-filled snow trench on the fx-7000G. The trench bends left and right,
banking into each bend, and every bend throws the skidoo towards the outside wall, harder the faster
you go. Each round is against the clock: collect 10 presents in 30 seconds in round 1, and 2 more in
each round after. Hit a wall and Santa spins round and stops dead, so you lose time getting going again.
When the time runs out it's back to the title page.

**Keys:** LEFT and RIGHT steer, UP speeds up and DOWN slows down (the cursor keys in the web
emulator); EXE (Enter) starts the game and each round.

![The native game](santa-native.gif)

- `game.py`: the first Python model, with falling snow (`santa-model.gif`).
- `nmodel.py`: the integer model of the native build (`santa-nmodel.gif`).
- `native.py`: the native build, on the trench demo's engine, in 2 KB of RAM; sprites are written into
  the edge-flag buffer so that the XOR fill draws them. It checks the calculator against `nmodel.py`
  pixel for pixel and builds `out/rom-santa`; `native.py gif` records `santa-native.gif`.

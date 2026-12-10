# Casiopunk 2077

A 1-bit calculator parody of a neon city drive, seen from a cybernetic cockpit. It is original art: no characters, logos or art from any game.

![Casiopunk on the emulator](casiopunk.gif)

[Play it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-casiopunk&title=Casiopunk%202077)

## The sequence

1. **CASIOPUNK 2077** comes up, and a glitch tears it away.
2. You drive through a giant scan-line CASIO hologram.
3. A giant billboard face watches you go by, eyes following you, and winks.
4. You pass under an urban bridge.
5. A car falls out of the sky and you swerve round it.
6. The picture tears and hangs, frozen, under a flickering YOU'VE BEEN HACKED! card, then melts to black, column by column, Doom-style, before the loop starts again.

## How it's built

| File | What it does |
|---|---|
| `city.py` | Night city: 4 looping frames, 128 columns wide so the 96-column view can pan ±16 columns. |
| `cockpit.py` | Cockpit overlay in 3 wheel poses, drawn 100 columns wide so it can sway ±2. |
| `scene.py` | The model: the per-frame pan, pose, sway, gags, glitch-tear offsets and title. |
| `player.py` | Native player. Builds `out/rom-casiopunk` and checks frames pixel-exact against the model. |

Each frame, each 8-row band goes through these steps:

1. **City.** The player copies 96 bytes of the city band into RAM. The start address is the pan plus that band's tear, so panning and tearing cost nothing. The copy is ANDed with the cockpit mask on the way.
2. **Gags.** It XORs in the frame's delta runs for the hologram, billboard, bridge and car.
3. **Cards.** On title frames, it lays the torn title over bands 0–3; at the end, the HACKED card over bands 2–5.
4. **Output.** It ORs in the cockpit ink as it streams the band to the LCD.

The figures:

- 159 frames at a steady 11.5 fps, paced to about 79,000 cycles each.
- Deltas: 15.2 KB, plus 0.8 KB of melt steps.
- Code: 724 bytes.

The melt is done natively. The last picture is stored once as 16 rows: each band, and each band nibble-shifted half a band down, one row a page. For every column pair, the calculator looks up how many 4-row steps it has fallen this frame, and copies two bytes from the right row. That takes 1.5 KB instead of the 6.7 KB the melt frames would take as deltas.

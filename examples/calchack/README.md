# CalcHack

A small roguelike in the spirit of NetHack, running natively on the fx-7000G in its 2 KB of RAM.

![CalcHack on the calculator](calchack-native.gif)

[Play it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-calchack&title=CalcHack)

Five levels of rooms and corridors, generated fresh each game, with the orb of ages (and a troll) at the
bottom. Letters are monsters: `r` rat, `:` newt, `j` jackal, `b` bat, `k` kobold, `g` goblin, `s` snake,
`z` zombie, `o` orc, `w` wraith, `t` troll. `$` gold, `!` potions and `?` scrolls (unidentified until you
try them), `)` weapons, `[` armour, `%` food. You get hungry, you level up, and you die.

It starts on a seed screen: type a seed from 1 to 65535 with the digit keys (AC clears) and press EXE.
The seed screen also lists the keys. The same seed always gives the same dungeon, so you can replay or share a level. After a game ends
you're back at the seed screen.

| key | does |
|---|---|
| 1-9 | move (the keypad's directions; walk into a monster to fight it) |
| 5 | rest a turn |
| EXE | go down the stairs `>` |
| AC | open the pack, then 1-8 uses (eats, drinks, reads, wields or wears) that item |
| any key | clears `--more--` |

## How it's built

- `model.py` is the reference: the whole game with byte-sized numbers and one 16-bit random generator,
  plus a bot that plays it.
- `game.py` is the same game again, written in a small subset of Python that `bcc.py` compiles to the
  bytecode of minibox's VM (functions, byte and word variables, arrays, `if` / `while` / `for`).
- `native.py` adds eight native instructions to minibox's interpreter for the hot spots (drawing the map
  window, rows of text, map reads and writes, the random generator, the room under a square), builds
  `out/rom-calchack`, and checks the Python VM and then the calculator itself against the model, screen for
  screen, over thousands of keys and several whole games.

Everything lives in $4000-$45DA, with the CPU stack above it at the top of the 2 KB. `fxbench` checks that
the real chip's mirroring doesn't bite (`BENCH_RAM2K=1` makes the 8 KB aperture show the same 2 KB four
times). A turn takes about 0.3 s on the calculator, and a new level about 1.6 s.

```
python3 examples/calchack/native.py      # compile, check, build the ROM, record calchack-native.gif
```

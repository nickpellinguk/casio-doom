# The fx-7000G in a web browser

`docs/emulator/index.html` is a single-file web page that runs the fx-7000G / FX-8000G in the
browser, so people can play the external-ROM demos and games without installing anything. It's
served by GitHub Pages (Settings → Pages → Deploy from a branch → `/docs`) at
`https://<user>.github.io/casio-doom/emulator/`.

The page has no ROM images in it. They're loaded from the address in its URL, the "REST"
interface:

```
…/emulator/?rom=owner/repo/path/to/rom-dir
…/emulator/?rom=owner/repo@branch/path/to/rom-dir
…/emulator/?rom=https://github.com/owner/repo/tree/branch/path/to/rom-dir
```

| Parameter | Meaning |
|---|---|
| `rom` | The ROM directory: `owner/repo/path` (branch `HEAD`, or `ref=`), `owner/repo@branch/path`, a `github.com/…/tree/…` link, or any URL that allows cross-origin requests (`/path` or `./path` for one on the same site). Files are read from `raw.githubusercontent.com`, so the repository must be public. |
| `run` | A key script in that directory to play at start. Default `autorun.txt`; with none, the page waits 2.5 s and presses AC, which is what starts an external-ROM demo hooked into the idle loop. |
| `script` | A key script in the address itself, lines separated by `;`, e.g. `script=wait 1500;press AC;type 12*34;press EXE`. |
| `speed` | `1` (real time, the default), `2`, `4`, `16`, `64` or `max`. BASIC demos that take 14 minutes on the calculator are worth watching at 64. |
| `title` | The page's heading. |
| `ref` | The branch, tag or commit for `owner/repo/path`. |

The ROM directory is the same as the ones `fxrun -d` and Piotr Piatek's emulator use:

| File | |
|---|---|
| `rom0.bin` | the CPU's internal ROM, 18432 bytes (required) |
| `charset.bin` | the LCD controller's character ROM, 2048 bytes (required) |
| `rom1.bin` | the external ROM, 32768 bytes: Casio's, or one patched by `tools/extrom.py` and friends (blank if missing) |
| `ram.bin`, `register.bin` | the saved RAM and registers (zeroed if missing) |
| `autorun.txt` | optional key script |
| listings | any `program FILE` the script types, relative to the directory |

So `out/rom-bounce`, `out/rom-game` and the rest, as the build scripts make them, can be pushed to
a public repository as they are and played. Don't use Git LFS for them: raw.githubusercontent.com
doesn't serve LFS files.

Scripts are fxrun's (see `src/fxrun.pas`): `wait MS`, `press KEY …` (with `KEY*N`), `hold MS`,
`gap MS`, `type TEXT`, `program FILE`, `init`. `shot`, `ascii`, `regs`, `scale` and `record` are
ignored in the page.

Keys: the cursor keys, digits and `+ - * / . ( ) ^ :` are themselves, Enter is EXE, Esc is AC,
Backspace is DEL, Shift is SHIFT, Tab is ALPHA, F1-F4 are MODE, Graph, Range and G↔T, and a letter
types ALPHA then the letter's key. There's an on-screen keypad for phones. Several keys can be
held at once (the game loops poll the key matrix, so a held key is seen as held).

## How it's built

`web/core/` is a C port of the core of Piotr Piatek's emulator (the units `fxrun` uses: def, cpu,
decode, exec, lcd, keyboard, fa80) with fxrun's run loop and key scripts. Emscripten can't
compile Pascal, so the core was translated by hand, keeping its names and structure.
`dtab.inc`, the instruction table, was generated from `decode.pas`. The one change: any number
of keys can be held, not just three.

```bash
./build.sh            # the Pascal fxrun, which check.sh compares against
web/core/check.sh     # run every example script on both and diff the display and registers
web/build.sh          # emcc -> web/build/fx.js -> docs/emulator/index.html
```

`check.sh` prints the screen and all 128 CPU registers after every `wait` of each script, from
both emulators, and compares them; `ROMDIR=out/rom-bounce web/core/check.sh script.txt` does
the same for a native demo. The web build needs emscripten (3.1.6, Ubuntu's `emscripten`
package, was used).

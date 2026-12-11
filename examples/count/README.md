# count

A face counts from one to ten, natively on the fx-7000G at 12 fps.

![count](count.gif)

The head is split at row 32, where the LCD's two controller halves meet. Eyes and brows (top) and
nose and mouth (bottom) are stored as separate 384-byte halves and paired freely per frame, so the
eyes blink and emote on their own clock while the mouth talks: 14 halves (5,376 bytes) cover the
whole performance, with 67 runs of 5 bytes and a 262-byte player.

`python3 count.py` builds `out/rom-count`, checks sample frames against the model pixel for pixel,
and records `count.gif` from the emulator.

## Pipeline (`blender/`)

1. `render_mh.py`: generates a clean-shaven, symmetric adult head with MPFB2 (MakeHuman for Blender),
   adds simple eyeballs, painted brows and darker lips, and modelled teeth and a tongue that follow the jaw, and renders each top and bottom expression (built from
   MakeHuman's FACS-style expression units) in Cycles with a perspective camera at 0.8 m (framed from brows to chin, split just under the eyes), on a
   transparent background.
   `blender -b --python render_mh.py -- OUTDIR SAMPLES [top_x bot_y ...]` (MPFB2 installed as an extension)
2. `convert.py`: edge-aware 1-bit conversion: bilateral smoothing, local contrast, a tone curve shared
   by every frame, crisp black/white on strong edges, a 2x2 ordered dither (5 tones) on smooth areas,
   a white background, and the outline at the dither's own 50% level.
3. `export_halves.py OUTDIR halves.npz` writes the halves; `split_preview.py` makes contact sheets.

The MakeHuman base mesh and expression targets are CC0.

## Speaking any text

![speak](speak.gif)

A rap verse at 98 BPM, recorded straight from the emulator (every frame checked against the model).

`python3 speak.py SCRIPT.txt [OUT.gif]` makes the face say a text file, one line at a time:
words go through the CMU pronouncing dictionary (`pip install pronouncing`) to phonemes, then to
mouth shapes (mm, f, th, n, ee, eh, ah, oh, oo, r, sh), each held for a few frames at 12 fps.
Mark a word `*word*` to raise the brows on it or `^word` to frown; commas pause briefly, lines
pause longer, and the eyes blink in the pauses.

To sing along with a recording, put `bpm: N` (and optionally `beats: N`, `offset: SECONDS`) at the
top: each line then takes exactly one bar, its words stretched to fit, and `|` inside a line marks
beat boundaries to pin words to beats.

Teeth are drawn by the converter, not dithered: the render writes a mask of visible teeth, and
only the four front upper teeth are drawn, as a single pixel row along their biting edge (2 px
teeth, 1 px gaps, centred on the midline); the rest of the mouth stays black.

## Sprite mouth

For lip reading, the mouth is drawn rather than rendered (`blender/mouth.py`, `blender/export_sprites.py`):
the render keeps the jaw, cheeks and chin, but an oval around the mouth is cleared to smooth dithered
skin and one of the pixel-art mouths is drawn on it: the 15 visemes of Meta's Oculus Lipsync set
(sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou), plus smile and sad, each a clearly different width and height, with four 1-pixel teeth under a black lip line.
`speak.py` maps each ARPAbet phoneme to its Meta viseme, one shape per sound, fitted to the beat
(sounds dropped least-visible first: kk, DD, nn, SS, then unstressed vowels), each shape shown one
frame ahead of its sound.

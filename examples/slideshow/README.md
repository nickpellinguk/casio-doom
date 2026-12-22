# Test-image slideshow

[Play it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-slideshow&title=Test%20image%20slideshow)

Thirteen classic image-processing test pictures on the fx-7000G, each converted to 1 bit by
the CLD converter, `examples/onebit/cld_reduce.py` (95×63: coherent line drawing, coverage, solid dark
masses; no dither): Lena,
Mandrill, Peppers, Cameraman, Barbara, Boat, Jet plane, House, Pirate, Woman, the Shepp-Logan phantom,
Coins and Astronaut.

Each gets a name card (1.6 s), a wipe into the picture (1.2 s), then 4 s on screen, at 5 frames a
second; the show loops. The calculator side is the Rickroll player (`examples/rickroll/player.py`),
which stores each frame as the 8×8 chunks that changed; identical frames share one copy, so a held
picture costs 2 bytes a frame. The whole show is about 22 KB.

The source pictures are third-party, so they are not in the repository (only the 1-bit conversions, in
`out/rom-slideshow`): Lena is `out/lena/lena.png`, the
USC-SIPI set is in `out/testimg/` (from public copies), and the rest are scikit-image's bundled photos.

    python3 examples/slideshow/slideshow.py

builds `out/rom-slideshow`, checks the calculator against the frames pixel for pixel (including the
loop), sets the frame rate in the emulator, and writes `out/slideshow.gif`.

# Sunset stunt (an Outrun-style parody)

![The stunt on the emulator](outrun.gif)

A car cruises down a palm-lined road under a striped sunset sun, hits a ramp, barrel-rolls, lands
on its roof and skids on down the road as the scroll brakes to a stop. Native, from external ROM, a steady 12.5 fps.

- **`road.py`**, the background: ray-cast in Python, everything along the road repeating with
  period PZ and moving PZ/4 a frame, so 4 frames loop (`road-model.gif`).
- **`car.py`**, the stunt: a low-poly car, white with black glass and tyres and a 1-pixel white
  halo, drawn over the road for 68 frames (`stunt-model.gif`). After the landing the camera
  brakes: the background steps a quarter period a frame at its speed, easing to a stop in about
  5 frames, while the car slides on more slowly and comes to rest further down the road.
- **`player.py`**, the native player. Car frame *n* is locked to the background frame shown
  under it (from a per-frame table: *n* mod 4 while cruising, then slowing and holding) and
  stored only as its XOR delta from that frame. Per band, the player copies the background band
  from ROM into a RAM buffer, XORs in this frame's runs (start column, length, bytes), and streams
  the band to the LCD. A per-frame delay table, calibrated on the emulator, pads every frame to
  72,800 cycles.

| | |
|---|---|
| Background | 4 frames x 768 bytes |
| Deltas | 80 frames (68 stunt + 12 held at rest), 7.3 KB |
| Code | 298 bytes |
| Frame cost before padding | 26k-39k cycles |

`python3 player.py` builds `out/rom-outrun` and checks frames against the model (all pixel-exact);
`python3 player.py gif` also records `outrun.gif` on the emulator.

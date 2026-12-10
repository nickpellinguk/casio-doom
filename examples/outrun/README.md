# GRAND THEFT CASIO (an Outrun-style parody)

![The stunt on the emulator](outrun.gif)

It opens on the title, **GRAND THEFT CASIO**, over the road. A car cruises down a palm-lined road under a striped sunset sun. A rival car comes up ahead; an
RPG streaks into it, it blows up and tumbles end over end back over your car. A helicopter roars in overhead; a
second RPG brings it spinning down onto the road, and the wreck skids off the verge. Then you hit a ramp, barrel-rolls, lands
on its roof and skids on down the road as the scroll brakes to a stop. Native, from external ROM, a steady 12.5 fps.

- **`road.py`**, the background: ray-cast in Python, everything along the road repeating with
  period PZ and moving PZ/4 a frame, so 4 frames loop (`road-model.gif`).
- **`car.py`**, the stunt: a low-poly car, white with black glass and tyres and a 1-pixel white
  halo, drawn over the road for 157 frames. The rival is the same car in negative (black body,
  white glass); the rocket is a dot with two smoke puffs, the blast a 16-point star. The
  helicopter is a black cabin with a white windscreen, tail boom, fin and skids, and a two-blade
  rotor drawn as thick lines. The ramp is black like the road with white edges (so it costs only
  its outline), clipped at the camera so it slides under the car and out of view after the jump (`stunt-model.gif`). After the landing the camera
  brakes: the background steps a quarter period a frame at its speed, easing to a stop in about
  5 frames, while the car slides on more slowly and comes to rest further down the road.
- **`player.py`**, the native player. Car frame *n* is locked to the background frame shown
  under it (from a per-frame table: *n* mod 4 while cruising, then slowing and holding) and
  stored only as its XOR delta from that frame. Per band, the player copies the background band
  from ROM into a RAM buffer, XORs in this frame's runs (start column, length, bytes), and streams
  the band to the LCD. A per-frame delay table, calibrated on the emulator, pads every frame to
  72,800 cycles.
- **The title** is a fixed native overlay, not part of the deltas (as deltas it would cost ~350
  bytes a frame): a mask and ink for the top 4 bands, 768 bytes, ANDed and ORed into each band as
  it streams out for the first 28 frames. GRAND THEFT is black with a white halo; CASIO is white
  on a black plate, so it reads over the sun and palms.

| | |
|---|---|
| Background | 4 frames x 768 bytes, packed |
| Deltas | 169 frames (157 stunt + 12 held at rest), 23.7 KB, spread over the free ROM regions |
| Title | 768 bytes |
| Code | 382 bytes |
| Frame cost before padding | 30k-50k cycles (the blast frames are the dearest) |

`python3 player.py` builds `out/rom-outrun` and checks frames against the model (all pixel-exact);
`python3 player.py gif` also records `outrun.gif` on the emulator.

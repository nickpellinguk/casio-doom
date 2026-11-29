"""Animated GIF walking round the corridor, using the calculator model.
10 s at 10 fps; the camera walks 30 degrees (three wall panels), so it loops."""
from PIL import Image
import model
frames = []
for k in range(100):
    im = model.render(k * .3).convert('L')
    im = im.point(lambda v: 60 if v < 128 else 200).resize((380, 252), Image.NEAREST)
    frames.append(im.convert('P'))
frames[0].save('corridor-walk.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)
frames_small = [model.render(k * .3).convert('P') for k in range(100)]
frames_small[0].save('corridor-walk-95x63.gif', save_all=True, append_images=frames_small[1:], duration=100, loop=0)

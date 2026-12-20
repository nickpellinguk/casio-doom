"""The opponents' line-up: bobble heads on small bodies, next to the Count. Writes binface-lineup.png."""
import numpy as np
from PIL import Image
import model as B, heads as Hd


def shot(cast):
    img = np.zeros((B.H, B.W), bool); B.street(img, 0)
    for x, name, f in cast:
        if name == "COUNT": B.fighter(img, x, "stand", f, B.BIN, cape=True, armour=True)
        else: B.fighter(img, x, "stand", f, Hd.OPPONENTS[name], shirt=True, dims=B.SMALL)
    return img


if __name__ == "__main__":
    shots = [shot([(12, "BARON SPIN", 1), (36, "BORIS", 1), (60, "NIGEL", 1), (84, "ANDY", 1)]),
             shot([(30, "COUNT", 1), (64, "BORIS", -1)]),
             shot([(30, "COUNT", 1), (64, "NIGEL", -1)]),
             shot([(30, "COUNT", 1), (64, "ANDY", -1)])]
    S = 4; w, h = B.W * S, B.H * S
    sheet = Image.new("L", (2 * w + 10, 2 * h + 10), 255)
    for k, im in enumerate(shots):
        sheet.paste(Image.fromarray(np.where(im, 35, 215).astype(np.uint8)).resize((w, h), Image.NEAREST),
                    ((k % 2) * (w + 10), (k // 2) * (h + 10)))
    sheet.save("binface-lineup.png"); print("binface-lineup.png")

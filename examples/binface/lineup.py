"""The opponents' line-up: bobble heads on the Establishment body, and the end boss, Nigel the slug. Writes binface-lineup.png."""
import numpy as np
from PIL import Image
import model as B, heads as Hd, slug as SL


def shot(cast):
    img = np.zeros((B.H, B.W), bool); B.street(img, 0)
    for x, name, f in cast:
        if name == "COUNT": B.fighter(img, x, "stand", f, B.BIN, cape=True, armour=True)
        elif name == "NIGEL": SL.draw(img, x, "stand", f)          # the end boss is always the slug
        else: B.fighter(img, x, "stand", f, Hd.OPPONENTS[name], dims=B.FAT, fat=True)
    return img


if __name__ == "__main__":
    shots = [shot([(12, "BARON SPIN", 1), (36, "BORIS", 1), (60, "ANDY", 1), (84, "NIGEL", -1)]),
             shot([(30, "COUNT", 1), (64, "BORIS", -1)]),
             shot([(26, "COUNT", 1), (66, "NIGEL", -1)]),
             shot([(30, "COUNT", 1), (64, "ANDY", -1)])]
    S = 4; w, h = B.W * S, B.H * S
    sheet = Image.new("L", (2 * w + 10, 2 * h + 10), 255)
    for k, im in enumerate(shots):
        sheet.paste(Image.fromarray(np.where(im, 35, 215).astype(np.uint8)).resize((w, h), Image.NEAREST),
                    ((k % 2) * (w + 10), (k // 2) * (h + 10)))
    sheet.save("binface-lineup.png"); print("binface-lineup.png")

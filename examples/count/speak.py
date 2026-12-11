#!/usr/bin/env python3
"""Make the split face speak any text, natively on the fx-7000G.

    python3 speak.py SCRIPT.txt [OUT.gif]

Each line of SCRIPT is spoken in turn. Words go through the CMU pronouncing dictionary
(pip install pronouncing) to phonemes, phonemes map to mouth shapes (visemes), and each shape is
held for a few frames at 12 fps. Mark-up: *word* raises the brows on that word, ^word frowns;
a comma is a short pause, a line end a longer one, and the eyes blink in the pauses.
The player and ROM layout are count.py's.
"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import count as C
import pronouncing

VIS = {  # ARPAbet -> visemes (a diphthong is two)
    "AA": ["ah"], "AE": ["eh"], "AH": ["ah"], "AO": ["oh"], "AW": ["ah", "oo"], "AY": ["ah", "ee"],
    "EH": ["eh"], "ER": ["r"], "EY": ["eh", "ee"], "IH": ["ee"], "IY": ["ee"], "OW": ["oh", "oo"],
    "OY": ["oh", "ee"], "UH": ["oo"], "UW": ["oo"],
    "B": ["mm"], "M": ["mm"], "P": ["mm"], "F": ["f"], "V": ["f"], "TH": ["th"], "DH": ["th"],
    "T": ["n"], "D": ["n"], "N": ["n"], "L": ["n"], "S": ["ee"], "Z": ["ee"],
    "SH": ["sh"], "ZH": ["sh"], "CH": ["sh"], "JH": ["sh"], "R": ["r"], "W": ["oo"], "Y": ["ee"],
    "K": [None], "G": [None], "NG": [None], "HH": [None],          # unseen: hold the shape either side
}
SPELL = {"mcs": "em sees", "mc": "em see", "rockin'": "rocking", "'til": "till", "til": "till",
         "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
         "8": "eight", "9": "nine", "10": "ten"}


def phones(word):
    p = pronouncing.phones_for_word(word)
    if p: return p[0].split()
    if word.endswith("in'"): return phones(word[:-1] + "g")
    raise SystemExit(f"no pronunciation for {word!r}: add it to SPELL")


def word_frames(word):
    """Mouth shapes for one word, one entry per frame."""
    out = []
    for ph in phones(word):
        base, stress = re.match(r"([A-Z]+)(\d?)", ph).groups()
        vs = VIS[base]
        if stress:                                    # vowel: 2 frames, 3 if stressed; a glide gets 1
            n = 3 if stress == "1" else 2
            out += [vs[0]] * (n - (len(vs) > 1)) + vs[1:]
        else: out += vs
    for i, v in enumerate(out):                       # fill unseen consonants from the neighbours
        if v is None: out[i] = out[i - 1] if i and out[i - 1] else next((u for u in out[i:] if u), "eh")
    return out


def timeline_for(text):
    bot = ["neutral"] * 10; top = ["neutral"] * 10; last_blink = -99
    def blink():
        nonlocal last_blink
        if len(top) - last_blink > 24 and len(top) >= 3:
            top[-3:] = ["half", "blink", "half"]; last_blink = len(top)
    for line in [l.strip() for l in text.splitlines() if l.strip()]:
        for tok in re.findall(r"[\^*]?[\w'’]+[*]?|,", line.replace("’", "'")):
            if tok == ",":
                bot += ["neutral"] * 2; top += [top[-1] if top[-1] in ("raise", "frown") else "neutral"] * 2
                continue
            mood = "raise" if tok.startswith("*") else "frown" if tok.startswith("^") else "neutral"
            w = tok.strip("*^").lower()
            fr = [f for part in SPELL.get(w, w).split() for f in word_frames(part)]
            bot += fr; top += [mood] * len(fr)
        bot += ["neutral"] * 5; top += ["neutral"] * 5; blink()
    bot += ["smile"] * 18 + ["neutral"] * 6; top += ["squint"] * 16 + ["neutral"] * 8
    top[-6:-3] = ["half", "blink", "half"]
    return top, bot


if __name__ == "__main__":
    text = open(sys.argv[1]).read()
    gif = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "speak.gif")
    top, bot = timeline_for(text)
    C.timeline = lambda: (top, bot)
    labels, dst, *_ = C.build(stop_after=1, delay=0)
    draw = C.bench("wait 2500\npress AC\nwait 500\n", labels, dst)
    C.DELAY = max(1, min(255, round((910000 / C.FPS - draw) / (20 * 256))))
    ok = True
    for n in range(0, len(top), max(1, len(top) // 5)):
        labels, dst, *_ = C.build(stop_after=n, delay=0)
        shot = os.path.join(C.ROOT, "out", f"speak{n}.pgm")
        C.bench(f"wait 2500\npress AC\nwait {2000 + n * 12}\nscale 1\nshot {shot}\n", labels, dst)
        got = C.np.array(C.D.read_pgm(shot), bool); d = int((got != C.model(top[n], bot[n])).sum()); ok &= d == 0
        print(f"frame {n:3d} ({top[n]}/{bot[n]}): pixel diffs {d}")
    labels, dst, cs, ds, nh, runs = C.build()
    rec = os.path.join(C.ROOT, "out", "speak-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    ms = round(1000 / C.FPS)
    C.bench(f"wait 2500\npress AC\nwait 300\nrecord {rec} {ms}\nwait {int(len(top) * 1000 / C.FPS)}\nrecord off\n", labels, dst)
    from PIL import Image
    fr = sorted(os.listdir(rec))
    ims = [Image.fromarray(C.np.where(C.np.array(C.D.read_pgm(os.path.join(rec, f)), bool), 40, 200).astype(C.np.uint8))
           .resize((96 * 4, 64 * 4), Image.NEAREST) for f in fr]
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    print(f"code {cs} bytes, {nh} halves = {ds} bytes, {len(runs)} runs = {5 * len(runs)} bytes, "
          f"{len(top)} frames ({len(top) / C.FPS:.1f} s); all exact: {ok}; recorded {len(fr)} -> {gif}")

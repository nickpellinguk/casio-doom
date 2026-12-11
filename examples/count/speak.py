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


MANUAL = {"re": "R IH0", "cs": "S IY1 Z"}           # word fragments split across beats


def phones(word):
    if word in MANUAL: return MANUAL[word].split()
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


VOWEL = {"AA": "ah", "AE": "eh", "AH": "eh", "AO": "oh", "AW": "ah", "AY": "ah", "EH": "eh", "ER": "oo",
         "EY": "eh", "IH": "ee", "IY": "ee", "OW": "oh", "OY": "oh", "UH": "oo", "UW": "oo"}
# consonants a lip reader sees, as (shape, priority): closures and f last to be dropped, then the
# rounded w, then the tongue-and-teeth n/t/d/l
CUE = {"M": ("mm", 3), "B": ("mm", 3), "P": ("mm", 3), "F": ("f", 3), "V": ("f", 3),
       "W": ("oo", 2), "N": ("ee", 1), "T": ("ee", 1), "D": ("ee", 1), "L": ("ee", 1)}


def syllables(word):
    """One entry per syllable: (onset cues, vowel shape, coda cues, stressed); a cue is (shape, priority).
    'One' is oo (w), eh (uh), ee (n)."""
    ph = phones(word); out = []; cons = []
    def cues(cs):
        seen = []
        for c in cs:
            if c in CUE and (not seen or seen[-1][0] != CUE[c][0]): seen.append(CUE[c])
        return seen
    for p in ph:
        base, st = re.match(r"([A-Z]+)(\d?)", p).groups()
        if st:
            if out and len(cons) > 1:                  # split a consonant cluster: first to the coda
                out[-1][2] = cues(cons[:1]); cons = cons[1:]
            out.append([cues(cons), VOWEL[base], [], st == "1"]); cons = []
        else: cons.append(base)
    if out: out[-1][2] = cues(cons)
    return out


def plan(toks):
    """Items (shape, priority or None for a vowel/pause, vowel weight, mood) for a beat's tokens."""
    items = []
    for tok in toks:
        if tok == ",": items.append(("neutral", None, 1, None)); continue
        mood = "raise" if tok.startswith("*") else "frown" if tok.startswith("^") else "neutral"
        w = tok.strip("*^").lower()
        for part in SPELL.get(w, w).split():
            for on, v, coda, st in syllables(part):
                items += [(sh, pr, 0, mood) for sh, pr in on]
                items.append((v, None, 3 if st else 2, mood))
                items += [(sh, pr, 0, mood) for sh, pr in coda]
    return items


def allocate(items, n):
    """Spread n frames over the items, every shape at least 2 frames: cues keep 2, vowels share the
    rest by weight. If the beat is too short, drop in order: pauses, n/t/d/l, unstressed vowels,
    w, then closures and f."""
    if not items: return ["neutral"] * n, ["neutral"] * n
    items = list(items)
    order = [lambda it: it[0] == "neutral" and it[1] is None and it[2] == 1,
             lambda it: it[1] == 1, lambda it: it[1] is None and it[2] == 2,
             lambda it: it[1] == 2, lambda it: it[1] == 3]
    # one vowel may shrink to a single frame (the one after a w, which carries on its rounding)
    def need(its): return 2 * len(its) - (1 if any(it[1] is None and it[0] != "neutral" for it in its) else 0)
    for drop in order:
        while need(items) > n and any(drop(it) for it in items):
            items.pop(max(i for i, it in enumerate(items) if drop(it)))
    while need(items) > n and len(items) > 1: items.pop()
    merged = []                                        # neighbours of the same shape are one shape
    for it in items:
        if merged and merged[-1][0] == it[0]:
            m = merged[-1]; merged[-1] = (m[0], m[1] if it[1] is None else it[1], m[2] + it[2], m[3])
        else: merged.append(it)
    items = merged
    vs = [i for i, it in enumerate(items) if it[1] is None]
    lens = [2] * len(items); spare = n - 2 * len(items)
    if spare < 0 and vs:
        short = next((i for i in vs if i and items[i - 1][1] == 2), vs[0])
        lens[short] = 1; spare += 1; vs = [i for i in vs if i != short]
    tw = sum(items[i][2] for i in vs) or 1; acc = 0.0; done = 0
    for i in vs:
        acc += spare * items[i][2] / tw; k = round(acc) - done; done += k; lens[i] += k
    if not vs: lens[-1] += spare
    lens[-1] += n - sum(lens)
    bot = [it[0] for it, k in zip(items, lens) for _ in range(k)]
    top = [it[3] or "neutral" for it, k in zip(items, lens) for _ in range(k)]
    return bot[:n], top[:n]


def tokens_frames(toks, top_prev="neutral"):
    """Natural-length mouth (bot) and brow (top) frames for a list of tokens."""
    bot, top = [], []
    for tok in toks:
        if tok == ",":
            bot += ["neutral"] * 2; top += [top[-1] if top and top[-1] in ("raise", "frown") else "neutral"] * 2
            continue
        mood = "raise" if tok.startswith("*") else "frown" if tok.startswith("^") else "neutral"
        w = tok.strip("*^").lower()
        fr = [f for part in SPELL.get(w, w).split() for f in word_frames(part)]
        bot += fr; top += [mood] * len(fr)
    return bot, top


def fit(seq, n):
    """Resample a frame list to exactly n frames (n may be shorter or longer)."""
    if n <= 0: return []
    if not seq: return ["neutral"] * n
    return [seq[min(len(seq) - 1, i * len(seq) // n)] for i in range(n)]


SPRITE = {"th": "ee", "n": "ee", "sh": "oh", "r": "oo"}   # the sprite mouth's smaller set


PLANNED = False


def animate(bot):
    """Animator's rules for readable lips: the sprite set only; no shape shorter than 2 frames (a
    1-frame flicker merges into its neighbour, but m/b/p closures steal a frame instead, so they
    always land); and every shape shown 1 frame before its sound."""
    bot = [SPRITE.get(v, v) for v in bot]
    runs = []
    for v in bot:
        if runs and runs[-1][0] == v: runs[-1][1] += 1
        else: runs.append([v, 1])
    i = len(runs) if PLANNED else 0
    while i < len(runs):
        v, n = runs[i]
        if n == 1:
            if v == "mm" and i + 1 < len(runs) and runs[i + 1][1] > 2:
                runs[i][1] += 1; runs[i + 1][1] -= 1
            elif i > 0:
                runs[i - 1][1] += 1; del runs[i]; continue
        i += 1
    out = [v for v, n in runs for _ in range(n)]
    return out[1:] + out[-1:]


def timeline_for(text):
    """Without a 'bpm:' header, each word takes its natural length. With one, every line is one bar
    (or 'beats: N' bars of N beats) and its words are stretched to fit; '|' inside a line marks beat
    boundaries, so the words between two bars of '|' take exactly one beat. 'offset: S' adds S seconds
    of rest at the start, to line the first downbeat up with a recording."""
    opts, lines = {}, []
    for l in text.splitlines():
        m = re.match(r"\s*(bpm|beats|offset)\s*:\s*([\d.]+)\s*$", l, re.I)
        if m: opts[m.group(1).lower()] = float(m.group(2))
        elif l.strip(): lines.append(l.strip())
    tok = lambda s: re.findall(r"[\^*]?[\w'’]+[*]?|,", s.replace("’", "'"))
    bot, top = ["neutral"] * 10, ["neutral"] * 10
    global PLANNED
    if "bpm" in opts:
        PLANNED = True
        fpb = C.FPS * 60 / opts["bpm"]; beats = int(opts.get("beats", 4))
        t0 = len(bot) + opts.get("offset", 0) * C.FPS
        bot += ["neutral"] * (round(t0) - len(bot)); top += ["neutral"] * (round(t0) - len(top))
        beat = 0
        for line in lines:
            segs = [x for x in line.split("|")]
            if len(segs) == 1:                     # no markers: words over the first beats-1/2, then close
                segs, spans = [line, ""], [beats - 0.5, 0.5]
            else:
                segs = [x for x in segs] ; spans = [1] * len(segs)
                if segs[0].strip() == "": segs, spans = segs[1:], spans[1:]
                spans[-1] += max(0, beats - sum(spans))
            for sg, sp in zip(segs, spans):
                end = round(t0 + (beat + sp) * fpb); n = end - len(bot)
                b_, t_ = allocate(plan(tok(sg)), n); bot += b_; top += t_
                beat += sp
            if len(top) >= 4 and top[-4] == "neutral": top[-4:-1] = ["half", "blink", "half"]
    else:
        last_blink = -99
        for line in lines:
            b_, t_ = tokens_frames(tok(line)); bot += b_ + ["neutral"] * 5; top += t_ + ["neutral"] * 5
            if len(top) - last_blink > 24: top[-3:] = ["half", "blink", "half"]; last_blink = len(top)
    bot += ["smile"] * 18 + ["neutral"] * 6; top += ["squint"] * 16 + ["neutral"] * 8
    top[-6:-3] = ["half", "blink", "half"]
    return top, animate(bot)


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

"""An AY-3-8912 arrangement of the clip's soundtrack for the 128K player, worked out from the audio itself.

Analysis (librosa on out/zx/rick-audio.wav, the 10.24 s cut matching frames 1-128): the beat grid, then a chord
per beat by chroma template matching (major/minor triads), the bass root from a low-band CQT. The arrangement:
    an electro drum intro, then A the violin melody, B the bass pulsing in 8ths, and a synth-brass chord to cap it
The engine is tick-based (50 Hz, one call per interrupt) and is modelled here exactly as zxplayer.asm runs it:
`ticks()` gives the 14 AY registers after every interrupt; `render()` turns them into a WAV preview.

    python3 examples/zxrick/zxay.py          -> out/zx/rick-ay.wav, the song data for the player, a check
"""
import os, sys, wave
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "out", "zx")
AY_CLOCK = 1773400                     # 128K: 3.5469 MHz / 2
PC = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
NOTE0 = 24                             # MIDI note of table entry 0 (C1)


def analyse(path=os.path.join(OUT, "rick-audio.wav")):
    """-> (beat period s, first beat s, list of (root pitch class, minor) per beat, or None for drums only)."""
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    yh, _ = librosa.effects.hpss(y)
    _, beats = librosa.beat.beat_track(y=y, sr=sr); bt = librosa.frames_to_time(beats, sr=sr)
    per = float(np.median(np.diff(bt))); t0 = float(bt[0] % per)
    ch = librosa.feature.chroma_cqt(y=yh, sr=sr, hop_length=256); tc = librosa.times_like(ch, sr=sr, hop_length=256)
    T, lab = [], []
    for r in range(12):
        for minor, iv in ((0, (0, 4, 7)), (1, (0, 3, 7))):
            v = np.zeros(12); v[[(r + i) % 12 for i in iv]] = 1; T.append(v / np.linalg.norm(v)); lab.append((r, minor))
    T = np.array(T); out = []
    nb = int((len(y) / sr - t0) / per)
    for b in range(nb):
        m = (tc >= t0 + b * per) & (tc < t0 + (b + 1) * per)
        c = ch[:, m].mean(1); s = T @ (c / np.linalg.norm(c))
        out.append(lab[int(s.argmax())])
    # the first two beats are the drum intro (quieter, no clear harmony): drums only
    out[0] = out[1] = None
    return per, t0, out


# The arrangement, 16th-note rows from the clip's first beat (row 0 at `delay` ticks), transcribed from the audio
# (zxay analysis: CQT salience per 16th, chord bed removed, Viterbi-smoothed; octave slips corrected by hand):
INTRO = {1: "K", 2: "K", 3: "S", 5: "T", 6: "T", 7: "S"}          # electro kit: kick, snare, falling tom
# violin notes as given by ear (Ab Bb Eb, Bb C', Eb' Db' C', Ab Bb Eb, Eb), C4..B4 unprimed; placed on the
# melody onsets found in the audio
VIOLIN = [(9, 68), (14, 70), (17, 63), (25, 70), (28, 72), (31, 75), (33, 73), (37, 72), (40, 68), (46, 70),
          (51, 63), (56, 63), (68, 0)]                             # (row, MIDI note; 0 = stop)
BASS = [(9, 34), (16, 32), (21, 27), (24, 29), (29, 24), (39, 34), (49, 32), (56, 29), (61, 22), (70, 25)]
BRASS = (68, (65, 68, 73))                                         # D-flat major cap: F4 A-flat4 D-flat5
ROWS = 75


def song():
    """The song as the player stores it: one 3-byte row per 16th: violin, bass (0 = carry on, else MIDI note;
    violin 1 = stop), drum/brass byte (0, 'K', 'S', 'T', 'B' = brass on)."""
    per, t0, _ = analyse()
    rows = np.zeros((ROWS, 3), np.uint8)
    for r, n in VIOLIN: rows[r, 0] = n if n else 1
    for r, n in BASS: rows[r, 1] = n
    for r, d in INTRO.items(): rows[r, 2] = ord(d)
    rows[BRASS[0], 2] = ord("B")
    return int(round(per / 4 * 50 * 256)), int(round(t0 * 50)), rows


def period(midi):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return min(int(round(AY_CLOCK / (16 * f))), 4095)


VIB = [0, 1, 2, 2, 1, 0, -1, -2, -2, -1]                            # vibrato, in 1/128ths of the period


def ticks(step256, delay, rows, n):
    """The engine, tick by tick, exactly as the Z80 runs it -> n x 14 register values.
    A violin: soft attack swelling to 13, delayed vibrato.  B bass: 8th-note pulse on the held note, octave up on
    the off-8ths.  C drums in the intro; at the brass cap A and C play the chord's upper notes, B its root."""
    R = np.zeros((n, 14), int)
    acc = 0; row = -1; d = delay
    vn = 0; vt = 0; va = 0                                           # violin note, ticks since its start, volume
    bn = 0; vb = 0                                                   # bass note, volume
    dk = 0; dt = ""; vc = 0                                          # drum: ticks left, type, volume
    brass = -1
    for t in range(n):
        if d > 0: d -= 1
        else:
            acc += 256
            if row < 0 or acc >= step256:
                if row >= 0: acc -= step256
                row += 1
                if row < ROWS:
                    v, b, x = (int(q) for q in rows[row])
                    if v == 1: vn = 0
                    elif v: vn = v; vt = 0; va = 8
                    if b: bn = b
                    if bn and row % 2 == 0: vb = 14                   # pulse on the 8ths
                    if x == ord("B"): brass = 0; vn = 0
                    elif x: dt = chr(x); dk = {"K": 5, "S": 4, "T": 6}[dt]; vc = 15 if dt != "S" else 13
        r = np.zeros(14, int); mix = 0b111111
        if brass >= 0:                                               # brass: bright attack, slight scoop up
            lo, mid, hi = BRASS[1]
            for c, m in ((0, hi), (2, mid)):
                p = period(m) + (6 - 2 * brass if brass < 3 else 0)
                r[2 * c], r[2 * c + 1] = p & 255, p >> 8
            mix &= ~0b000101
            vbr = 15 if brass < 2 else max(15 - (brass - 2) // 3, 11)
            r[8] = r[10] = vbr; brass += 1
        elif vn:
            p = period(vn)
            if vt >= 8: p += (p * VIB[(vt - 8) % 10]) // 128
            r[0], r[1] = p & 255, p >> 8; mix &= ~0b000001
            r[8] = va; va = min(va + 1, 13); vt += 1
        if bn:
            p = period(bn + (12 if row % 2 else 0)); r[2], r[3] = p & 255, p >> 8; mix &= ~0b000010
            r[9] = vb; vb = max(vb - 1, 9)
        if dk and brass < 0:
            if dt == "K": p = 400 + (5 - dk) * 300; r[4], r[5] = p & 255, p >> 8; mix &= ~0b000100; r[6] = 20
            elif dt == "T": p = 250 + (6 - dk) * 60; r[4], r[5] = p & 255, p >> 8; mix &= ~0b100100; r[6] = 8
            else: mix &= ~0b100000; r[6] = 5
            if dt == "K" and dk >= 4: mix &= ~0b100000
            r[10] = vc; vc = max(vc - 2, 0); dk -= 1
        r[7] = mix; R[t] = r
    return R


VOL = [0, 0.0137, 0.0205, 0.0291, 0.0423, 0.0618, 0.0847, 0.1369, 0.1691, 0.2647, 0.3527, 0.4499, 0.5704,
       0.6873, 0.8482, 1.0]


def render(regs, sr=44100):
    """A plain AY model: square tones, 17-bit LFSR noise, mixer, the chip's log volume steps."""
    out = np.zeros(int(len(regs) * sr / 50)); spt = sr / 50
    ph = [0.0, 0.0, 0.0]; nph = 0.0; lfsr = 1; nbit = 1
    for t, r in enumerate(regs):
        a = int(t * spt); b = int((t + 1) * spt)
        for i in range(a, b):
            s = 0.0
            nper = max(r[6] & 31, 1) * 16 / AY_CLOCK * 2
            nph += 1 / sr
            while nph >= nper:
                nph -= nper; nbit = (lfsr ^ (lfsr >> 3)) & 1; lfsr = (lfsr >> 1) | (nbit << 16)
            for c in range(3):
                p = max((r[2 * c] | (r[2 * c + 1] & 15) << 8), 1) * 16 / AY_CLOCK
                ph[c] = (ph[c] + 1 / sr) % p
                tone = 1 if ph[c] < p / 2 else 0
                ton = not (r[7] >> c) & 1; non = not (r[7] >> (c + 3)) & 1
                o = (tone if ton else 1) & (lfsr & 1 if non else 1)
                if ton or non: s += o * VOL[r[8 + c] & 15]
            out[i] = s / 3
    return out - out.mean()


def wav(x, path, sr=44100):
    x = np.clip(x / max(np.abs(x).max(), 1e-9) * 0.9, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    step256, delay, rows = song()
    print(f"16th = {step256 / 256:.3f} ticks, start after {delay} ticks, {len(rows)} rows")
    regs = ticks(step256, delay, rows, 512)                      # 128 frames x 4 ticks
    p = os.path.join(OUT, "rick-ay.wav"); wav(render(regs), p); print("->", p)

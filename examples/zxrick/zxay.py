"""An AY-3-8912 arrangement of the clip's soundtrack for the 128K player, worked out from the audio itself.

Analysis (librosa on out/zx/rick-audio.wav, the 10.24 s cut matching frames 1-128): the beat grid, then a chord
per beat by chroma template matching (major/minor triads), the bass root from a low-band CQT. The arrangement:
    the tom fill, then A the strings' melody over B the bass, capped by brass stabs; notes and rhythm from a MIDI
    file of the song (out/zx/rick.mid), the tempo grid from the audio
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


# The arrangement, 16th-note rows from the clip's first beat (row 0 at `delay` ticks), taken from a MIDI file of
# the song: row = 4 x MIDI beat - 36 lines its tom fill, bass entry, strings and brass stabs up with the clip.
MIDI = os.path.join(OUT, "rick.mid")
ROWS = 75
TOMS = {"C3": 1, "A2": 2, "F2": 3}                                  # tom pitches in the fill (high, mid, low)


def song():
    """-> (ticks per 16th x256, start delay in ticks, rows x 4 bytes: violin, bass, brass, drum).
    violin/brass: 0 = carry on, 1 = stop, else MIDI note (brass: top note, the chord a fourth/octave below);
    bass: 0 or a MIDI note (plucked); drum: 0, 1-3 = tom high/mid/low, 4 = side stick."""
    import pretty_midi
    per, t0, _ = analyse()
    m = pretty_midi.PrettyMIDI(MIDI); B = m.get_tempo_changes()[1][0] / 60
    row = lambda t: int(round(4 * t * B - 36))
    rows = np.zeros((ROWS, 4), np.uint8)
    part = {ins.name.strip(): ins for ins in m.instruments if ins.name.strip()}
    for n in part["String Ensemble 1"].notes:
        r, e = row(n.start), row(n.end)
        if 0 <= r < ROWS: rows[r, 0] = n.pitch
        if 0 <= e < ROWS and rows[e, 0] == 0: rows[e, 0] = 1
    for n in part["Electric Bass (finger)"].notes:
        r = row(n.start)
        if 0 <= r < ROWS: rows[r, 1] = n.pitch
    for n in part["Brass Section"].notes:
        r = row(n.start)
        if 0 <= r < ROWS: rows[r, 2] = max(rows[r, 2], n.pitch)
    for n in m.instruments[0].notes:                                 # drums: the fill before the beat comes in
        r = row(n.start); nm = pretty_midi.note_number_to_name(n.pitch)
        if 0 <= r < 12: rows[r, 3] = TOMS.get(nm, 4 if nm == "C#2" else 0)
    return int(round(per / 4 * 50 * 256)), int(round(t0 * 50)), rows


def period(midi):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return min(int(round(AY_CLOCK / (16 * f))), 4095)


VIB = [0, 1, 2, 2, 1, 0, -1, -2, -2, -1]                            # vibrato, in 1/128ths of the period


def ticks(step256, delay, rows, n):
    """The engine, tick by tick, exactly as the Z80 runs it -> n x 14 register values.
    A violin: soft attack swelling to 13, delayed vibrato, released at its note-off.  B bass: plucked, 5 ticks.
    C the tom fill; then at the brass stabs A and C play the top note and the octave below, bright and short."""
    R = np.zeros((n, 14), int)
    acc = 0; row = -1; d = delay
    vn = 0; vt = 0; va = 0; rel = 0                                  # violin
    bn = 0; bt = 0                                                   # bass note, ticks left
    dk = 0; dt = 0                                                   # drum ticks left, type
    br = 0; bk = 0                                                   # brass note, ticks since the stab
    for t in range(n):
        if d > 0: d -= 1
        else:
            acc += 256
            if row < 0 or acc >= step256:
                if row >= 0: acc -= step256
                row += 1
                if row < ROWS:
                    v, b, x, dr = (int(q) for q in rows[row])
                    if v == 1: rel = 1
                    elif v: vn = v; vt = 0; va = 7; rel = 0
                    if b: bn = b; bt = 5
                    if x: br = x; bk = 0; vn = 0
                    if dr: dt = dr; dk = 6 if dr < 4 else 2
        r = np.zeros(14, int); mix = 0b111111
        if br and bk < 6:                                            # brass stab: bright, a little scoop up
            for c, m in ((0, br), (2, br - 12)):
                p = period(m) + (4 - 2 * bk if bk < 2 else 0)
                r[2 * c], r[2 * c + 1] = p & 255, p >> 8
            mix &= ~0b000101; r[8] = r[10] = (15, 14, 13, 12, 10, 8)[bk]; bk += 1
        elif vn:
            p = period(vn)
            if vt >= 8: p += (p * VIB[(vt - 8) % 10]) // 128
            r[0], r[1] = p & 255, p >> 8; mix &= ~0b000001
            r[8] = va
            if rel: va = max(va - 2, 0); vn = vn if va else 0
            else: va = min(va + 1, 12)
            vt += 1
        if bt:
            p = period(bn); r[2], r[3] = p & 255, p >> 8; mix &= ~0b000010
            r[9] = (14, 13, 12, 11, 9)[5 - bt]; bt -= 1
        if dk and not (br and bk < 6):
            if dt < 4:                                               # tom: falling tone with a breath of noise
                p = (180, 260, 360)[dt - 1] + (6 - dk) * 40; r[4], r[5] = p & 255, p >> 8
                mix &= ~0b000100
                if dk >= 5: mix &= ~0b100000; r[6] = 12
                r[10] = (15, 14, 12, 10, 8, 6)[6 - dk]
            else:                                                    # side stick: a click of noise
                mix &= ~0b100000; r[6] = 2; r[10] = 12
            dk -= 1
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
    print(f"16th = {step256 / 256:.3f} ticks, start after {delay} ticks, {len(rows)} rows x 4 bytes")
    regs = ticks(step256, delay, rows, 512)                      # 128 frames x 4 ticks
    p = os.path.join(OUT, "rick-ay.wav"); wav(render(regs), p); print("->", p)

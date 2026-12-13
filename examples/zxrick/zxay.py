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
BRASS_ARP = [0, -5, -17]                                         # set from the MIDI by song()
KIT = {"C2": 5, "D2": 6, "D#2": 6, "F#2": 7, "A#2": 8}        # kick, snare (and clap), hat, open hat
TOMS = {"C3": 1, "A2": 2, "F2": 3}                                  # tom pitches in the fill (high, mid, low)


def song():
    """-> (ticks per 16th x256, start delay in ticks, rows x 4 bytes: violin, bass, brass, drum).
    violin/brass: 0 = carry on, 1 = stop, else MIDI note (brass: top note, the chord a fourth/octave below);
    bass: 0 or a MIDI note (plucked); drum: 0, 1-3 = tom high/mid/low, 4 = side stick, 5 kick, 6 snare,
    7 closed hat, 8 open hat, 9 kick and snare."""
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
    chord = {}
    for n in part["Brass Section"].notes:
        r = row(n.start)
        if 0 <= r < ROWS: rows[r, 2] = max(rows[r, 2], n.pitch); chord.setdefault(r, set()).add(n.pitch)
    if chord:                                                        # the stab's chord, as offsets from its top note
        c = sorted(chord[min(chord)], reverse=True); BRASS_ARP[:] = [p - c[0] for p in c]
    for n in m.instruments[0].notes:                                 # drums: the tom fill, then the kit
        r = row(n.start); nm = pretty_midi.note_number_to_name(n.pitch)
        if not 0 <= r < ROWS: continue
        if r < 12: rows[r, 3] = TOMS.get(nm, 4 if nm == "C#2" else 0)
        else:
            k = KIT.get(nm, 0); o = rows[r, 3]
            if {k, o} == {5, 6} or (k in (5, 6) and o == 9): rows[r, 3] = 9  # kick and snare together
            elif k and (not o or k < o): rows[r, 3] = k                 # else kick over snare over hats
    return int(round(per / 4 * 50 * 256)), int(round(t0 * 50)), rows


def period(midi):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return min(int(round(AY_CLOCK / (16 * f))), 4095)


VIB = [0, 1, 2, 2, 1, 0, -1, -2, -2, -1]                            # vibrato shape, scaled by its depth (0-4)/4/128


def ticks(step256, delay, rows, n):
    """The engine, tick by tick, exactly as the Z80 runs it -> n x 15: the 14 AY registers, and 1 where register 13
    (envelope shape) is written that tick, which restarts the envelope.
    A+C violin, an octave below the MIDI: C doubles A two period units flat (a chorus), A alone gets a light vibrato
    that fades in; notes swell in slowly, change pitch cleanly; released at their note-off.
    B buzz bass: the hardware envelope as a repeating sawtooth at the note's pitch, a tick of noise to pluck it.
    Drums: the tom fill, then the MIDI's kit, each hit borrowing C
    (the violin's double) for 1-3 ticks. Brass stabs: the chord's top two notes held on A and C, no
    arpeggio; a one-tick blat and breath, punchy volume, a fall on the last stab."""
    R = np.zeros((n, 15), int)
    acc = 0; row = -1; d = delay
    vn = 0; vt = 0; va = 0; rel = 0; pv = 0; gl = 0; gfrom = 0     # violin: note, ticks, volume, release, period, glide
    bn = 0; bt = 0; bk = 0                                           # bass: note, gate ticks left, ticks since pluck
    dk = 0; dt = 0
    br = 0; bk2 = 0; blen = 0; last = False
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
                    elif v:
                        gfrom = pv if vn and not rel else 0          # legato: glide from the sounding note
                        vn = v - 12; vt = 0; gl = 0                    # no glide: it sounded like a theremin
                        if not gfrom: va = 4
                        rel = 0
                    if b: bn = b; bt = 5; bk = 0
                    if x:
                        br = x; bk2 = 0; vn = 0
                        later = [q for q in range(row + 1, ROWS) if rows[q, 2]]
                        last = not later; blen = 16 if last else min(later[0] - row, 2) * 6 // 2 + 3
                    if dr: dt = dr; dk = (6, 6, 6, 2, 3, 3, 1, 2, 4)[dr - 1]
        r = np.zeros(15, int); mix = 0b111111
        if br and bk2 < blen:                                        # brass stab
            k = bk2
            scoop = 5 if k == 0 else 0                               # a hint of blat: one tick a third of a semitone flat
            fall = (k - 6) * 3 if last and k >= 6 else 0              # a fall-off on the last stab
            pa = period(br + BRASS_ARP[1] if len(BRASS_ARP) > 1 else br)   # A: the chord's second note, held
            pa += pa * (scoop + fall) // 256
            pc = period(br); pc += pc * (scoop + fall) // 256         # C: the top note
            r[0], r[1] = pa & 255, pa >> 8; r[4], r[5] = pc & 255, pc >> 8
            mix &= ~0b000101
            if k == 0: mix &= ~0b100000; r[6] = 1                     # a short bright breath on the attack
            vol = (15, 15, 14, 13, 13, 12)[k] if k < 6 else max(12 - (k - 6), 0)
            r[8] = r[10] = vol; bk2 += 1
        elif vn:
            p = period(vn)
            if gl: p = gfrom + (p - gfrom) * (4 - gl) // 4; gl -= 1    # portamento
            pv = p
            depth = min(max(vt - 10, 0) // 6, 2)                      # a light vibrato, fading in late
            pa = p + (p * VIB[vt % 10] * depth) // 512
            r[0], r[1] = pa & 255, pa >> 8
            r[4], r[5] = (p + 2) & 255, (p + 2) >> 8                  # the double, a touch flat
            mix &= ~0b000101
            r[8] = va; r[10] = max(va - 1, 0)
            if rel:
                va = max(va - 2, 0)
                if not va: vn = 0
            elif vt % 2: va = min(va + 1, 12)                         # a slow bow
            vt += 1
        if bt:                                                       # buzz bass
            ep = min(int(round(AY_CLOCK / (256 * 440.0 * 2 ** ((bn - 69) / 12)))), 65535)
            r[11], r[12] = ep & 255, ep >> 8
            if bk == 0: r[13] = 8; r[14] = 1; mix &= ~0b010000; r[6] = 3   # restart the saw; a tick of noise
            else: r[13] = 8
            r[9] = 16; bt -= 1; bk += 1
        if dk and not (br and bk2 < blen):                           # drums borrow C for a tick or three
            if dt < 4:                                               # tom: falling tone with a breath of noise
                p = (180, 260, 360)[dt - 1] + (6 - dk) * 40; r[4], r[5] = p & 255, p >> 8
                mix &= ~0b000100; mix |= 0b100000
                if dk >= 5: mix &= ~0b100000; r[6] = 12
                r[10] = (15, 14, 12, 10, 8, 6)[6 - dk]
            elif dt == 5:                                            # kick: a fast falling thump
                p = (300, 600, 1000)[3 - dk]; r[4], r[5] = p & 255, p >> 8
                mix &= ~0b000100; mix |= 0b100000
                if dk == 3: mix &= ~0b100000; r[6] = 20
                r[10] = (15, 13, 10)[3 - dk]
            elif dt == 9:                                            # kick then snare: a thump into the noise
                if dk == 4: p = 400; r[4], r[5] = p & 255, p >> 8; mix &= ~0b100100; r[6] = 20; r[10] = 15
                else: mix &= ~0b100000; mix |= 0b000100; r[6] = 6; r[10] = (14, 11, 8)[3 - dk]
            elif dt == 6:                                            # snare: noise with a tone crack
                mix &= ~0b100000
                if dk == 3: p = 220; r[4], r[5] = p, 0; mix &= ~0b000100
                else: mix |= 0b000100
                r[6] = 6; r[10] = (14, 11, 8)[3 - dk]
            else:                                                    # side stick, hats: a click of fine noise
                mix &= ~0b100000; mix |= 0b000100; r[6] = 1 if dt != 4 else 2
                r[10] = {4: 12, 7: 9, 8: 10 if dk == 2 else 7}[dt]
            dk -= 1
        r[7] = mix; R[t] = r
    return R


VOL = [0, 0.0137, 0.0205, 0.0291, 0.0423, 0.0618, 0.0847, 0.1369, 0.1691, 0.2647, 0.3527, 0.4499, 0.5704,
       0.6873, 0.8482, 1.0]


def render(regs, sr=44100):
    """A plain AY model: square tones, 17-bit LFSR noise, the envelope generator (shapes 8-15), mixer, the chip's
    log volume steps. A channel with tone and noise both off outputs its volume (how the envelope is heard)."""
    out = np.zeros(int(len(regs) * sr / 50)); spt = sr / 50
    ph = [0.0, 0.0, 0.0]; nph = 0.0; lfsr = 1; eph = 0.0; estep = 0; shape = 8
    for t, r in enumerate(regs):
        if r[14]: estep = 0; eph = 0.0; shape = r[13]
        a = int(t * spt); b = int((t + 1) * spt)
        nper = max(r[6] & 31, 1) * 16 / AY_CLOCK * 2
        eper = max(r[11] | r[12] << 8, 1) * 16 / AY_CLOCK       # one of the envelope's 16 steps per cycle
        for i in range(a, b):
            nph += 1 / sr
            while nph >= nper:
                nph -= nper; nbit = (lfsr ^ (lfsr >> 3)) & 1; lfsr = (lfsr >> 1) | (nbit << 16)
            eph += 1 / sr
            while eph >= eper: eph -= eper; estep += 1
            cyc, pos = divmod(estep, 16)
            att = shape & 4; alt = shape & 2
            down = not att if not (alt and cyc % 2) else bool(att)
            if not (shape & 8) and cyc: lvl = 0
            elif shape in (9, 15) and cyc: lvl = 0
            elif shape in (11, 13) and cyc: lvl = 15
            else: lvl = 15 - pos if down else pos
            s = 0.0
            for c in range(3):
                p = max((r[2 * c] | (r[2 * c + 1] & 15) << 8), 1) * 16 / AY_CLOCK
                ph[c] = (ph[c] + 1 / sr) % p
                tone = 1 if ph[c] < p / 2 else 0
                ton = not (r[7] >> c) & 1; non = not (r[7] >> (c + 3)) & 1
                o = (tone if ton else 1) & (lfsr & 1 if non else 1)
                v = lvl if r[8 + c] & 16 else r[8 + c] & 15
                s += o * VOL[v]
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

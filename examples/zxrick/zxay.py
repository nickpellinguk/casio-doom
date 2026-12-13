"""An AY-3-8912 arrangement of the clip's soundtrack for the 128K player, worked out from the audio itself.

Analysis (librosa on out/zx/rick-audio.wav, the 10.24 s cut matching frames 1-128): the beat grid, then a chord
per beat by chroma template matching (major/minor triads), the bass root from a low-band CQT. The arrangement:
    A  the chord as a fast 50 Hz arpeggio, stabbed on every 8th and decaying
    B  bass on the chord's root, bouncing an octave on the off-8ths
    C  drums: kick (falling tone + noise) on the beat, snare (noise) on the back-beat, hats (short noise) on 8ths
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


def song():
    """The song as the player stores it: ticks per 16th (x256), the start delay in ticks, one byte per beat:
    0 = drums only, else 1 + root * 2 + minor."""
    per, t0, beats = analyse()
    step = per / 4 * 50                                          # ticks per 16th
    data = bytes(0 if b is None else 1 + b[0] * 2 + b[1] for b in beats)
    return int(round(step * 256)), int(round(t0 * 50)), data


def period(midi):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return int(round(AY_CLOCK / (16 * f)))


NOTES = [period(NOTE0 + i) for i in range(60)]                  # C1 .. B5


def ticks(step256, delay, data, n):
    """The engine, tick by tick, exactly as the Z80 runs it -> n x 14 register values."""
    regs = np.zeros((n, 14), int)
    acc = 0; row = -1; d = delay
    vA = vB = vC = 0; arp = 0; kick = 0; snare = 0
    beat = None
    for t in range(n):
        if d > 0: d -= 1
        else:
            acc += 256
            if acc >= step256 or row < 0:
                if row >= 0: acc -= step256
                row += 1
                bi = row // 4; ph = row % 4
                beat = data[bi] if bi < len(data) else 0
                if beat and ph % 2 == 0: vA = 12                  # stab on the 8ths
                if beat: vB = 14 if ph % 2 == 0 else 11
                if ph == 0: kick = 6; vC = 15                     # kick on every beat
                elif ph == 2: vC = 10 if bi % 2 else 6; snare = 3 if bi % 2 else 1   # snare on the back-beats, a hat else
        r = np.zeros(14, int)
        mix = 0b111111                                            # all off
        if beat:
            root, minor = (beat - 1) // 2, (beat - 1) % 2
            third = 3 if minor else 4
            arp = (arp + 1) % 3
            na = 36 + root + (0, third, 7)[arp]                   # around C4
            nb = 12 + root + (12 if row % 2 else 0)               # bass, C2 octave, bounced
            pa, pb = NOTES[na - NOTE0 + 24], NOTES[nb - NOTE0 + 24]
            r[0], r[1] = pa & 255, pa >> 8; r[2], r[3] = pb & 255, pb >> 8
            mix &= ~0b000011
        if kick:
            pc = 200 + (6 - kick) * 120; r[4], r[5] = pc & 255, pc >> 8; mix &= ~0b000100; mix &= ~0b100000
            r[6] = 31; kick -= 1
        elif snare:
            r[6] = 6; mix &= ~0b100000; snare -= 1
        r[7] = mix; r[8] = vA if beat else 0; r[9] = vB if beat else 0; r[10] = vC
        regs[t] = r
        vA = max(vA - 1, 0); vB = max(vB - 1, 6) if vB else 0; vC = max(vC - 2, 0)
    return regs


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
    step256, delay, data = song()
    print(f"16th = {step256 / 256:.3f} ticks, start after {delay} ticks, {len(data)} beats:",
          " ".join("-" if b == 0 else PC[(b - 1) // 2] + ("m" if (b - 1) % 2 else "") for b in data))
    regs = ticks(step256, delay, data, 512)                      # 128 frames x 4 ticks
    p = os.path.join(OUT, "rick-ay.wav"); wav(render(regs), p); print("->", p)

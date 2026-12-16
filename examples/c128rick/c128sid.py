"""A SID (6581) version of the start of the music, for the C64/C128 puppet sequence.

The arrangement is the Spectrum 128K one (examples/zxrick/zxay.py song(): notes and rhythm from the MIDI file of
the song, the tempo grid from the clip's own audio), so the two chips play the same rows of 16th notes:
    violin (strings), bass, brass stabs, drums (the tom fill, then kick, snare, hats).
What the SID does with them, where the AY had to fake it:
    voice 1  strings: pulse wave with its width swept (PWM, the SID string sound), a slow attack, light vibrato
    voice 2  bass: sawtooth through the low-pass filter, resonant, the cutoff snapping open on each pluck
    voice 3  drums: noise for snare and hats, a falling triangle/pulse thump for kick and toms
    brass stabs take voices 1 and 3: sawtooth chord, sharp attack, fast decay (the drums give way, as on the AY)
The engine is tick based (50 Hz, one call per frame, PAL) and returns the 25 SID registers per tick like a player
routine would write them; render() is a plain SID model (24-bit oscillators, the four waveforms, ADSR with the
chip's rate table, a state-variable filter) that turns them into a WAV preview.

    python3 examples/c128rick/c128sid.py     -> out/sid/rick-sid.wav (and the AY version beside it to compare)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zxrick"))
import zxay as AY

OUT = os.path.join(HERE, "..", "..", "out", "sid")
CLOCK = 985248                                                     # PAL C64 / C128 (in C64 mode) phi2
TRI, SAW, PUL, NOI = 0x10, 0x20, 0x40, 0x80
GATE = 1
ATT_MS = [2, 8, 16, 24, 38, 56, 68, 80, 100, 250, 500, 800, 1000, 3000, 5000, 8000]   # attack 0..F
DR_MS = [3 * a for a in ATT_MS]                                    # decay / release: three times as long


def freq(midi):
    return min(int(round(440.0 * 2 ** ((midi - 69) / 12) * (1 << 24) / CLOCK)), 65535)


def voice(R, v, f, pw, ctrl, ad, sr):
    b = 7 * v
    R[b], R[b + 1] = f & 255, f >> 8
    R[b + 2], R[b + 3] = pw & 255, pw >> 8 & 15
    R[b + 4], R[b + 5], R[b + 6] = ctrl, ad, sr


VIB = [0, 1, 2, 2, 1, 0, -1, -2, -2, -1]


def ticks(step256, delay, rows, n):
    """The player, tick by tick -> n x 25 SID registers."""
    R = np.zeros((n, 25), int)
    acc = 0; row = -1; d = delay
    vn = 0; vt = 0; vgate = 0                                       # strings: note, ticks, gate
    bn = 0; bt = 0; bk = 99                                         # bass: note, gate ticks left, ticks since pluck
    br = 0; bk2 = 0; blen = 0                                       # brass
    dt = 0; dk = 0; dn = 0                                          # drum: type, ticks left, ticks since hit
    for t in range(n):
        if d > 0: d -= 1
        else:
            acc += 256
            if row < 0 or acc >= step256:
                if row >= 0: acc -= step256
                row += 1
                if row < AY.ROWS:
                    v, b, x, dr = (int(q) for q in rows[row])
                    if v == 1: vgate = 0
                    elif v: vn = v - 12; vt = 0; vgate = 1
                    if b: bn = b; bt = 5; bk = 0
                    if x:
                        br = x; bk2 = 0; vn = 0
                        later = [q for q in range(row + 1, AY.ROWS) if rows[q, 2]]
                        blen = 40 if not later else min(later[0] - row, 2) * 3 + 3
                    if dr: dt = dr; dn = 0; dk = (5, 5, 5, 2, 4, 3, 1, 3, 4)[dr - 1]   # each hit ends before the next row: the gate drops, the envelope restarts
        r = np.zeros(25, int)
        brass = br and bk2 < blen
        if brass:                                                   # stab: saw chord on 1 and 3, gate held then cut
            g = GATE if bk2 < blen - 2 else 0
            voice(r, 0, freq(br + (AY.BRASS_ARP[1] if len(AY.BRASS_ARP) > 1 else 0)), 0, SAW | g, 0x08, 0x96)
            voice(r, 2, freq(br), 0, SAW | g, 0x08, 0x96)
            bk2 += 1
        elif vn:                                                    # strings: PWM pulse, slow bow, late vibrato
            p = freq(vn); depth = min(max(vt - 10, 0) // 6, 2)
            p += p * VIB[vt % 10] * depth // 1024
            pw = 0x800 + int(0x500 * np.sin(vt / 50 * 2 * np.pi * 0.7))   # the width sweeps slowly
            voice(r, 0, p, pw, PUL | vgate, 0x96, 0x59)          # sustain 5: under the bass
            vt += 1
        if bn:                                                      # bass: filtered saw, plucked
            voice(r, 1, freq(bn), 0, SAW | (GATE if bt else 0), 0x08, 0xF6)   # full sustain while held, release 6
            if bt: bt -= 1
            cut = 500 + max(0, 1000 - 150 * bk)                      # the filter snaps open on the pluck, closes
            r[21], r[22] = cut & 7, cut >> 3
            bk += 1
        r[23] = 0xA2                                                # resonance 10, voice 2 into the filter
        r[24] = 0x1F                                                # low-pass, volume 15
        if dk and not brass:                                        # drums on voice 3
            k = dn
            if dt <= 3:                                             # toms: a falling triangle
                f = freq((52, 47, 43)[dt - 1] - 2 * k); voice(r, 2, f, 0x600, (NOI if k == 0 else PUL) | GATE, 0x09, 0x00)
            elif dt == 4:                                           # side stick: a click of noise
                voice(r, 2, freq(100), 0, NOI | (GATE if k == 0 else 0), 0x00, 0x00)
            elif dt == 5:                                           # kick: pulse thump falling fast
                f = freq((40, 33, 28, 24)[min(k, 3)]); voice(r, 2, f, 0x800, (PUL if k == 0 else TRI) | GATE, 0x08, 0x00)
            elif dt in (6, 9):                                      # snare (kick and snare: a thump into it)
                if dt == 9 and k == 0: voice(r, 2, freq(36), 0x800, PUL | GATE, 0x08, 0x00)
                else: voice(r, 2, freq(84 if k <= 1 else 96), 0, NOI | GATE, 0x08, 0x00)
            else:                                                   # hats: high noise, short / open
                voice(r, 2, freq(118), 0, NOI | (GATE if k == 0 or dt == 8 else 0), 0x00, 0x06 if dt == 8 else 0x00)
            dk -= 1; dn += 1
        R[t] = r
    return R


def render(regs, sr=44100):
    """A plain SID model -> mono float samples."""
    n = len(regs); spt = sr / 50; N = int(n * spt)
    out = np.zeros(N); filt_in = np.zeros(N)
    rng = np.random.default_rng(1)
    for v in range(3):
        b = 7 * v; ph = 0.0; env = 0.0; state = "rel"; gate0 = 0; nz = 0.0; nlast = 0
        for t in range(n):
            r = regs[t]; a = int(t * spt); z = int((t + 1) * spt); m = z - a
            f = (r[b] | r[b + 1] << 8) * CLOCK / (1 << 24)
            pw = (r[b + 2] | (r[b + 3] & 15) << 8) / 4096 or 0.5
            ctrl = r[b + 4]; att = ATT_MS[r[b + 5] >> 4] / 1000; dec = DR_MS[r[b + 5] & 15] / 1000
            sus = (r[b + 6] >> 4) / 15; rel = DR_MS[r[b + 6] & 15] / 1000
            g = ctrl & 1
            if g and not gate0: state = "att"
            if not g: state = "rel"
            gate0 = g
            e = np.empty(m)
            for i in range(m):                                      # envelope, per sample
                if state == "att":
                    env += 1 / (att * sr)
                    if env >= 1: env = 1.0; state = "dec"
                elif state == "dec":
                    env = sus + (env - sus) * np.exp(-4 / (dec * sr))
                else:
                    env *= np.exp(-4 / (rel * sr))
                e[i] = env
            p = (ph + f / sr * np.arange(1, m + 1)) % 1.0
            cyc = np.floor(ph + f / sr * np.arange(1, m + 1))
            ph = p[-1]
            w = np.zeros(m); k = 0
            if ctrl & TRI: w += 1 - 4 * np.abs(p - 0.5); k += 1
            if ctrl & SAW: w += 2 * p - 1; k += 1
            if ctrl & PUL: w += np.where(p < pw, 1.0, -1.0); k += 1
            if ctrl & NOI:                                          # new random level 16 times a cycle
                steps = np.floor((cyc + p) * 16).astype(np.int64)
                vals = np.empty(m)
                for i in range(m):
                    if steps[i] != nlast: nlast = steps[i]; nz = rng.uniform(-1, 1)
                    vals[i] = nz
                w += vals; k += 1
            if k > 1: w /= k
            s = w * e
            if (regs[t][23] >> v) & 1: filt_in[a:z] += s
            else: out[a:z] += s
    lo = bp = 0.0; y = np.zeros(N)                                  # Chamberlin state-variable low-pass
    for t in range(n):
        r = regs[t]; a = int(t * spt); z = int((t + 1) * spt)
        fc = 30 + (r[21] & 7 | r[22] << 3) * 5.8                    # 11-bit cutoff -> roughly 30 Hz .. 12 kHz
        F = 2 * np.sin(np.pi * min(fc, sr / 6) / sr); Q = 1 - (r[23] >> 4) / 17
        for i in range(a, z):
            lo += F * bp; hi = filt_in[i] - lo - Q * bp; bp += F * hi; y[i] = lo
    x = (out + y) * (regs[:, 24].max() & 15) / 15
    return x - x.mean()


def loudness(regs):
    """RMS of each part on its own (strings, bass, drums and brass), the rest muted."""
    out = {}
    for name, keep in (("strings+brass", 0), ("bass", 1), ("drums+brass", 2)):
        r = regs.copy()
        for v in {0, 1, 2} - {keep}: r[:, 7 * v + 4] = 0
        r[:, 24] = 15; x = render(r); out[name] = round(float(np.sqrt((x ** 2).mean())), 3)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    step256, delay, rows = AY.song()
    print(f"16th = {step256 / 256:.3f} ticks, start after {delay} ticks, {len(rows)} rows")
    regs = ticks(step256, delay, rows, 512)                         # 128 frames x 4 ticks = 10.24 s
    print("loudness:", loudness(regs))
    p = os.path.join(OUT, "rick-sid.wav"); AY.wav(render(regs), p); print("->", p)

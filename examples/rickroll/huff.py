# Pack the 4x4 VQ stream from vq4.py with canonical Huffman block indices, then decode it back and check.
#   python3 examples/rickroll/huff.py out/shots/vq4-k512-to10-step1.pkl
# Stream:
#   codebook      K x 2 bytes (4x4 block, MSB = top-left)
#   code lengths  K x 4 bits (0 = unused entry); codes are canonical, so the decoder rebuilds them
#   per shot:     static index map  = block list against an all-zero map (96/4 x 16 blocks, row-major)
#                 per frame: header byte (bit0: 0 = static base, 1 = previous frame), then a block list
#                 skip and count code lengths, 256 x 4 bits each
#   block list:   Huffman pairs [skip][count] ... [skip][0], then the count indices, as one bit run padded to a byte
import sys, pickle, heapq, collections, numpy as np
D = pickle.load(open(sys.argv[1], "rb")); CB = D["cb"]; K = len(CB); MAXL = 15

def lengths(freq):                      # Huffman code lengths; Kraft-fixed if any exceed MAXL
    h = [(f, i, (s,)) for i, (s, f) in enumerate(freq.items())]; heapq.heapify(h); L = collections.Counter(); t = len(h)
    if len(h) == 1: return {h[0][2][0]: 1}
    while len(h) > 1:
        a, b = heapq.heappop(h), heapq.heappop(h)
        for s in a[2] + b[2]: L[s] += 1
        t += 1; heapq.heappush(h, (a[0] + b[0], t, a[2] + b[2]))
    assert max(L.values()) <= MAXL; return dict(L)
def canon(L):                           # symbol -> (code, len), ordered by (len, symbol)
    code, prev, C = 0, 0, {}
    for s in sorted(L, key=lambda s: (L[s], s)):
        code <<= L[s] - prev; prev = L[s]; C[s] = (code, L[s]); code += 1
    return C

def spans(ch):                          # [(skip, idx_from, count)] as the cost model forms them
    i, n, out = 0, len(ch), []
    while True:
        s = 0
        while i < n and not ch[i] and s < 255: i += 1; s += 1
        if i >= n: out.append((s, i, 0)); return out
        j = i + 1 if not ch[i] else i    # a skip that saturated at 255 on an unchanged block: send it as a literal
        while j < n and j - i < 255 and (ch[j] or (j + 1 < n and ch[j + 1])): j += 1
        out.append((s, i, j - i)); i = j

lists = []                              # (prefix bytes, header?, idx array, spans)
for r in D["rec"]:
    if r[0] == "S": a = r[3]; lists.append((None, a, spans(a != 0)))
    else: _, n, ci, x, fa, ch = r; lists.append((bytes([ci | (x << 1)]), fa, spans(ch)))
freq = collections.Counter(int(idx[f + k]) for _, idx, sp in lists for _, f, c in sp for k in range(c))
C = canon(lengths(freq))
CS = canon(lengths(collections.Counter(s for _, _, sp in lists for s, f, c in sp)))   # skip lengths
CC = canon(lengths(collections.Counter(c for _, _, sp in lists for s, f, c in sp)))   # literal counts (0 = end)

out = bytearray(np.packbits(CB.astype(np.uint8), axis=1).tobytes())
ln = [C[s][1] if s in C else 0 for s in range(K)]
out += bytes((ln[i] << 4) | ln[i + 1] for i in range(0, K, 2))
for T in (CS, CC):
    l2 = [T[v][1] if v in T else 0 for v in range(256)]; out += bytes((l2[i] << 4) | l2[i + 1] for i in range(0, 256, 2))
hdr = len(out); bits_total = 0; run_bits = [0]
for pre, idx, sp in lists:
    if pre: out += pre
    acc = nb = 0
    for s, f, c in sp:
        for code, l in (CS[s], CC[c]):
            acc = (acc << l) | code; nb += l; run_bits[0] += l
            while nb >= 8: nb -= 8; out.append((acc >> nb) & 255)
    for s, f, c in sp:
        for k in range(c):
            code, l = C[int(idx[f + k])]; acc = (acc << l) | code; nb += l; bits_total += l
            while nb >= 8: nb -= 8; out.append((acc >> nb) & 255)
    if nb: out.append((acc << (8 - nb)) & 255)
open(sys.argv[1].replace(".pkl", ".bin"), "wb").write(out)

# ---- decoder, written the way the Casio would do it: canonical tables, one bit at a time ----
def decode(buf):
    p = 0; cb = np.unpackbits(np.frombuffer(buf[:2 * K], np.uint8).reshape(K, 2), axis=1); p = 2 * K
    def table(n):
        nonlocal p; L = []; [L.extend([b >> 4, b & 15]) for b in buf[p:p + n // 2]]; p += n // 2
        count = [0] * (MAXL + 1); [count.__setitem__(l, count[l] + 1) for l in L if l]
        return count, sorted((s for s in range(n) if L[s]), key=lambda s: (L[s], s))
    TI, TS, TC = table(K), table(256), table(256)
    def blocklist(base):
        nonlocal p; idx = base.copy(); runs = []; i = 0; pos = p * 8; ops = 0
        def get(T):
            nonlocal pos, ops; count, syms = T; code = first = index = 0
            for l in range(1, MAXL + 1):            # canonical decode: compare against the first code of each length
                code |= (buf[pos >> 3] >> (7 - (pos & 7))) & 1; pos += 1; ops += 1
                if code - first < count[l]: return syms[index + code - first]
                index += count[l]; first = (first + count[l]) << 1; code <<= 1
        while True:
            s = get(TS); c = get(TC); i += s
            if c == 0: break
            runs.append((i, c)); i += c
        for f, c in runs:
            for k in range(c): idx[f + k] = get(TI)
        p = (pos + 7) >> 3; return idx, ops
    frames = []; ops = []; prev = None; ri = 0
    for r in D["rec"]:
        if r[0] == "S": w = r[2]; st, _ = blocklist(np.zeros(16 * w // 4, int)); stimg = cb[st].reshape(16, w // 4, 4, 4).transpose(0, 2, 1, 3).reshape(64, w); prev = None; continue
        h = buf[p]; p += 1; x = h >> 1
        base = stimg[:, x:x + 96] if (h & 1) == 0 else prev
        bidx = base.reshape(16, 4, 24, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
        # the decoder works on pixels: unchanged blocks keep the base, stored blocks are drawn from the codebook
        idx, o = blocklist(np.full(384, -1)); ops.append(o)
        blk = np.where((idx >= 0)[:, None], cb[np.maximum(idx, 0)], bidx)
        prev = blk.reshape(16, 24, 4, 4).transpose(0, 2, 1, 3).reshape(64, 96).astype(bool); frames.append(prev)
    return frames, ops
fr, ops = decode(bytes(out))
ok = len(fr) == len(D["out"]) and all((a == b).all() for a, b in zip(fr, D["out"]))
print(f"{len(fr)} frames, {len(out)} B ({hdr} B codebook+lengths), Huffman index bits {bits_total // 8} B, skip/count bits {run_bits[0] // 8} B; round trip {'OK' if ok else 'MISMATCH'}")
print(f"bits decoded per frame: avg {np.mean(ops):.0f}, max {max(ops)}; codes used {len(C)}, longest {max(c[1] for c in C.values())} bits")

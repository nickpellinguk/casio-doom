import sys; sys.path.insert(0,'examples/rickroll')
import numpy as np, encode as E
STEP=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 2
def blocks(b):  # (64,w) -> (16, w/4, 16) tile vectors
    h,w=b.shape; return b.reshape(16,4,w//4,4).transpose(0,2,1,3).reshape(16,w//4,16)
shots=[]
DROP={int(a):[int(x) for x in b.split(",")] for a,b in (q.split(":") for q in sys.argv[sys.argv.index("--drop")+1].split(";"))} if "--drop" in sys.argv else {}
SLOTS=[]
LAST=int(sys.argv[sys.argv.index("--last")+1]) if "--last" in sys.argv else 11
for n in range(1,LAST+1):
    fr=np.load(f"out/shots/s{n:02d}-comp.npy")[::STEP]; offs=E.pano_offsets(n,999)
    sl=[1]*len(fr)
    for d in sorted(DROP.get(n,()),reverse=True):                 # drop frame d: the one before it is held a slot longer
        sl[d-1]+=sl[d]; del sl[d]; fr=np.delete(fr,d,0)
        if offs is not None: offs=np.delete(offs,d)
    SLOTS.extend(sl)
    bg=np.load(f"out/shots/s{n:02d}-bg.npy").astype(bool) if __import__('os').path.exists(f"out/shots/s{n:02d}-bg.npy") else E.static_of(fr,None,96)
    o=None if offs is None else np.clip(offs[::STEP],0,bg.shape[1]-96)
    if "--nopan" in sys.argv and o is not None: x0=int(o[0]); bg=bg[:,x0:x0+96]; o=None   # wide bg -> one fixed screen
    shots.append((n,fr,bg,o))
TWO = "--two" in sys.argv
K_=int(sys.argv[sys.argv.index("--k")+1]) if "--k" in sys.argv else 256; BITS=int(np.ceil(np.log2(K_)))
bgt, fgt = [], []
for n,fr,bg,o in shots:
    w=(bg.shape[1]+3)//4*4; bgt.append(blocks(np.pad(bg,((0,0),(0,w-bg.shape[1])))).reshape(-1,16))
    for f in fr: fgt.append(blocks(f).reshape(-1,16))
def book(parts, name):
    T=np.concatenate(parts).astype(np.uint8); keys=np.packbits(T,axis=1).view('>u2').ravel()
    u,cnt=np.unique(keys,return_counts=True); order=np.argsort(-cnt)
    print(f"{name}: blocks {len(T)} distinct {len(u)}, top {K_} cover {100*cnt[order[:K_]].sum()/cnt.sum():.1f}%")
    return np.unpackbits(u[order[:K_]].astype('>u2').view(np.uint8).reshape(-1,2),axis=1)
if TWO: CB_BG, CB_FG = book(bgt, "backgrounds"), book(fgt, "foregrounds")
else: CB_BG = CB_FG = book(bgt + fgt, "all")
NSMALL=[]; LIT=[]; REC=[]
def quant(V, cbits):
    d=(V[:,None,:]!=cbits[None]).sum(2); a=d.argmin(1); return a, d[np.arange(len(V)),a]
tot=2*K_ * (2 if TWO else 1); err=0; npx=0; OUT=[]
for n,fr,bg,o in shots:
    w=(bg.shape[1]+3)//4*4; bb=blocks(np.pad(bg,((0,0),(0,w-bg.shape[1])))).reshape(-1,16)
    a,d=quant(bb, CB_BG); err+=d.sum(); npx+=bb.size
    nz=np.count_nonzero(a); r=len(E.runs(np.frombuffer((a!=0).astype(np.uint8).tobytes(),np.uint8)))-nz
    tot+=r+int(np.ceil(nz*BITS/8))+2   # static: index map, run coded vs 0
    REC.append(('S',n,w,a.copy()))
    qbg=CB_BG[a].reshape(16,w//4,4,4).transpose(0,2,1,3).reshape(64,w)
    prev=None
    for k,f in enumerate(fr):
        fa,fd=quant(blocks(f).reshape(-1,16), CB_FG); err+=fd.sum(); npx+=f.size
        x=0 if o is None else int(o[k]); base=qbg[:, x:x+96]
        dec=CB_FG[fa]                                               # what the decoder would draw, block by block
        same=lambda ref: (dec==blocks(ref).reshape(-1,16)).all(1)    # skip blocks equal to the decoded base
        cand=[np.where(same(base),0,1)]
        if prev is not None: cand.append(np.where(same(prev),0,1))
        # changed blocks: skip/literal runs over the 384 block indices (0 = same as base); index+1 needs 257 values -> use 2 streams: mask runs + indices
        def cost8(c):
            global BITS; b_=BITS; BITS=8; r=cost(c); BITS=b_; return r
        def cost(c):
            ch=c!=0; i=0; n=len(ch); b=0
            while True:
                s_=0
                while i<n and not ch[i] and s_<255: i+=1; s_+=1
                if i>=n: return b+2
                j=i
                while j<n and j-i<255 and (ch[j] or (j+1<n and ch[j+1])): j+=1
                b+=2+(j-i)*BITS/8; i=j
        costs=[cost(c) for c in cand]; ci=int(np.argmin(costs)); best=costs[ci]
        hi=fa[cand[ci]!=0]; small=len(hi)==0 or hi.max()<256          # every stored index fits in 8 bits
        ch=cand[ci]!=0; i=0; N_=len(ch)
        while i<N_:                                                   # literal spans actually stored, as cost() forms them
            s_=0
            while i<N_ and not ch[i] and s_<255: i+=1; s_+=1
            if i>=N_: break
            j=i
            while j<N_ and j-i<255 and (ch[j] or (j+1<N_ and ch[j+1])): j+=1
            LIT.extend(fa[i:j].tolist()); i=j
        REC.append(('F',n,ci,x,fa.copy(),cand[ci]!=0))
        NSMALL.append((n,k,small,int((hi>=256).sum()),len(hi)))
        if small and BITS>8: best=best*0+cost8(cand[ci])              # per-frame flag: 8-bit indices
        img=dec.reshape(16,24,4,4).transpose(0,2,1,3).reshape(64,96)
        tot+=int(np.ceil(best))+1; prev=img; OUT.append(img)
sm=[x[2] for x in NSMALL]; print(f"frames using only the first 256 entries: {sum(sm)}/{len(sm)}")
hs=np.array([x[3] for x in NSMALL]); ls=np.array([x[4] for x in NSMALL]); print(f"high (>=256) indices per frame: median {np.median(hs):.0f}, min {hs.min()}, max {hs.max()}; {100*hs.sum()/ls.sum():.1f}% of all stored indices")
for m in sorted({x[0] for x in NSMALL}):
    r=[x for x in NSMALL if x[0]==m]; print(f"  shot {m}: high/stored per frame " + " ".join(f"{x[3]}/{x[4]}" for x in r))
print(f"{'two books' if TWO else 'one book'}, step {STEP}: total {tot} B, wrong pixels {100*err/npx:.2f}%")

from PIL import Image
K=4; on,off=(30,40,35),(170,185,160)
def lcd(x):
    a=np.repeat(np.repeat(x,K,0),K,1); img=np.where(a[...,None],on,off).astype(np.uint8)
    img[K-1::K]=(img[K-1::K]*0.9).astype(np.uint8); img[:,K-1::K]=(img[:,K-1::K]*0.9).astype(np.uint8); return img
ims=[Image.fromarray(lcd(f.astype(bool))).quantize(8) for f in OUT]
ims[0].save(f"out/shots/rick-10s-step{STEP}-vq4{'-two' if TWO else ''}{'-k'+str(K_) if K_!=256 else ''}{'-nopan' if '--nopan' in sys.argv else ''}{'-to'+str(LAST) if LAST!=11 else ''}.gif",save_all=True,append_images=ims[1:],duration=160,loop=0)

import heapq, collections
def huff(sym):
    c=collections.Counter(sym); h=[(v,i,{k:0}) for i,(k,v) in enumerate(c.items())]; heapq.heapify(h); t=len(h)
    while len(h)>1:
        a=heapq.heappop(h); b=heapq.heappop(h); t+=1
        heapq.heappush(h,(a[0]+b[0],t,{k:d+1 for k,d in {**a[2],**b[2]}.items()}))
    L=h[0][2]; return sum(c[k]*L[k] for k in c), L, c
bits,L,c=huff(LIT); n=len(LIT)
ent=-sum(v*np.log2(v/n) for v in c.values())
tab=len(L)*4//8   # code lengths, 4 bits per entry
print(f"stored frame indices: {n}, fixed {BITS}-bit = {n*BITS//8} B, Huffman = {bits//8} B (+{tab} B length table), entropy {ent/8:.0f} B, avg {bits/n:.2f} bits, max code {max(L.values())} bits")
print(f"total with Huffman indices: ~{tot - n*BITS//8 + bits//8 + tab} B")

import pickle; pickle.dump(dict(cb=CB_FG, rec=REC, out=[o.astype(bool) for o in OUT], step=STEP, slots=SLOTS), open(f"out/shots/vq4-k{K_}-to{LAST}-step{STEP}{'-drop' if DROP else ''}.pkl","wb"))

import sys; sys.path.insert(0,'examples/rickroll')
import numpy as np, encode as E
STEP=int(sys.argv[1]) if len(sys.argv)>1 else 2
def blocks(b):  # (64,w) -> (16, w/4, 16) tile vectors
    h,w=b.shape; return b.reshape(16,4,w//4,4).transpose(0,2,1,3).reshape(16,w//4,16)
shots=[]
for n in range(1,12):
    fr=np.load(f"out/shots/s{n:02d}-comp.npy")[::STEP]; offs=E.pano_offsets(n,999)
    bg=np.load(f"out/shots/s{n:02d}-bg.npy").astype(bool) if __import__('os').path.exists(f"out/shots/s{n:02d}-bg.npy") else E.static_of(fr,None,96)
    o=None if offs is None else np.clip(offs[::STEP],0,bg.shape[1]-96)
    shots.append((n,fr,bg,o))
allt=[]
for n,fr,bg,o in shots:
    w=(bg.shape[1]+3)//4*4; allt.append(blocks(np.pad(bg,((0,0),(0,w-bg.shape[1])))).reshape(-1,16))
    for f in fr: allt.append(blocks(f).reshape(-1,16))
T=np.concatenate(allt).astype(np.uint8); keys=np.packbits(T,axis=1).view('>u2').ravel()
u,cnt=np.unique(keys,return_counts=True); print("blocks",len(T),"distinct",len(u))
order=np.argsort(-cnt); print("top 256 cover %.1f%%"%(100*cnt[order[:256]].sum()/cnt.sum()))
# codebook: 256 most common + nearest mapping (Hamming) for the rest
cb=u[order[:256]]; cbits=np.unpackbits(cb.astype('>u2').view(np.uint8).reshape(-1,2),axis=1)
def quant(V):
    d=(V[:,None,:]!=cbits[None]).sum(2); a=d.argmin(1); return a, d[np.arange(len(V)),a]
tot=512; err=0; npx=0; OUT=[]
for n,fr,bg,o in shots:
    w=(bg.shape[1]+3)//4*4; bb=blocks(np.pad(bg,((0,0),(0,w-bg.shape[1])))).reshape(-1,16)
    a,d=quant(bb); err+=d.sum(); npx+=bb.size
    tot+=len(E.runs(np.frombuffer(a.astype(np.uint8).tobytes(),np.uint8)))+2   # static: index map, run coded vs 0
    qbg=cbits[a].reshape(16,w//4,4,4).transpose(0,2,1,3).reshape(64,w)
    prev=None
    for k,f in enumerate(fr):
        fa,fd=quant(blocks(f).reshape(-1,16)); err+=fd.sum(); npx+=f.size
        x=0 if o is None else int(o[k]); base=qbg[:, x:x+96]
        ba,_=quant(blocks(base).reshape(-1,16))
        cand=[np.where(fa==ba,0,fa+1)]
        if prev is not None: cand.append(np.where(fa==prev,0,fa+1))
        # changed blocks: skip/literal runs over the 384 block indices (0 = same as base); index+1 needs 257 values -> use 2 streams: mask runs + indices
        def cost(c):
            ch=c!=0; i=0; n=len(ch); b=0
            while True:
                s_=0
                while i<n and not ch[i] and s_<255: i+=1; s_+=1
                if i>=n: return b+2
                j=i
                while j<n and j-i<255 and (ch[j] or (j+1<n and ch[j+1])): j+=1
                b+=2+(j-i); i=j
        best=min(cost(c) for c in cand)
        tot+=best+1; prev=fa; OUT.append(cbits[fa].reshape(16,24,4,4).transpose(0,2,1,3).reshape(64,96))
print(f"step {STEP}: total {tot} B, wrong pixels {100*err/npx:.2f}%")

from PIL import Image
K=4; on,off=(30,40,35),(170,185,160)
def lcd(x):
    a=np.repeat(np.repeat(x,K,0),K,1); img=np.where(a[...,None],on,off).astype(np.uint8)
    img[K-1::K]=(img[K-1::K]*0.9).astype(np.uint8); img[:,K-1::K]=(img[:,K-1::K]*0.9).astype(np.uint8); return img
ims=[Image.fromarray(lcd(f.astype(bool))).quantize(8) for f in OUT]
ims[0].save("out/shots/rick-10s-6fps-vq4.gif",save_all=True,append_images=ims[1:],duration=160,loop=0)

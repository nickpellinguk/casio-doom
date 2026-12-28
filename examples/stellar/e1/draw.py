import sys; sys.path.insert(0,'/tmp/claude-0/e1'); import wad
from PIL import Image, ImageDraw
V,L,S,SE,T=wad.load('/home/user/nickpellinguk/doom/DOOM1.WAD')
x0,x1,y0,y1=-800,3900,-4900,-2000; k=0.3
im=Image.new("RGB",(int((x1-x0)*k),int((y1-y0)*k)),"white"); d=ImageDraw.Draw(im)
P=lambda v:((v[0]-x0)*k,(y1-v[1])*k)
acc={}
for l in L:
    a,b=P(V[l[0]]),P(V[l[1]])
    col="black" if l[6]<0 else ("red" if l[3] else (170,170,170))
    d.line([a,b],fill=col,width=2 if l[6]<0 else 1)
    for sd in (l[5],l[6]):
        if sd>=0: acc.setdefault(S[sd],[]).append(((V[l[0]][0]+V[l[1]][0])/2,(V[l[0]][1]+V[l[1]][1])/2))
for s,pts in acc.items():
    cx=sum(p[0] for p in pts)/len(pts); cy=sum(p[1] for p in pts)/len(pts)
    d.text(P((cx,cy)),"%d:%d"%(s,SE[s][0]),fill="blue")
d.ellipse([P((1056,-3616))[0]-4,P((1056,-3616))[1]-4,P((1056,-3616))[0]+4,P((1056,-3616))[1]+4],fill="green")
im.save(sys.argv[1])

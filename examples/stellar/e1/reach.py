import sys; sys.path.insert(0,'/tmp/claude-0/e1'); import wad
V,L,S,SE,T=wad.load('/home/user/nickpellinguk/doom/DOOM1.WAD')
s0=38; seen={s0}; st=[s0]
def ok(a,b):
    fa,ca=SE[a][:2]; fb,cb=SE[b][:2]
    return cb-fb>=56 and fb-fa<=24 and min(ca,cb)-max(fa,fb)>=56
while st:
    s=st.pop()
    for l in L:
        if l[6]<0: continue
        a,b=S[l[5]],S[l[6]]
        if s not in (a,b): continue
        t=b if a==s else a
        if t not in seen and ok(s,t): seen.add(t); st.append(t)
print(sorted(seen))
xs=[V[v][0] for l in L if S[l[5]] in seen for v in l[:2]]; ys=[V[v][1] for l in L if S[l[5]] in seen for v in l[:2]]
print('bbox',min(xs),max(xs),min(ys),max(ys))

# Prog 1: trace one ray of the Utah teapot. M,N: the pixel (column, row).
# Returns W: 0 miss, 1 white, 2 black.
# Shapes from Newell's teapot data (height 3.15): body profile as two
# fitted quadratics, the rim's lip, the lid as a cosine curve, the knob,
# and the spout and handle as tubes along straight pieces (Prog 2).
# Rays are orthographic, looking down at 25 degrees: x is fixed along a ray
# and y rises .4663 for every unit of z, so the march just steps z.
# Spout and handle are only tested near z = 0 (they are at most .41 and
# .25 deep), and only for rays to the right or left of the body.
# A x  B y  Z z  R distance from the axis  L y where the ray crosses z = 0
.068M-3.114→A:0→W
A<(-)3.05⇒Goto 9
A>3.35⇒Goto 9
.07503N-1.201→L:2.05→Z
L-.956>3.15⇒Goto 9
L+.956<.15⇒Goto 9
Lbl 1
L+.4663Z→B:√(A²+Z²)→R
B>=.15⇒B<=.9⇒R<(-).9117B²+1.6647B+1.2451⇒Goto 5
B>.9⇒B<=2.4⇒R<(-).1476B²+.1357B+2.012⇒Goto 5
B>2.4⇒((R-1.44)÷.06)²+((B-2.4)÷.1)²<1⇒Goto 7
B>=2.4⇒B<=2.42⇒R<1.3⇒Goto 5
B>2.42⇒B<=2.7⇒R<.75+.55cos (600(B-2.42))⇒Goto 5
B>2.7⇒B<2.9⇒R<.2⇒Goto 7
(R÷.36)²+((B-3)÷.15)²<1⇒Goto 7
Abs Z<.42⇒A>1.3⇒Goto 2
Abs Z<.26⇒A<(-)1.4⇒Goto 3
Lbl 4
Z-.07→Z
Z>=(-)2.05⇒Goto 1
Goto 9
Lbl 2
0→K:1.7→C:.862→D:.704→E:.335→F:.412→G:(-).116→H:Prog 2:O=1⇒Goto 7
2.404→C:1.197→D:.226→E:.568→F:.296→G:(-).102→H:Prog 2:O=1⇒Goto 7
2.63→C:1.765→D:.37→E:.485→F:.194→G:.106→H:Prog 2:O=1⇒Goto 7
Goto 4
Lbl 3
.25→K:.15→G:0→H
(-)1.55→C:2.138→D:(-).969→E:(-).043→F:Prog 2:O=1⇒Goto 7
(-)2.519→C:2.095→D:(-).331→E:(-).295→F:Prog 2:O=1⇒Goto 7
(-)2.85→C:1.8→D:.216→E:(-).546→F:Prog 2:O=1⇒Goto 7
(-)2.634→C:1.254→D:.684→E:(-).504→F:Prog 2:O=1⇒Goto 7
Goto 4
Lbl 5
Frac ((Int (tan⁻¹ (Z÷A)÷30+3)+Int (B÷.3))÷2)=0⇒Goto 6
Lbl 7
1→W:Goto 9
Lbl 6
2→W
Lbl 9

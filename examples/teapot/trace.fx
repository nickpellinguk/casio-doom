# Prog 1: trace one ray of the Utah teapot. M,N: the pixel (column, row).
# Returns W, the part hit (0 miss, 1 body/lid/rim, 2 knob, 3 spout,
# 4 handle) and V, 1 if that point is dark, 0 if light.
# Shapes from Newell's teapot data (height 3.15): body profile as two
# fitted quadratics, the rim's lip, the lid as a cosine curve, the knob,
# the spout (thinning to a flat-topped end) and handle as tubes along
# straight pieces (Prog 2), banded piece by piece.
# Rays are orthographic, looking down at 25 degrees: x is fixed along a ray
# and y rises .4663 for every unit of z, so the march just steps z. Spout
# and handle are only tested near z = 0, on rays beside the body.
# A x  B y  Z z  R distance from the axis  L y where the ray crosses z = 0
# Q which tube piece
.068M-3.114→A:0→W
A<(-)3.05⇒Goto 9
A>3.35⇒Goto 9
.07503N-1.201→L
L-.956>3.15⇒Goto 9
L+.956<.15⇒Goto 9
2.05→Z
Lbl 1
L+.4663Z→B:√(A²+Z²)→R
B>=.15⇒B<=.9⇒R<(-).9117B²+1.6647B+1.2451⇒Goto 5
B>.9⇒B<=2.4⇒R<(-).1476B²+.1357B+2.012⇒Goto 5
B>2.4⇒((R-1.44)÷.06)²+((B-2.4)÷.1)²<1⇒Goto 6
B>=2.4⇒B<=2.42⇒R<1.3⇒Goto 5
B>2.42⇒B<=2.7⇒R<.75+.55cos (600(B-2.42))⇒Goto 5
B>2.7⇒B<2.9⇒R<.2⇒Goto 7
(R÷.36)²+((B-3)÷.15)²<1⇒Goto 7
Abs Z<.4⇒A>1.3⇒B<2.3⇒Goto 2
Abs Z<.18⇒A<(-)1.4⇒Goto 3
Lbl 4
Z-.05→Z
Z>=(-)2.05⇒Goto 1
0→W:Goto 9
Lbl 2
3→W:0→Q:(-).8→K:1.7→C:.862→D:.35→G
2.15→E:.981→F:(-).05→H:Prog 2:O=1⇒Goto 8
2.404→E:1.197→F:Prog 2:O=1⇒Goto 8
2.537→E:1.472→F:Prog 2:O=1⇒Goto 8
2.63→E:1.765→F:(-).03→H:Prog 2:O=1⇒Goto 8
2.758→E:2.038→F:(-).02→H:Prog 2:O=1⇒Goto 8
3→E:2.25→F:Prog 2:O=1⇒Goto 8
3.25→E:2.42→F:(-).01→H:Prog 2:O=1⇒Goto 8
Goto 4
Lbl 3
4→W:0→Q:.18→K:.1→G:0→H:(-)1.55→C:2.138→D
(-)2.1→E:2.13→F:Prog 2:O=1⇒Goto 8
(-)2.519→E:2.095→F:Prog 2:O=1⇒Goto 8
(-)2.78→E:1.98→F:Prog 2:O=1⇒Goto 8
(-)2.85→E:1.8→F:Prog 2:O=1⇒Goto 8
(-)2.8→E:1.5→F:Prog 2:O=1⇒Goto 8
(-)2.634→E:1.254→F:Prog 2:O=1⇒Goto 8
(-)2.35→E:.98→F:Prog 2:O=1⇒Goto 8
(-)1.95→E:.75→F:Prog 2:O=1⇒Goto 8
Goto 4
Lbl 5
1→W:0→V
Frac ((Int (tan⁻¹ (Z÷A)÷30+3)+Int (B÷.3))÷2)=0⇒1→V
Goto 9
Lbl 6
1→W:0→V:Goto 9
Lbl 7
2→W:0→V
Frac (Int (tan⁻¹ (Z÷A)÷45+2)÷2)=0⇒1→V
Goto 9
Lbl 8
0→V:Z>0⇒Isz Q
Frac (Q÷2)≠0⇒1→V
Lbl 9

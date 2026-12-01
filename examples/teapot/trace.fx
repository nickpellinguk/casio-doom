# Prog 1: trace one ray of the teapot. M,N: the pixel (column, row).
# Returns W: 0 miss, 1 white, 2 black.
# Orthographic rays look down at 28 degrees. Along a ray x stays fixed and
# y falls .5317 for every unit z falls, so the march just steps z from 8
# to -8 (the teapot's depth) and y with it.
# A x  B y  Z z  R x^2+z^2  S how far along the spout
.3158M-13.66→A:0→W
Abs (A-.25)>12.75⇒Goto 9
.3577N-.192→B:8→Z
B>24.5⇒Goto 9
B<0⇒Goto 9
Lbl 1
A²+Z²→R
B>=0⇒R÷64+((B-6)÷6.2)²<1⇒Goto 5
B>=10.6⇒B<=11.9⇒R<31.36⇒Goto 6
B>=11.9⇒R÷21+((B-11.9)÷2.4)²<1⇒Goto 5
R+(B-14.6)²<1.69⇒Goto 7
A<(-)6.5⇒(√((A+8.2)²+((B-6.6)÷1.15)²)-3.4)²+Z²<.7225⇒Goto 7
(A+B-10.5)÷11→S
S>=0⇒S<=1⇒(A-6.5-5.5S)²+(B-4-5.5S)²+Z²<(2-S)²⇒Goto 7
Z-.3→Z:B-.1595→B
Z>=(-)8⇒Goto 1
Goto 9
Lbl 5
Frac ((Int (tan⁻¹ (Z÷A)÷30+3)+Int (B÷2))÷2)=0⇒Goto 6
Lbl 7
1→W:Goto 9
Lbl 6
2→W
Lbl 9

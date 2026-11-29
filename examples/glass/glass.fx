# Glass ball over a checkered table, for the Casio fx-7000G (Prog 0).
# Refraction: a ray that hits the ball bends going in (index 1.5), crosses
# it, bends again coming out, and lands on the table, so the ball shows the
# checks flipped and magnified. Coordinates are centred on the ball
# (radius 1); the table is 1.5 below, with 0.6 checks, black beyond radius 6.
# The checks are the sign of cos 300A cos 300C (300 degrees per unit: one
# check is half a cycle), so no Int or Frac is needed.
# E = 1.5 (the glass index and the table depth), set before running.
# U,V,W ray direction (unit)  P,Q,R point  T distance  B,D,C,K,F scratch
95→I
Lbl 1
63→J
Lbl 2
I-48→U:.9272J-67.83→V:.3746J+82.45→W
√(U²+V²+W²)→L:U÷L→U:V÷L→V:W÷L→W
0→P:E→Q:(-)4.1→R
QV+RW→B:B²-18.06→D
D<=0⇒Goto 5
(-)B-√D→T:P+TU→P:Q+TV→Q:R+TW→R
(-)(PU+QV+RW)→C
C<.243⇒Goto 8
C÷E-√(1-(1-C²)÷E²)→F
U÷E+FP→U:V÷E+FQ→V:W÷E+FR→W
(-)2(PU+QV+RW)→T:P+TU→P:Q+TV→Q:R+TW→R
PU+QV+RW→C:1-E²(1-C²)→K
K<0⇒Goto 8
C-√K÷E→F
U-FP→U:V-FQ→V:W-FR→W
Lbl 5
V>=0⇒Goto 9
((-)E-Q)÷V→T:P+TU→A:R+TW→C
A²+C²>36⇒Goto 8
(cos 300A)cos 300C<0⇒Goto 9
Lbl 8
Plot I,J
Lbl 9
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

# Portal test chamber for the Casio fx-7000G (Prog 0): ray tracing.
# A 12 x 9 x 15 room of 3-unit panels, a portal on the far wall linked to
# one on the left wall, and a cube. Going through either portal swaps the
# ray's x and z (the two walls are at right angles).
# P,Q,R ray start  U,V,W direction  T wall distance  A,B,C hit point
# N,F cube entry and exit  S face/seam flag  H offset across a portal
1→I
Lbl 1
1→J
Lbl 2
.1392J+56.85→Z:I-48-.364Z→U:1.054J-42.9→V:Z+.364I-17.47→W
8→P:3.5→Q:.5→R
Lbl 3
(6-P+6U÷Abs U)÷U→T
(4.5-Q+4.5V÷Abs V)÷V→D:D<T⇒D→T
(7.5-R+7.5W÷Abs W)÷W→D:D<T⇒D→T
P+TU→A:Q+TV→B:R+TW→C
(9.25-P)÷U→D:1.25÷Abs U→E:D-E→N:D+E→F:0→S
(1.25-Q)÷V→D:1.25÷Abs V→E:D-E→H:H>N⇒1→S:H>N⇒H→N:D+E<F⇒D+E→F
(9.25-R)÷W→D:1.25÷Abs W→E:D-E→H:H>N⇒2→S:H>N⇒H→N:D+E<F⇒D+E→F
N<F⇒N>0⇒N<T⇒Goto 7
9→H:C>14.99⇒A-5→H:A<.01⇒C-8→H
(H÷2)²+((B-2.8)÷2.8)²→E:E>=1⇒Goto 6
E>.67⇒Goto 8
A<.01⇒Goto 4
0→P:8+H→R:Goto 5
Lbl 4
5+H→P:15→R
Lbl 5
B→Q:U→D:W→U:D→W:Goto 3
Lbl 7
S<2⇒Goto 8
Int Abs (P+NU-9.25)+Int Abs (Q+NV-1.25)+Int Abs (R+NW-9.25)>=2⇒Goto 8
Goto 9
Lbl 6
0→S:(1+cos 120A)(1+cos 120B)(1+cos 120C)<.1⇒1→S
B<.01⇒1-S→S
S=0⇒Goto 9
Lbl 8
Plot I,J
Lbl 9
Isz J:J<64⇒Goto 2
Isz I:I<96⇒Goto 1
Graph Y=0

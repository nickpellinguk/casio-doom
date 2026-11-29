# Portal test chamber for the Casio fx-7000G (Prog 0): ray tracing.
# A 12 x 9 x 15 room of 3-unit panels, centred on the origin, a portal on the far wall linked to
# one on the left wall, and a sphere. Going through either portal swaps the
# ray's x and z (the two walls are at right angles).
# P,Q,R ray start  U,V,W direction  T wall distance  A,B,C hit point
# D,E,F ray start from the sphere centre  G,H,N sphere quadratic and hit
# S colour: 2 black, 1 white (Dsz S skips the Plot for white)  H offset across a portal
95→I
Lbl 1
63→J
Lbl 2
.1392J+56.85→Z:I-48-.364Z→U:1.054J-42.9→V:Z+.364I-17.47→W
2→P:(-)1→Q:(-)7→R:2→S
Lbl 3
6÷Abs U-P÷U→T
4.5÷Abs V-Q÷V→D:D<T⇒D→T
7.5÷Abs W-R÷W→D:D<T⇒D→T
P+TU→A:Q+TV→B:R+TW→C
P-2.5→D:Q+1.7→E:R-4→F:DU+EV+FW→H:U²+V²+W²→G
H²-G(D²+E²+F²-1.44)→N:N>0⇒H<0⇒((-)H-√N)÷G→N:N>0⇒N<T⇒H<0⇒Goto 7
9→H:C>7.4⇒A+1→H:A<(-)5.9⇒C-.5→H
H²÷4+(B+1.7)²÷7.84→E:E>=1⇒Goto 6
E>.67⇒Goto 9
A<(-)5.9⇒Goto 4
(-)6→P:.5+H→R:Goto 5
Lbl 4
H-1→P:7.5→R
Lbl 5
B→Q:U→D:W→U:D→W:Goto 3
Lbl 6
(1+cos 120A)(1-cos 120B)(1-cos 120C)>=.1⇒1→S
B<(-)4.4⇒3-S→S:Goto 9
Lbl 7
E+NV-D-NU-2(F+NW)>=2.75⇒1→S
Lbl 9
Dsz S:Plot I,J
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

# Portal test chamber for the Casio fx-7000G (Prog 0): ray tracing.
# A 12 x 9 x 15 room of 3-unit panels, a portal on the far wall linked to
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
8→P:3.5→Q:.5→R:2→S
Lbl 3
(6-P+6U÷Abs U)÷U→T
(4.5-Q+4.5V÷Abs V)÷V→D:D<T⇒D→T
(7.5-R+7.5W÷Abs W)÷W→D:D<T⇒D→T
P+TU→A:Q+TV→B:R+TW→C
P-8.5→D:Q-2.8→E:R-11.5→F:DU+EV+FW→H:U²+V²+W²→G
H²-G(D²+E²+F²-1.44)→N:N>0⇒H<0⇒((-)H-√N)÷G→N:N>0⇒N<T⇒H<0⇒Goto 7
9→H:C>14.99⇒A-5→H:A<.01⇒C-8→H
H²÷4+(B-2.8)²÷7.84→E:E>=1⇒Goto 6
E>.67⇒Goto 9
A<.01⇒Goto 4
0→P:8+H→R:Goto 5
Lbl 4
5+H→P:15→R
Lbl 5
B→Q:U→D:W→U:D→W:Goto 3
Lbl 6
(1+cos 120A)(1+cos 120B)(1+cos 120C)>=.1⇒1→S
B<.01⇒3-S→S:Goto 9
Lbl 7
E+NV-D-NU-2(F+NW)>=2.75⇒1→S
Lbl 9
Dsz S:Plot I,J
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

# Blocky valley for the Casio fx-7000G (Prog 0): grid ray traversal.
# You stand on the floor of a valley of unit blocks: stepped cliffs either
# side, an arch overhead, a cliff at the back. Each ray hops from cell to
# cell across the nearest x, y or z face until it enters a solid cell.
# Tops: light with dark block edges. Sides: dark, with a ragged light fringe
# of grass along the top.
# O = 59.64, S = 51.57, Z = 25.91, set before running (setup.fx).
# U,V,W ray direction  A,B,C cell  D,E,F distance to the next x,y,z face
# G,H,K distance between faces  T hit distance  N face axis
# P,Q,R hit point
95→I
Lbl 1
63→J
Lbl 2
I-47.9→U:.9945J-Z→V:O-.1045J→W
1÷Abs U→G:1÷Abs V→H:1÷W→K
.1÷U+.5G→D:.5H-.1÷V→E:.5K→F:0→A:1→B:(-)4→C
Lbl 3
D<E⇒D<F⇒Goto 4
E<F⇒Goto 5
C+1→C:F→T:F+K→F:2→N:Goto 6
Lbl 4
A+UG→A:D→T:D+G→D:0→N:Goto 6
Lbl 5
B+VH→B:E→T:E+H→E:1→N
Lbl 6
B>10⇒Goto 9
B<0⇒Goto 7
C>9⇒B<9⇒Goto 7
B>4⇒B<7⇒C>3⇒C<7⇒Abs A<5⇒Goto 7
B<Int (Abs A-2+.8sin (SC+57.3A))⇒Goto 7
Goto 3
Lbl 7
.4+TU→P:1.6+TV→Q:TW-3.5→R
N=1⇒Goto 0
Frac Q<.76-.06sin 1440(P+R)⇒Goto 8
N=0⇒Q→P:N=2⇒Q→R
Lbl 0
cos 360P>.9⇒Goto 8
cos 360R<=.9⇒Goto 9
Lbl 8
Plot I,J
Lbl 9
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

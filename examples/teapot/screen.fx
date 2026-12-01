# Ray-marched Utah teapot for the Casio FX-8000G (Prog 0, with Prog 1 and
# Prog 2), its shapes fitted to Newell's original Bezier data. Body and lid
# carry a 12-sector cylindrical checkerboard; rim, knob, spout and handle
# are plain white.
# Outline: a pixel whose ray misses is plotted if a neighbour's ray hits.
95→I
Lbl 1
63→J
Lbl 2
I→M:J→N:Prog 1
W=2⇒Goto 7
W=1⇒Goto 8
I+1→M:Prog 1:W≠0⇒Goto 7
I-1→M:Prog 1:W≠0⇒Goto 7
I→M:J+1→N:Prog 1:W≠0⇒Goto 7
J-1→N:Prog 1:W=0⇒Goto 8
Lbl 7
Plot I,J
Lbl 8
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

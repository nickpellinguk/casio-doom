# Ray-marched Utah teapot for the Casio FX-8000G (Prog 0, with Prog 1 and
# Prog 2), its shapes fitted to Newell's original Bezier data. Body and lid
# carry a 12-sector cylindrical checkerboard, the knob four sectors, and
# the spout and handle bands along their length.
# Outlines: a missed pixel next to a hit, and a knob, spout or handle pixel
# next to a different part (so they stand out from the body behind them).
# X part hit and Y dark? for this pixel (read before Plot overwrites them)
95→I
Lbl 1
63→J
Lbl 2
I→M:J→N:Prog 1
W→X:V→Y
X=0⇒Goto 3
X>=2⇒Goto 3
Lbl 5
Y=1⇒Goto 7
Goto 8
Lbl 3
I+1→M:Prog 1:W≠0⇒W≠X⇒Goto 7
I-1→M:Prog 1:W≠0⇒W≠X⇒Goto 7
I→M:J+1→N:Prog 1:W≠0⇒W≠X⇒Goto 7
J-1→N:Prog 1:W≠0⇒W≠X⇒Goto 7
X≠0⇒Goto 5
Goto 8
Lbl 7
Plot I,J
Lbl 8
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0

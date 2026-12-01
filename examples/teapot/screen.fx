# Ray-marched teapot for the Casio FX-8000G (Prog 0, with Prog 1).
# The body, rim, lid and knob are surfaces of revolution about the
# vertical axis: a squashed sphere, a short cylinder (a dark band), a domed
# lid and a ball. The handle is part of an upright ring (a torus) and the
# spout a tapering tube. Body and lid carry a 12-sector cylindrical
# checkerboard; handle, spout and knob are plain white.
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
